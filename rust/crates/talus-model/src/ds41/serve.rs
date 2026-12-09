//! `talus --model <deepseek41 gguf> --serve`: the Strata/Talus stdio engine protocol for talus-server (M4 2A).
//! `INFO ...`, `READY <ctx> <eos>`; `GEN <max_new> [key=val ...] <id,id,...>` -> `PP done total` per prefill chunk,
//! `T <id>` per token, `DONE gen n_prompt prompt_ms decode_ms finish 0 0 reused`; `STOP` (any time), `CLEAR`, `QUIT`.
//!
//! Prefix reuse: the live sequence state when its history prefixes the new prompt, else an in-memory snapshot taken at
//! the last prefill-chunk boundary of the previous prompt (a chat's earlier turns are re-rendered, so the generated
//! tail rarely matches token for token), else a reset. Tails of <= 32 new tokens (TALUS_DS_SERVE_DECODE_TAIL) run
//! through the one-token decode. `cache=0` in GEN forces a reset (and no snapshot).
//!
//! TALUS_DS_SERVE_PLD (DEFAULT ON for temperature <= 0 since Talus 2.0; `=0` = plain decode; sampled
//! requests always decode plainly, tier 2 pending): prompt-lookup
//! drafting in the decode loop. Drafts come from the full request context (`ids` + generated tokens) with KADAPT and VSPLIT
//! as in `gen`; one `verify_dec([tok, drafts..])` checks them; each row's token is chosen exactly as plain decode would
//! (argmax, or `sample` at temperature 0 with the penalties over `recent` + the earlier accepted drafts), and the accepted
//! prefix is streamed as a burst of `T` lines. EOS / STOP / max_new inside a burst end it with the state plain decode would
//! leave (the last emitted token not decoded), so the next request's live-prefix reuse is unchanged. DONE reports the
//! accepted / drafted counts. Bitwise vs plain serve decode by construction (verify rows = decode logits).
use std::collections::VecDeque;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use talus_core_api::Result;

use super::engine::{Ds41Engine, Snapshot};
use crate::laguna::serve::{sample, Mt19937_64, Sampling};

struct Input {
    mu: Mutex<(VecDeque<String>, bool)>,
    cv: Condvar,
    stop: AtomicBool,
}

fn emit(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn argmax(l: &[f32]) -> usize {
    let mut b = 0;
    for (j, &v) in l.iter().enumerate() {
        if v > l[b] {
            b = j;
        }
    }
    b
}

fn serve_pld_on() -> bool {
    super::engine::env_default_on(std::env::var("TALUS_DS_SERVE_PLD").ok().as_deref())
}

/// Per-UTC-day request mix (do the agent clients sample? decides whether tier 2 is worth building):
/// requests, greedy (temperature <= 0), sampled, serve-PLD engaged, accepted, drafted. One `ds41 serve tally` line per day
/// (at the first request of the next day and at QUIT).
#[derive(Default)]
struct Tally {
    day: u64,
    n: [u64; 6],
}

impl Tally {
    fn today() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() / 86400)
            .unwrap_or(0)
    }

    fn line(&self) -> String {
        let [n, g, smp, pld, acc, dr] = self.n;
        format!(
            "ds41 serve tally: day {} (unix day): {n} requests, {g} greedy, {smp} sampled, {pld} with serve-PLD, accepted {acc} of {dr} drafted",
            self.day
        )
    }

    fn add(&mut self, greedy: bool, pld: bool, acc: usize, dr: usize) {
        let d = Self::today();
        if d != self.day {
            if self.n[0] > 0 {
                eprintln!("{}", self.line());
            }
            *self = Tally {
                day: d,
                ..Default::default()
            };
        }
        let v = [
            1,
            greedy as u64,
            (!greedy) as u64,
            pld as u64,
            acc as u64,
            dr as u64,
        ];
        for (x, y) in self.n.iter_mut().zip(v) {
            *x += y;
        }
    }
}

/// TALUS_DS_SAMPLED_SPEC=1 (opt-in, default off): sampled requests (temperature > 0) draft too. Every verify row draws with
/// the request's own RNG, one draw per token as plain decode does; a draft is kept only if it equals the draw, and the draw
/// of the rejecting row is the next token. So a seeded request emits plain decode's tokens whenever verify rows are bitwise.
fn sampled_spec_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TALUS_DS_SAMPLED_SPEC").is_ok_and(|v| v.trim() == "1"))
}

/// The token plain serve decode would pick from these logits (`l` is modified by `sample`'s penalties).
fn choose(l: &mut [f32], sp: &Sampling, recent: &[i32], rng: &mut Mt19937_64) -> u32 {
    if sp.greedy_plain() {
        argmax(l) as u32
    } else {
        sample(l, sp, recent, rng) as u32
    }
}

/// Accept drafts while each verify row picks them exactly as plain decode would: (accepted, the pick of the rejecting row).
/// Penalties see the earlier accepted drafts; one RNG draw per examined row (temperature > 0); a non-finite row ends it.
fn accept_draws(
    d: &[u32],
    rows: &[Vec<f32>],
    sp: &Sampling,
    recent: &[i32],
    rng: &mut Mt19937_64,
) -> (usize, Option<u32>) {
    let mut rec = recent.to_vec();
    let mut a = 0;
    while a < d.len() && rows[a].iter().all(|x| x.is_finite()) {
        let t = choose(&mut rows[a].clone(), sp, &rec, rng);
        if t != d[a] {
            return (a, Some(t));
        }
        rec.push(t as i32);
        a += 1;
    }
    (a, None)
}

/// How a burst of `a` accepted drafts ends, emitting them in order after `gen` tokens: (tokens emitted, verify rows to keep,
/// finish). EOS (unless ignored), a STOP seen after emitting draft j (`stop_after`), or reaching `max_new` end the burst at
/// draft j: j + 1 drafts emitted, rows `tok + d[..j]` kept (plain decode never decodes the last emitted token).
fn burst_end(
    d: &[u32],
    a: usize,
    eos: u32,
    ignore_eos: bool,
    gen: usize,
    max_new: usize,
    stop_after: Option<usize>,
) -> (usize, usize, Option<&'static str>) {
    for (j, &t) in d[..a].iter().enumerate() {
        let f = if !ignore_eos && t == eos {
            Some("stop")
        } else if stop_after.is_some_and(|s| s <= j) {
            Some("cancel")
        } else if gen + j + 1 >= max_new {
            Some("length")
        } else {
            None
        };
        if f.is_some() {
            return (j + 1, 1 + j, f);
        }
    }
    (a, 1 + a, None)
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

struct Gen {
    max_new: usize,
    sp: Sampling,
    ignore_eos: bool,
    cache: bool,
    ids: Vec<u32>,
}

fn parse_gen(rest: &str, n_vocab: usize) -> std::result::Result<Gen, String> {
    let mut parts = rest.split_whitespace();
    let max_new = parts
        .next()
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or("expected: GEN <max_new> [key=val ...] <id,id,...>")?;
    let mut g = Gen {
        max_new,
        sp: Sampling::default(),
        ignore_eos: false,
        cache: true,
        ids: Vec::new(),
    };
    let mut ids_text = "";
    for tok in parts {
        let Some((k, v)) = tok.split_once('=') else {
            ids_text = tok;
            break;
        };
        let f = v.parse::<f32>().ok();
        match (k, f) {
            ("temperature", Some(x)) => g.sp.temperature = x,
            ("top_p", Some(x)) => g.sp.top_p = x,
            ("min_p", Some(x)) => g.sp.min_p = x,
            ("top_k", Some(x)) => g.sp.top_k = x as i32,
            ("penalty_repeat", Some(x)) => g.sp.penalty_repeat = x,
            ("penalty_freq", Some(x)) => g.sp.penalty_freq = x,
            ("penalty_present", Some(x)) => g.sp.penalty_present = x,
            ("penalty_last_n", Some(x)) => g.sp.penalty_last_n = x as i32,
            ("seed", _) => g.sp.seed = v.parse().unwrap_or(-1),
            ("ignore_eos", _) => g.ignore_eos = matches!(v, "1" | "true" | "yes"),
            ("cache", _) => g.cache = !matches!(v, "0" | "false" | "no"),
            _ => {}
        }
    }
    for t in ids_text.split(',').filter(|t| !t.is_empty()) {
        match t.parse::<u32>() {
            Ok(id) if (id as usize) < n_vocab => g.ids.push(id),
            _ => return Err("bad prompt ids".into()),
        }
    }
    if g.ids.is_empty() {
        return Err("bad prompt ids".into());
    }
    Ok(g)
}

pub fn serve_main(eng: &mut Ds41Engine, load_s: f64) -> Result<()> {
    heap_policy();
    let ctx = eng.max_ctx();
    let eos = eng.hp.eos;
    let nv = eng.n_vocab();
    let chunk = eng.prefill_chunk();
    let logit_probe = std::env::var("TALUS_DS_EXPERIMENT_PLAIN_LOGIT_PROBE")
        .ok()
        .map(|spec| {
            let fields: Vec<_> = spec.split(':').map(str::parse::<usize>).collect();
            match fields.as_slice() {
                [Ok(position), Ok(a), Ok(b)] if *a < nv && *b < nv && a != b => {
                    Ok((*position, *a, *b))
                }
                _ => Err(talus_core_api::CoreError::InvalidArgument {
                    reason: "expected plain logit probe position:stock_id:mixed_id".into(),
                }),
            }
        })
        .transpose()?;
    let dec_tail: usize = std::env::var("TALUS_DS_SERVE_DECODE_TAIL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    emit(&format!(
        "INFO engine=talus model=deepseek41 vocab={nv} prefill_chunk={chunk} load_s={load_s:.1}"
    ));
    emit(&format!("READY {ctx} {eos}"));

    let input = Arc::new(Input {
        mu: Mutex::new((VecDeque::new(), false)),
        cv: Condvar::new(),
        stop: AtomicBool::new(false),
    });
    {
        let bg = Arc::clone(&input);
        std::thread::spawn(move || {
            for line in io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let line = line.trim_end_matches('\r').to_string();
                if line == "STOP" {
                    bg.stop.store(true, Ordering::SeqCst);
                    continue;
                }
                bg.mu.lock().unwrap().0.push_back(line);
                bg.cv.notify_one();
            }
            bg.mu.lock().unwrap().1 = true;
            bg.cv.notify_one();
        });
    }
    let next_line = || {
        let mut g = input.mu.lock().unwrap();
        while g.0.is_empty() && !g.1 {
            g = input.cv.wait(g).unwrap();
        }
        g.0.pop_front()
    };

    eng.reset()?;
    let mut snap: Option<Snapshot> = None;
    let mut tally = Tally::default();
    let mut rng = Mt19937_64::new(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42),
    );
    while let Some(line) = next_line() {
        let line = line.trim();
        let (cmd, rest) = line.split_once(' ').unwrap_or((line, ""));
        match cmd {
            "" => continue,
            "QUIT" => {
                if tally.n[0] > 0 {
                    eprintln!("{}", tally.line());
                }
                if let Some(l) = super::engine::vidx_line() {
                    eprintln!("{l}");
                }
                if let Some(l) = super::engine::vrow_line() {
                    eprintln!("{l}");
                }
                break;
            }
            "CLEAR" => {
                let n = eng.pos;
                eng.reset()?;
                snap = None;
                emit(&format!("CLEARED {n}"));
                continue;
            }
            "GEN" => {}
            _ => {
                emit(
                    "ERR unsupported command (the deepseek41 engine takes GEN, CLEAR, STOP, QUIT)",
                );
                continue;
            }
        }
        let g = match parse_gen(rest, nv) {
            Ok(g) => g,
            Err(e) => {
                emit(&format!("ERR {e}"));
                continue;
            }
        };
        let ids = &g.ids;
        if ids.len() + g.max_new + 8 > ctx {
            emit(&format!(
                "ERR prompt {} + max_new {} exceeds the context {ctx}",
                ids.len(),
                g.max_new
            ));
            continue;
        }
        if let Err(e) = talus_mem::pressure::admit(&mut talus_mem::pressure::NoShed) {
            emit(&talus_mem::pressure::err_line(&e.to_string()));
            continue;
        }
        if g.sp.seed >= 0 {
            rng.seed(g.sp.seed as u64);
        }
        input.stop.store(false, Ordering::SeqCst);
        let tp = Instant::now();

        // where to start: live state, snapshot, or position 0
        let live = eng.pos;
        let live_ok = g.cache && live < ids.len() && lcp(eng.hist(), ids) == live;
        let snap_ok = g.cache
            && snap
                .as_ref()
                .is_some_and(|s| s.pos < ids.len() && s.hist[..] == ids[..s.pos]);
        if !live_ok {
            if snap_ok && snap.as_ref().unwrap().pos > 0 {
                eng.restore(snap.as_ref().unwrap())?;
            } else {
                eng.reset()?;
            }
        }
        if !g.cache {
            snap = None;
        }
        let start = eng.pos;
        // snapshot at the last chunk boundary before the prompt's final token, when it is past the start
        let cut = if chunk > 0 {
            (ids.len() - 1) / chunk * chunk
        } else {
            0
        };
        let take_snap = g.cache && cut > start;

        // a short tail (a chat turn's new tokens) goes through the one-token decode: a prefill chunk streams the
        // staged layers' experts (~4.6 s), a decode step costs ~0.1 s
        let one = chunk == 0 || ids.len() - start <= dec_tail;
        let mut logits: Option<Vec<f32>> = None;
        let mut finish = "length";
        let mut i = start;
        // TALUS_DS_PF_TRIM counts back from the prompt end, or from the snapshot cut (whose decoder windows must be
        // complete for the next turn)
        eng.set_pf_trim_end(Some(if take_snap { cut } else { ids.len() }));
        while i < ids.len() {
            if input.stop.load(Ordering::SeqCst) {
                finish = "cancel";
                break;
            }
            let end = if one {
                i + 1
            } else {
                let e = (i + chunk).min(ids.len());
                if take_snap && i < cut && e > cut {
                    cut
                } else {
                    e
                }
            };
            let toks = &ids[i..end];
            let last = end == ids.len();
            if !one {
                let want = if last { toks.len() - 1 } else { usize::MAX };
                eng.prefill(toks, want, &mut |_, l| {
                    logits = Some(l.to_vec());
                    Ok(())
                })?;
            } else {
                logits = eng.decode(toks[0], last, None)?;
            }
            i = end;
            if take_snap && i == cut {
                snap = Some(eng.snapshot()?);
            }
            if !one {
                emit(&format!("PP {} {}", i - start, ids.len() - start));
            }
        }
        eng.set_pf_trim_end(None);
        let prompt_ms = ms(tp);
        let td = Instant::now();
        let mut gen = 0usize;
        let mut recent: Vec<i32> = Vec::new();
        // TALUS_DS_SERVE_PLD tier 1: temperature <= 0 only (sampled requests keep plain decode), on engines that run verify
        let pld = (serve_pld_on()
            && (g.sp.temperature <= 0.0 || sampled_spec_on())
            && super::engine::verify_dec_on()
            && eng.vd_unsupported().is_none())
        .then(super::pld::PldCfg::from_env)
        .flatten();
        let mut adapt = pld.as_ref().map(super::pld::Adapt::new);
        // TALUS_DS_EXPERIMENT_HYBRID_CODE=1 keeps causal wide lookup drafts with DSpark loaded; lookup drafts
        // then need a suffix of at least TALUS_DS_EXPERIMENT_HYBRID_MIN (default 8) tokens, else DSpark proposes.
        let hybrid_min = (std::env::var("TALUS_DS_EXPERIMENT_HYBRID_CODE").as_deref() == Ok("1")
            && eng.dspark_on())
        .then(|| {
            std::env::var("TALUS_DS_EXPERIMENT_HYBRID_MIN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(2, 56)
        });
        let causal_wide = std::env::var("TALUS_DS_EXPERIMENT_PLD_CAUSAL_WIDE").as_deref()
            == Ok("1")
            && pld
                .as_ref()
                .is_some_and(|cfg| cfg.nmax == 56 && cfg.kmax == 23 && !cfg.kadapt)
            && super::engine::verify_rows() == 24
            && g.sp.temperature <= 0.0
            && (!eng.dspark_on() || hybrid_min.is_some());
        if let (true, Some(m)) = (causal_wide, hybrid_min) {
            eprintln!("ds41 serve: hybrid code drafter, lookup suffix >= {m} else DSpark");
        }
        let (mut hyb_lookup, mut hyb_dspark) = (0usize, 0usize);
        let hybrid_keep = std::env::var("TALUS_DS_EXPERIMENT_HYBRID_KEEP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let hybrid_cool_only = hybrid_min.is_some()
            && std::env::var("TALUS_DS_EXPERIMENT_HYBRID_COOL_ONLY").as_deref() == Ok("1");
        if causal_wide && hybrid_cool_only {
            eprintln!("ds41 serve: hybrid DSpark only during PLD cool-off");
        }
        let hybrid_lazy = causal_wide
            && hybrid_cool_only
            && std::env::var("TALUS_DS_EXPERIMENT_HYBRID_LAZY_RING").as_deref() == Ok("1");
        if hybrid_lazy {
            eprintln!("ds41 serve: hybrid lazy drafter ring (pushes only during PLD cool-off)");
        }
        let dev_argmax = std::env::var("TALUS_DS_EXPERIMENT_DEVICE_ARGMAX").as_deref() == Ok("1")
            && g.sp.greedy_plain()
            && super::pld::argmax_rows().is_some();
        super::pld::GREEDY_IDS.store(false, std::sync::atomic::Ordering::Relaxed);
        if dev_argmax {
            eprintln!("ds41 serve: device greedy argmax for verify rows");
        }
        let (mut dev_ids_n, mut dev_full_n) = (0usize, 0usize);
        let envf = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
        let cost_thr = envf("TALUS_DS_EXPERIMENT_HYBRID_COST_MS")
            .filter(|t| *t > 0.0 && causal_wide && hybrid_cool_only);
        let cost_win =
            envf("TALUS_DS_EXPERIMENT_HYBRID_COST_WIN").map_or(8, |v| v.max(1.0) as usize);
        let cost_warm =
            envf("TALUS_DS_EXPERIMENT_HYBRID_COST_WARM").map_or(4, |v| v.max(1.0) as usize);
        let mut cost_hist: std::collections::VecDeque<(f64, f64)> =
            std::collections::VecDeque::new();
        let mut cost_trig = 0usize;
        if let Some(t) = cost_thr {
            eprintln!("ds41 serve: hybrid cost switch {t} ms/token over {cost_win} lookup verifies (warm {cost_warm})");
        }
        super::pld::DSP_PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
        if let (true, Some(_), true) = (causal_wide, hybrid_min, hybrid_keep > 0) {
            eprintln!(
                "ds41 serve: hybrid keeps lookup after a lookup verify accepted >= {hybrid_keep}"
            );
        }
        let mut last_lookup_accept = 0;
        if causal_wide {
            eprintln!("ds41 serve: causal wide PLD, suffix 8 and previous accept 15");
        }
        // Experimental matched-allocation control. Leave the resident draft and ring maintenance active.
        let dspark_propose = std::env::var("TALUS_DS_SERVE_DSPARK_PROPOSE")
            .ok()
            .as_deref()
            != Some("0");
        if !dspark_propose && eng.dspark_on() {
            eprintln!("ds41 serve: native proposals suppressed with draft allocation retained");
        }
        if let Some(cfg) = pld.as_ref().filter(|c| c.nmax != 4) {
            eprintln!(
                "ds41 serve: PLD longest suffix {} (TALUS_DS_PLD_NMAX)",
                cfg.nmax
            );
        }
        let mut ctxv: Vec<u32> = if pld.is_some() {
            ids.clone()
        } else {
            Vec::new()
        };
        let (mut drafted, mut accepted) = (0usize, 0usize);
        // serve-PLD step timing (stderr only): plain steps / s, verifies / s, draft search s, cool-off steps
        let (mut n_plain, mut t_plain, mut n_ver, mut t_ver, mut t_draft, mut n_cool) =
            (0usize, 0f64, 0usize, 0f64, 0f64, 0usize);
        let mut ext = [0u64; 3];
        let mut kh = [0usize; super::engine::VERIFY_MAX_ROWS + 1];
        // plain steps before / after the request's first verify, and verifies: [steps, s, misses, pread s]
        let mut ph = [[0f64; 4]; 3];
        let rs = |e: &Ds41Engine| (e.res_cnt[0] as f64, e.res_t[1]);
        // the token a rejecting verify row already picked (drawn once, as plain decode would)
        let mut pending: Option<u32> = None;
        if finish != "cancel" {
            let mut l = logits.expect("prefill logits");
            while gen < g.max_new {
                if l.iter().any(|x| !x.is_finite()) {
                    finish = "nonfinite";
                    break;
                }
                if let Some((position, a, b)) = logit_probe {
                    if gen == position && pld.is_none() && pending.is_none() {
                        let top = argmax(&l);
                        eprintln!(
                            "ds41 plain logit probe output={gen} top={top} a={a}:{:.9e} b={b}:{:.9e}",
                            l[a], l[b],
                        );
                    }
                }
                let tok = match pending.take() {
                    Some(t) => t,
                    None => choose(&mut l, &g.sp, &recent, &mut rng),
                };
                emit(&format!("T {tok}"));
                gen += 1;
                recent.push(tok as i32);
                if pld.is_some() {
                    ctxv.push(tok);
                }
                if !g.ignore_eos && tok == eos {
                    finish = "stop";
                    break;
                }
                if input.stop.load(Ordering::SeqCst) {
                    finish = "cancel";
                    break;
                }
                if gen >= g.max_new {
                    break;
                }
                let tdr = Instant::now();
                let mut cooling = false;
                let mut d = match (&pld, adapt.as_mut()) {
                    (Some(cfg), Some(ad)) => {
                        if ad.may_draft() {
                            let room = g.max_new - gen;
                            let kv = (super::engine::verify_rows() - 1)
                                .min(ctx.saturating_sub(eng.pos + 2));
                            let cap = ad.k(cfg).min(room).min(kv);
                            if causal_wide {
                                super::pld::draft_causal_wide(
                                    &ctxv,
                                    match hybrid_min {
                                        Some(_)
                                            if hybrid_keep > 0
                                                && last_lookup_accept >= hybrid_keep =>
                                        {
                                            cfg.nmin
                                        }
                                        Some(m) => m,
                                        None => cfg.nmin,
                                    },
                                    cap,
                                    last_lookup_accept,
                                )
                            } else {
                                super::pld::draft(&ctxv, cfg.nmax, cfg.nmin, cap)
                            }
                        } else {
                            n_cool += 1;
                            cooling = true;
                            Vec::new()
                        }
                    }
                    _ => Vec::new(),
                };
                // DSpark P2 (TALUS_DS_DSPARK): when PLD has no draft, the drafter's gated draft through the same verify
                let (mut from_dsp, mut nd) = (false, 0);
                if d.is_empty()
                    && pld.is_some()
                    && eng.dspark_on()
                    && dspark_propose
                    && (!hybrid_cool_only || cooling)
                {
                    let room = g.max_new - gen;
                    let kv =
                        (super::engine::verify_rows() - 1).min(ctx.saturating_sub(eng.pos + 2));
                    d = eng.dspark_propose(tok, room.min(kv))?;
                    from_dsp = !d.is_empty();
                    nd = d.len();
                    hyb_dspark += from_dsp as usize;
                    if let Some(n) = super::pld::dspark_ext() {
                        let full = super::dspark::DSP_BS;
                        let x = super::pld::extend_full(&ctxv, &mut d, full, n, room.min(kv));
                        ext[0] += (x > 0) as u64;
                        ext[1] += x as u64;
                    }
                }
                t_draft += tdr.elapsed().as_secs_f64();
                if hybrid_lazy {
                    super::pld::DSP_PAUSE.store(!cooling, std::sync::atomic::Ordering::Relaxed);
                }
                if d.is_empty() {
                    let ts = Instant::now();
                    let r0 = rs(eng);
                    l = eng.decode(tok, true, None)?.expect("decode logits");
                    let el = ts.elapsed().as_secs_f64();
                    let r1 = rs(eng);
                    let b = &mut ph[usize::from(n_ver > 0)];
                    b[0] += 1.0;
                    b[1] += el;
                    b[2] += r1.0 - r0.0;
                    b[3] += r1.1 - r0.1;
                    n_plain += 1;
                    t_plain += el;
                    if let Some(ad) = adapt.as_mut() {
                        ad.plain(el);
                    }
                    continue;
                }
                let mut seq = vec![tok];
                seq.extend_from_slice(&d);
                let tv = Instant::now();
                let r0 = rs(eng);
                if dev_argmax {
                    super::pld::GREEDY_IDS.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let vres = eng.verify_dec(&seq);
                super::pld::GREEDY_IDS.store(false, std::sync::atomic::Ordering::Relaxed);
                let mut rows = vres?;
                let greedy_ids: Option<Vec<u32>> = (dev_argmax
                    && rows.first().is_some_and(|x| x.len() == 1))
                .then(|| rows.iter().map(|x| x[0].to_bits()).collect());
                if dev_argmax {
                    if greedy_ids.is_some() {
                        dev_ids_n += 1;
                    } else {
                        dev_full_n += 1;
                    }
                }
                let r1 = rs(eng);
                ph[2][0] += 1.0;
                ph[2][2] += r1.0 - r0.0;
                ph[2][3] += r1.1 - r0.1;
                n_ver += 1;
                kh[d.len()] += 1;
                // accept while each row picks the draft token exactly as plain decode would (penalties see the earlier
                // accepted drafts); a non-finite row stops acceptance so the loop's check fires where plain decode's would
                let rng0 = (g.sp.temperature > 0.0).then(|| rng.clone());
                let (a, rej) = match &greedy_ids {
                    // greedy-plain: each row's pick is its argmax (all rows finite here); accept while it equals the draft
                    Some(ids) => {
                        let mut a = 0;
                        while a < d.len() && ids[a] == d[a] {
                            a += 1;
                        }
                        (a, (a < d.len()).then(|| ids[a]))
                    }
                    None => accept_draws(&d, &rows, &g.sp, &recent, &mut rng),
                };
                // greedy keeps re-picking the rejecting row's argmax below; sampled must not draw twice
                pending = rej.filter(|_| rng0.is_some());
                drafted += d.len();
                accepted += a;
                if from_dsp {
                    eng.dspark_note(a.min(nd));
                    ext[2] += a.saturating_sub(nd) as u64;
                } else if let (Some(cfg), Some(ad)) = (&pld, adapt.as_mut()) {
                    last_lookup_accept = a;
                    hyb_lookup += 1;
                    if let Some(t) = cost_thr {
                        cost_hist
                            .push_back((super::pld::hybrid_verify_ms(d.len() + 1), (a + 1) as f64));
                        if cost_hist.len() > cost_win {
                            cost_hist.pop_front();
                        }
                        let (c, n) = cost_hist
                            .iter()
                            .fold((0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1));
                        if cost_hist.len() >= cost_warm && c / n > t {
                            ad.force_cool(cfg);
                            cost_hist.clear();
                            cost_trig += 1;
                        }
                    }
                    ad.update(cfg, a);
                }
                // stream the accepted drafts; EOS / STOP / max_new end the burst at draft j with rows tok + d[..j] kept
                let mut stop_after = None;
                let g0 = gen;
                let (mut n_emit, mut keep, mut fin) =
                    burst_end(&d, a, eos, g.ignore_eos, g0, g.max_new, None);
                for (j, &t) in d[..n_emit].iter().enumerate() {
                    emit(&format!("T {t}"));
                    gen += 1;
                    recent.push(t as i32);
                    ctxv.push(t);
                    if stop_after.is_none() && fin.is_none() && input.stop.load(Ordering::SeqCst) {
                        stop_after = Some(j);
                        (n_emit, keep, fin) =
                            burst_end(&d, a, eos, g.ignore_eos, g0, g.max_new, stop_after);
                    }
                    if j + 1 >= n_emit {
                        break;
                    }
                }
                if let Some(r0) = rng0.filter(|_| fin.is_some()) {
                    rng = r0; // the request ends inside the burst: one draw per emitted token, as plain decode
                    for _ in 0..n_emit {
                        rng.next_u64();
                    }
                }
                eng.verify_keep(keep)?;
                t_ver += tv.elapsed().as_secs_f64();
                if let Some(f) = fin {
                    if f != "length" {
                        finish = f;
                    }
                    break;
                }
                l = match &greedy_ids {
                    // the next step's greedy pick is the argmax of row a: a one-hot row reproduces it exactly
                    Some(ids) => {
                        l.iter_mut().for_each(|x| *x = 0.0);
                        l[ids[a] as usize] = 1.0;
                        l
                    }
                    None => rows.swap_remove(a),
                };
            }
        }
        let decode_ms = ms(td);
        super::pld::DSP_PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
        if dev_argmax {
            eprintln!("ds41 serve device argmax: {dev_ids_n} verifies by ids, {dev_full_n} full readbacks");
        }
        if cost_thr.is_some() {
            eprintln!("ds41 serve hybrid cost switch: {cost_trig} cool-offs");
        }
        if hybrid_min.is_some() && causal_wide {
            eprintln!(
                "ds41 serve hybrid: {hyb_lookup} lookup verifies, {hyb_dspark} DSpark verifies"
            );
        }
        if let Some(line) = eng.dspark_line() {
            eprintln!("{line}");
        }
        if super::pld::dspark_ext().is_some() {
            eprintln!(
                "ds41 dspark ext: {} blocks extended, {} drafted, {} accepted",
                ext[0], ext[1], ext[2]
            );
        }
        {
            eprintln!(
                "ds41 serve pld: {accepted} of {drafted} drafted tokens accepted ({gen} emitted); plain {n_plain} x {:.2} ms, verify {n_ver} x {:.2} ms (K {}), draft search {:.1} ms, cool-off steps {n_cool}, other {:.1} ms",
                1e3 * t_plain / n_plain.max(1) as f64,
                1e3 * t_ver / n_ver.max(1) as f64,
                kh.iter().enumerate().filter(|(_, &c)| c > 0).map(|(k, c)| format!("{k}:{c}")).collect::<Vec<_>>().join(" "),
                1e3 * t_draft,
                decode_ms - 1e3 * (t_plain + t_ver + t_draft)
            );
            let f = |b: &[f64; 4], tm: bool| {
                let n = b[0].max(1.0);
                format!(
                    "{:.0}{} misses {:.2} / step, pread {:.2} ms / step",
                    b[0],
                    if tm {
                        format!(" x {:.2} ms,", 1e3 * b[1] / n)
                    } else {
                        ",".into()
                    },
                    b[2] / n,
                    1e3 * b[3] / n
                )
            };
            eprintln!(
                "ds41 serve pld res: plain before the first verify {} | plain after it {} | verifies {}",
                f(&ph[0], true),
                f(&ph[1], true),
                f(&ph[2], false)
            );
        }
        // per-request sampler mix (one stderr line per request)
        let why = if pld.is_some() {
            "on"
        } else if g.sp.temperature > 0.0 {
            "off(sampled)"
        } else if !serve_pld_on() {
            "off(TALUS_DS_SERVE_PLD=0)"
        } else {
            "off(engine)"
        };
        eprintln!(
            "ds41 serve req: temperature {} top_p {} top_k {} min_p {} penalties {} | serve-PLD {why} | accepted {accepted} of {drafted} | {gen} tok",
            g.sp.temperature,
            g.sp.top_p,
            g.sp.top_k,
            g.sp.min_p,
            !(g.sp.penalty_repeat == 1.0 && g.sp.penalty_freq == 0.0 && g.sp.penalty_present == 0.0)
        );
        tally.add(g.sp.temperature <= 0.0, pld.is_some(), accepted, drafted);
        eprintln!(
            "ds41 serve: prompt {} (reused {start}{}), {:.1} tok/s prefill; {gen} tok at {:.2} tok/s; {finish}",
            ids.len(),
            if take_snap {
                format!(", snapshot at {cut}")
            } else {
                String::new()
            },
            (ids.len() - start) as f64 / (prompt_ms / 1000.0).max(1e-9),
            gen as f64 / (decode_ms / 1000.0).max(1e-9)
        );
        emit(&format!(
            "DONE {gen} {} {prompt_ms:.1} {decode_ms:.1} {finish} {accepted} {drafted} {start}",
            ids.len()
        ));
        heap_release();
        rss_trace(ids.len(), start, take_snap);
    }
    Ok(())
}

/// glibc `struct mallinfo2` (2.33+).
#[repr(C)]
#[derive(Default)]
struct MallInfo2 {
    arena: usize,
    ordblks: usize,
    smblks: usize,
    hblks: usize,
    hblkhd: usize,
    usmblks: usize,
    fsmblks: usize,
    uordblks: usize,
    fordblks: usize,
    keepcost: usize,
}

extern "C" {
    fn mallinfo2() -> MallInfo2;
    fn malloc_trim(pad: usize) -> i32;
    fn mallopt(param: i32, value: i32) -> i32;
}

/// glibc `M_MMAP_THRESHOLD`.
const M_MMAP_THRESHOLD: i32 = -3;
/// Requests at or above this size get their own mmap (returned to the OS on free).
const SERVE_MMAP_THRESHOLD: i32 = 1 << 20;

fn env_on(k: &str) -> bool {
    std::env::var(k).map_or(true, |v| v.trim() != "0")
}

/// Host heap policy of the serve process (Talus 2.0): glibc raises its mmap threshold after the
/// first large free (dynamic threshold, up to 32 MiB), so the per-request prompt / snapshot buffers (0.1-10 MiB, sizes
/// varying with the prompt) then come from the arenas, which fragment: RssAnon grew ~30-35 MiB per soak round with
/// the in-use heap flat (a retention, not a leak). A fixed 1 MiB threshold keeps those buffers on mmap. Kill switch
/// TALUS_DS_MALLOC_MMAP=0 (glibc default); GLIBC_TUNABLES / MALLOC_MMAP_THRESHOLD_ set by the user win.
fn heap_policy() {
    if !env_on("TALUS_DS_MALLOC_MMAP")
        || std::env::var("GLIBC_TUNABLES").is_ok_and(|v| v.contains("mmap_threshold"))
        || std::env::var_os("MALLOC_MMAP_THRESHOLD_").is_some()
    {
        return;
    }
    // SAFETY: glibc mallopt; also turns off the dynamic threshold.
    if unsafe { mallopt(M_MMAP_THRESHOLD, SERVE_MMAP_THRESHOLD) } == 1 {
        eprintln!(
            "ds41 serve: host heap: mmap threshold {} KiB (TALUS_DS_MALLOC_MMAP=0 off)",
            SERVE_MMAP_THRESHOLD >> 10
        );
    }
}

/// After each request: give free heap pages back (malloc_trim(0)). Kill switch TALUS_DS_MALLOC_TRIM=0.
fn heap_release() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| env_on("TALUS_DS_MALLOC_TRIM")) {
        // SAFETY: glibc malloc_trim, no preconditions.
        unsafe { malloc_trim(0) };
    }
}

/// TALUS_DS_RSS_TRACE=1 (diagnostic, opt-in): after each request, stderr `ds41 rss:` with RssAnon / RssFile (kB) and
/// glibc's heap split (main arena + mmapped: in use vs free-but-retained), so a soak can tell a leak (in use grows) from
/// allocator retention (free grows).
fn rss_trace(prompt: usize, reused: usize, snap: bool) {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("TALUS_DS_RSS_TRACE").as_deref() {
        Ok("1") => 1,
        _ => 0,
    });
    if mode == 0 {
        return;
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| {
        status
            .lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
    };
    // SAFETY: glibc mallinfo2 returns the struct by value.
    let m = unsafe { mallinfo2() };
    let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
    eprintln!(
        "ds41 rss: prompt {prompt} reused {reused} snap {} anon {} file {} kB | heap arena {:.1} inuse {:.1} free {:.1} \
         mmap {} blocks {:.1} MiB",
        u8::from(snap),
        kb("RssAnon:"),
        kb("RssFile:"),
        mib(m.arena),
        mib(m.uordblks),
        mib(m.fordblks),
        m.hblks,
        mib(m.hblkhd)
    );
}

#[cfg(test)]
mod tests {
    use super::{accept_draws, burst_end, choose, Mt19937_64, Sampling};

    #[test]
    fn burst_end_rules() {
        let d = [5, 6, 7, 8];
        // all 3 accepted drafts emitted, rows tok + 3 kept, continue
        assert_eq!(burst_end(&d, 3, 99, false, 0, 100, None), (3, 4, None));
        // EOS as draft 1: emit drafts 0..=1, keep tok + d[0], finish stop; ignore_eos keeps going
        let e = [5, 99, 7];
        assert_eq!(
            burst_end(&e, 3, 99, false, 0, 100, None),
            (2, 2, Some("stop"))
        );
        assert_eq!(burst_end(&e, 3, 99, true, 0, 100, None), (3, 4, None));
        // max_new: 10 emitted before, max 12 -> drafts 0, 1 emitted (gen 12), keep tok + d[0]
        assert_eq!(
            burst_end(&d, 4, 99, false, 10, 12, None),
            (2, 2, Some("length"))
        );
        // STOP seen after emitting draft 0
        assert_eq!(
            burst_end(&d, 4, 99, false, 0, 100, Some(0)),
            (1, 1, Some("cancel"))
        );
        // nothing accepted: no burst, keep tok only
        assert_eq!(burst_end(&d, 0, 99, false, 0, 100, None), (0, 1, None));
    }

    /// Sampled speculation emits plain decode's tokens and leaves the RNG where plain decode leaves it, for any drafts.
    #[test]
    fn sampled_accept_is_plain_decode() {
        let nv = 64usize;
        let model = |h: &[u32]| -> Vec<f32> {
            let x = h.iter().rev().take(3).fold(17u64, |a, &t| {
                a.wrapping_mul(6_364_136_223_846_793_005) ^ (t as u64 + 1)
            });
            let mut r = Mt19937_64::new(x);
            (0..nv).map(|_| r.uniform_f64(4.0) as f32).collect()
        };
        let mk = |t: f32, k: i32, tp: f32, rp: f32| {
            let mut s = Sampling::default();
            (s.temperature, s.top_k, s.top_p, s.penalty_repeat) = (t, k, tp, rp);
            s.penalty_last_n = 32;
            s
        };
        let sps = [
            mk(0.2, 0, 1.0, 1.0),
            mk(0.7, 0, 0.9, 1.0),
            mk(1.0, 8, 1.0, 1.0),
            mk(0.5, 0, 1.0, 1.2),
            mk(0.0, 0, 1.0, 1.3),
        ];
        let (mut acc, mut rejected) = (0, 0);
        for seed in 0..200u64 {
            let sp = &sps[seed as usize % sps.len()];
            let max_new = 5 + (seed as usize * 7) % 60;
            let (mut h, mut rec) = (vec![3u32], Vec::<i32>::new());
            let mut rng = Mt19937_64::new(seed);
            while rec.len() < max_new {
                let t = choose(&mut model(&h), sp, &rec, &mut rng);
                h.push(t);
                rec.push(t as i32);
            }
            let (plain, end) = (rec.clone(), rng.next_u64());
            // speculative: drafts are the plain tokens, sometimes wrong, so every reject position occurs
            let (mut h, mut rec) = (vec![3u32], Vec::<i32>::new());
            let mut rng = Mt19937_64::new(seed);
            let mut q = Mt19937_64::new(seed + 1000);
            let mut l = model(&h);
            let mut pending: Option<u32> = None;
            while rec.len() < max_new {
                let tok = match pending.take() {
                    Some(t) => t,
                    None => choose(&mut l, sp, &rec, &mut rng),
                };
                h.push(tok);
                rec.push(tok as i32);
                if rec.len() >= max_new {
                    break;
                }
                let k = (q.next_u64() % 6) as usize;
                let d: Vec<u32> = (0..k)
                    .map(|j| {
                        let w = plain.get(rec.len() + j).map_or(0, |&t| t as u32);
                        if q.next_u64() % 5 == 0 {
                            (w + 1) % nv as u32
                        } else {
                            w
                        }
                    })
                    .collect();
                let rows: Vec<Vec<f32>> = (0..=k)
                    .map(|j| {
                        let mut hh = h.clone();
                        hh.extend_from_slice(&d[..j]);
                        model(&hh)
                    })
                    .collect();
                let rng0 = (sp.temperature > 0.0).then(|| rng.clone());
                let (a, rej) = accept_draws(&d, &rows, sp, &rec, &mut rng);
                pending = rej.filter(|_| rng0.is_some());
                acc += a;
                rejected += rej.is_some() as usize;
                let (n_emit, _, fin) = burst_end(&d, a, 999, true, rec.len(), max_new, None);
                for &t in &d[..n_emit] {
                    h.push(t);
                    rec.push(t as i32);
                }
                if fin.is_some() {
                    if let Some(r0) = rng0 {
                        rng = r0;
                        for _ in 0..n_emit {
                            rng.next_u64();
                        }
                    }
                    break;
                }
                l = rows[a].clone();
            }
            assert_eq!(rec, plain, "seed {seed}");
            assert_eq!(rng.next_u64(), end, "rng seed {seed}");
        }
        assert!(acc > 500 && rejected > 200, "{acc} {rejected}");
    }
}
