//! `talus --model <deepseek41 gguf> ...`: the M3 engine harness (gates G1 / G2 and the mini-model bitwise check).
//!   --kld BASE.dat [--kld-chunks N] [--kld-skip N]   KLD / same-top vs a llama-perplexity --kl-divergence-base file
//!   --prompt-ids F [--gen N] [--out F]                greedy continuation (F: JSON list, {"prompt": [...]}, or text ids)
//!   --ids F [--n T] --dump DIR [--dump-every E] [--logits-every E]   engine-level dumps over T tokens
//!   [--cut N] [--reserve-gib G] [--pb768 P] [--max-ctx N] [--kernels LIB] [--fa-dense [--fa-bpw B] [--fa-pb0 P]]
//!   --prefill-chunk B   batched prompt prefill (MMQ projections, B tokens per chunk) for --kld / --prompt-ids;
//!                       --serve and the cluster worker default to the profile's chunk (edit 1408, chat 2048; 8192
//!                       with --ds-profile off; TALUS_DS_PREFILL_CHUNK overrides, 0 = off);
//!                       each prefill steps down to 4096 / 2048 when MemAvailable is short (TALUS_DS_PF_STEP_GIB)
//!   --pf-check          with --prompt-ids and --prefill-chunk: logits of every prompt position, one-token decode
//!                       vs prefill (KLD, top-1, bitwise rows, by chunk offset); bisect: TALUS_DS_PF_GEMV / _FFN=1
//!   --state-load F / --state-save F / --prefill-stop N   with --prompt-ids: resume from a saved sequence state (its
//!                       history must prefix the prompt), stop after prompt position N, save the state there
//!   --serve             the stdio engine protocol for talus-server (see serve.rs)
//!   --ds-profile P      edit (default) | chat | off: the Talus 2.0 engine profile (TALUS_DS_PROFILE; profile.rs);
//!                       any TALUS_DS_* variable already set wins over the profile
//!   --kld-save F        with --kld: also write our logits as a llama-perplexity KLD base file (same tokens)
//!   --cluster-role head|worker [--cluster-addr HOST:PORT] [--cluster-split L]   Mode 2 (two-box) stage (env
//!                       TALUS_CLUSTER_ROLE / _ADDR / _SPLIT; default 127.0.0.1:7701, split 0 = nearest valid to
//!                       n_layer / 2): the worker owns layers L.. and serves heads (`--serve` etc. are head-only); the
//!                       head owns 0..L, connects after loading and runs every other mode as usual
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use talus_core_api::{CoreError, Result};

use super::engine::{Ds41Engine, Dump, EngineOpts};

#[derive(Default)]
struct Cli {
    model: Option<PathBuf>,
    kld: Option<PathBuf>,
    kld_chunks: usize,
    kld_skip: usize,
    kld_save: Option<PathBuf>,
    pf_check: bool,
    serve: bool,
    state_load: Option<PathBuf>,
    state_save: Option<PathBuf>,
    prefill_stop: Option<usize>,
    prompt: Option<PathBuf>,
    gen: usize,
    out: Option<PathBuf>,
    ids: Option<PathBuf>,
    n: usize,
    dump: Option<PathBuf>,
    dump_every: usize,
    logits_every: usize,
    cl_role: Option<String>,
    pf_set: Option<usize>,
    /// --ds-profile (Talus 2.0: edit | chat | off)
    profile: Option<String>,
    cl_addr: Option<String>,
    cl_split: Option<u32>,
    opts: EngineOpts,
    /// DSpark P1a: --dspark-replay trace prefixes (comma-separated), sidecar, experts side file, output, max passes / trace
    dsp_replay: Option<String>,
    dsp_sidecar: Option<PathBuf>,
    dsp_experts: Option<PathBuf>,
    dsp_max: usize,
}

fn bad(reason: String) -> CoreError {
    CoreError::InvalidArgument { reason }
}

fn parse(argv: &[String]) -> Result<Cli> {
    let mut c = Cli {
        kld_chunks: usize::MAX,
        gen: 64,
        n: usize::MAX,
        dump_every: 1,
        logits_every: 1,
        ..Default::default()
    };
    let mut i = 0;
    let val = |i: &mut usize| -> Result<String> {
        *i += 1;
        argv.get(*i)
            .cloned()
            .ok_or_else(|| bad(format!("{} needs a value", argv[*i - 1])))
    };
    let num =
        |s: String| -> Result<usize> { s.parse().map_err(|_| bad(format!("bad number {s}"))) };
    while i < argv.len() {
        match argv[i].as_str() {
            "--model" | "-m" | "--native" => c.model = Some(val(&mut i)?.into()),
            "--kld" => c.kld = Some(val(&mut i)?.into()),
            "--kld-chunks" => c.kld_chunks = num(val(&mut i)?)?,
            "--kld-skip" => c.kld_skip = num(val(&mut i)?)?,
            "--pf-check" => c.pf_check = true,
            "--serve" | "--engine-protocol" => c.serve = true,
            "--state-load" => c.state_load = Some(val(&mut i)?.into()),
            "--state-save" => c.state_save = Some(val(&mut i)?.into()),
            "--prefill-stop" => c.prefill_stop = Some(num(val(&mut i)?)?),
            "--kld-save" => c.kld_save = Some(val(&mut i)?.into()),
            "--prefill-chunk" => c.pf_set = Some(num(val(&mut i)?)?),
            "--ds-profile" => c.profile = Some(val(&mut i)?),
            "--prompt-ids" => c.prompt = Some(val(&mut i)?.into()),
            "--gen" => c.gen = num(val(&mut i)?)?,
            "--dspark-replay" => c.dsp_replay = Some(val(&mut i)?),
            "--dspark-sidecar" => c.dsp_sidecar = Some(val(&mut i)?.into()),
            "--dspark-experts" => c.dsp_experts = Some(val(&mut i)?.into()),
            "--dspark-max" => c.dsp_max = num(val(&mut i)?)?,
            "--out" => c.out = Some(val(&mut i)?.into()),
            "--ids" => c.ids = Some(val(&mut i)?.into()),
            "--n" => c.n = num(val(&mut i)?)?,
            "--dump" => c.dump = Some(val(&mut i)?.into()),
            "--dump-every" => c.dump_every = num(val(&mut i)?)?,
            "--logits-every" => c.logits_every = num(val(&mut i)?)?,
            "--cut" => c.opts.cut = Some(num(val(&mut i)?)?),
            "--reserve-gib" => {
                c.opts.reserve_gib = Some(
                    val(&mut i)?
                        .parse()
                        .map_err(|_| bad("--reserve-gib".into()))?,
                )
            }
            "--pb768" => c.opts.pb768 = num(val(&mut i)?)?,
            "--max-ctx" | "--max-context" => c.opts.max_ctx = num(val(&mut i)?)?,
            "--kernels" => c.opts.kernels = Some(val(&mut i)?.into()),
            "--fa-dense" => c.opts.fa_dense = true,
            "--fa-bpw" => c.opts.fa_bpw = num(val(&mut i)?)?,
            "--fa-pb0" => c.opts.fa_pb0 = num(val(&mut i)?)?,
            "--xstore-gib" => {
                c.opts.xstore_gib = Some(
                    val(&mut i)?
                        .parse()
                        .map_err(|_| bad("--xstore-gib".into()))?,
                )
            }
            "--xstore-spares" => c.opts.xstore_spares = num(val(&mut i)?)? as u32,
            "--xstore-auto" => c.opts.xstore_auto = true,
            "--xstore-warm" => c.opts.xstore_warm = Some(val(&mut i)?.into()),
            "--floor-gib" => {
                c.opts.floor_gib = val(&mut i)?
                    .parse()
                    .map_err(|_| bad("--floor-gib".into()))?
            }
            "--xstore-margin-gib" => {
                c.opts.margin_gib = val(&mut i)?
                    .parse()
                    .map_err(|_| bad("--xstore-margin-gib".into()))?
            }
            "--cluster-role" => c.cl_role = Some(val(&mut i)?),
            "--cluster-addr" => c.cl_addr = Some(val(&mut i)?),
            "--cluster-split" => c.cl_split = Some(num(val(&mut i)?)? as u32),
            a if i == 0 && !a.starts_with('-') => {}
            a => return Err(bad(format!("deepseek41: unknown argument {a}"))),
        }
        i += 1;
    }
    c.opts.cluster =
        talus_cluster::Spec::from_parts(c.cl_role.as_deref(), c.cl_addr.as_deref(), c.cl_split)
            .map_err(bad)?;
    let worker = matches!(&c.opts.cluster, Some(s) if s.role == talus_cluster::Role::Worker);
    c.opts.prefill_chunk = match c.pf_set {
        Some(b) => b,
        None if c.serve || worker => match std::env::var("TALUS_DS_PREFILL_CHUNK") {
            Ok(v) => num(v)?,
            // the profile's validated chunk (edit 1408, chat 2048), else the v0.1.9 serve default
            Err(_) => super::profile::select(c.profile.as_deref())
                .map_err(bad)?
                .prefill_chunk()
                .unwrap_or(SERVE_PREFILL_CHUNK),
        },
        None => 0,
    };
    Ok(c)
}

/// `--serve` (and the cluster worker) default `--prefill-chunk` (M6: 2048 at first,
/// 8192 since 2.0): 8192 reads the streamed experts 4x less often than 2048 at the same logits (faster at 32K at the
/// same memory floor). Each prefill steps the chunk down while MemAvailable is short (`step_margin` in
/// prefill.rs). Kill switch TALUS_DS_PREFILL_CHUNK=2048 / 512 (0 = one-token prefill); an explicit --prefill-chunk
/// wins.
pub const SERVE_PREFILL_CHUNK: usize = 8192;

fn io(p: &Path) -> impl Fn(std::io::Error) -> CoreError + '_ {
    move |e| CoreError::IoError {
        message: format!("{}: {e}", p.display()),
    }
}

/// Token ids from a JSON list, a JSON object's "prompt" / "tokens" list, or whitespace / comma separated text.
fn read_ids(p: &Path) -> Result<Vec<u32>> {
    let s = std::fs::read_to_string(p).map_err(io(p))?;
    let mut body = s.as_str();
    if body.trim_start().starts_with('{') {
        let k = ["\"prompt\"", "\"tokens\""]
            .iter()
            .find_map(|k| body.find(k))
            .ok_or_else(|| bad("no prompt/tokens key".into()))?;
        let r = &body[k..];
        let (a, b) = (
            r.find('[').ok_or_else(|| bad("no list".into()))?,
            r.find(']').ok_or_else(|| bad("no list end".into()))?,
        );
        body = &r[a + 1..b];
    }
    let s = body.replace(['[', ']'], " ");
    Ok(s.split(|ch: char| ch.is_whitespace() || ch == ',')
        .filter(|x| !x.is_empty())
        .filter_map(|x| x.parse().ok())
        .collect())
}

/// JSON list of the k largest logits as [id, log-softmax] pairs, descending.
fn top_logprobs(l: &[f32], k: usize) -> String {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    let mut idx: Vec<usize> = (0..l.len()).collect();
    let k = k.min(l.len());
    idx.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| l[b].total_cmp(&l[a]));
    idx.truncate(k);
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
    let v: Vec<String> = idx
        .iter()
        .map(|&i| format!("[{i}, {:.5}]", l[i] as f64 - lse))
        .collect();
    format!("[{}]", v.join(", "))
}

enum PldSnap {
    Full(super::engine::Snapshot),
    Light(super::engine::LightSnap),
}

impl PldSnap {
    fn restore(&self, eng: &mut Ds41Engine) -> Result<()> {
        match self {
            PldSnap::Full(s) => eng.restore(s),
            PldSnap::Light(s) => eng.restore_light(s),
        }
    }
}

#[derive(Default)]
struct PldStats {
    replays: u64,
    /// wall seconds: snapshot, verify prefill, restore, replay prefill, plain decode steps
    t: [f64; 5],
    verifies: u64,
    drafted: u64,
    accepted: u64,
    plain: u64,
    kld_sum: f64,
    kld_max: f64,
    kld_n: u64,
    am_eq: u64,
    /// TALUS_DS_VERIFY_DEC check: verify rows bitwise equal to the decode logits
    bit_eq: u64,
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

fn run_kld(c: &Cli, eng: &mut Ds41Engine) -> Result<()> {
    let path = c.kld.as_ref().unwrap();
    let mut f = std::fs::File::open(path).map_err(io(path))?;
    let mut hdr = [0u8; 20];
    f.read_exact(&mut hdr).map_err(io(path))?;
    if &hdr[..8] != b"_logits_" {
        return Err(bad("not a llama-perplexity logits file".into()));
    }
    let n_ctx = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let n_vocab = i32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let n_chunk_file = i32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    if n_vocab != eng.n_vocab() {
        return Err(bad(format!("vocab {n_vocab} != {}", eng.n_vocab())));
    }
    let mut tb = vec![0u8; n_ctx * n_chunk_file * 4];
    f.read_exact(&mut tb).map_err(io(path))?;
    let tokens: Vec<u32> = tb
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
        .collect();
    let first = n_ctx / 2;
    let n_tok = n_ctx - 1 - first;
    let nv = 2 * n_vocab.div_ceil(2) + 4;
    let n_chunk = c.kld_chunks.min(n_chunk_file.saturating_sub(c.kld_skip));
    let (mut s_kld, mut s_kld2, mut same, mut count) = (0f64, 0f64, 0usize, 0usize);
    let (mut s_nll, mut s_nll_base) = (0f64, 0f64);
    let mut kvals: Vec<f32> = vec![];
    let mut base = vec![0u8; n_tok * nv * 2];
    for _ in 0..c.kld_skip {
        f.read_exact(&mut base).map_err(io(path))?;
    }
    let mut save = match &c.kld_save {
        Some(sp) => {
            let mut w = std::io::BufWriter::new(std::fs::File::create(sp).map_err(io(sp))?);
            let mut h = Vec::with_capacity(20 + n_ctx * n_chunk * 4);
            h.extend_from_slice(b"_logits_");
            h.extend_from_slice(&(n_ctx as u32).to_le_bytes());
            h.extend_from_slice(&(n_vocab as i32).to_le_bytes());
            h.extend_from_slice(&(n_chunk as i32).to_le_bytes());
            for t in &tokens[c.kld_skip * n_ctx..(c.kld_skip + n_chunk) * n_ctx] {
                h.extend_from_slice(&(*t as i32).to_le_bytes());
            }
            std::io::Write::write_all(&mut w, &h).map_err(io(sp))?;
            Some((w, sp.clone()))
        }
        None => None,
    };
    let mut raw = std::env::var_os("TALUS_DS_KLD_RAW_FILE")
        .map(|path| {
            let path = std::path::PathBuf::from(path);
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map(std::io::BufWriter::new)
                .map_err(io(&path))
        })
        .transpose()?;
    let mut raw_row = vec![0u8; if raw.is_some() { 4 * n_vocab } else { 0 }];
    let pf = eng.prefill_chunk() > 0;
    let ffn_capture = match (
        std::env::var_os("TALUS_DS_KLD_L38_CAPTURE"),
        std::env::var("TALUS_DS_KLD_L38_ROWS").ok(),
    ) {
        (Some(dir), Some(positions)) if n_chunk == 1 && pf => {
            let positions = positions
                .split(',')
                .map(str::parse::<usize>)
                .collect::<std::result::Result<std::collections::BTreeSet<_>, _>>()
                .map_err(|_| bad("invalid L38 capture positions".into()))?;
            if positions.is_empty() || positions.len() > 32 {
                return Err(bad("L38 capture requires 1–32 positions".into()));
            }
            let dir = PathBuf::from(dir);
            std::fs::create_dir(&dir).map_err(io(&dir))?;
            Some((
                positions,
                Dump {
                    dir,
                    every: 1,
                    logits_every: 0,
                    only_ffn_layer: Some(38),
                },
            ))
        }
        (None, None) => None,
        _ => {
            return Err(bad(
                "L38 capture needs both settings and one KLD chunk".into()
            ))
        }
    };
    for ci in 0..n_chunk {
        let ch = c.kld_skip + ci;
        f.read_exact(&mut base).map_err(io(path))?;
        let toks = &tokens[ch * n_ctx..(ch + 1) * n_ctx];
        eng.reset()?;
        let (st0, ss0) = (eng.staged_bytes, eng.t_stage);
        let t0 = Instant::now();
        let (mut ck, mut cn) = (0f64, 0usize);
        let mut row = |p: usize, l: &[f32]| -> Result<()> {
            if let Some((w, sp)) = save.as_mut() {
                std::io::Write::write_all(w, &kld_row(l, nv)).map_err(io(sp))?;
            }
            if let Some(writer) = raw.as_mut() {
                for (value, output) in l.iter().zip(raw_row.chunks_exact_mut(4)) {
                    output.copy_from_slice(&value.to_le_bytes());
                }
                std::io::Write::write_all(writer, &raw_row)
                    .map_err(|error| bad(format!("raw KLD output: {error}")))?;
            }
            let i = p - first;
            let b = &base[i * nv * 2..(i + 1) * nv * 2];
            let scale = f32::from_le_bytes(b[0..4].try_into().unwrap());
            let min_lp = f32::from_le_bytes(b[4..8].try_into().unwrap());
            let q = |j: usize| u16::from_le_bytes([b[8 + 2 * j], b[9 + 2 * j]]) as f32;
            let imax = argmax(l);
            let mx = l[imax];
            let se: f64 = l.iter().map(|&v| ((v - mx) as f64).exp()).sum();
            let lse = mx + se.ln() as f32;
            let tk = toks[p + 1] as usize;
            s_nll += (lse - l[tk]) as f64;
            s_nll_base += -(scale * q(tk) + min_lp) as f64;
            let (mut sum, mut pbm, mut ib) = (0f64, 0f32, 0usize);
            for j in 0..n_vocab {
                let plb = scale * q(j) + min_lp;
                if j == 0 || plb > pbm {
                    pbm = plb;
                    ib = j;
                }
                if plb > -16.0 {
                    sum += (plb.exp() * (plb - l[j] + lse)) as f64;
                }
            }
            s_kld += sum;
            s_kld2 += sum * sum;
            kvals.push(sum as f32);
            count += 1;
            same += (imax == ib) as usize;
            ck += sum;
            cn += 1;
            if p % 256 == 255 {
                eprintln!(
                    "  chunk {} pos {p}: running chunk KLD {:.6} ({:.2} tok/s)",
                    ch + 1,
                    ck / cn as f64,
                    (p + 1) as f64 / t0.elapsed().as_secs_f64()
                );
            }
            Ok(())
        };
        if let Some(value) = std::env::var_os("TALUS_DS_KLD_DECODE_FROM") {
            let split = value
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&p| p > 0 && p < n_ctx - 1 && pf)
                .ok_or_else(|| talus_core_api::CoreError::InvalidArgument {
                    reason: "invalid TALUS_DS_KLD_DECODE_FROM or prefill disabled".into(),
                })?;
            if let Some((positions, _)) = &ffn_capture {
                if positions.iter().any(|&p| p < split || p >= n_ctx - 1) {
                    return Err(bad("L38 capture positions must be in serial decode".into()));
                }
            }
            let gate_probe = match (
                std::env::var_os("TALUS_DS_KLD_GATE_PROBE_DIR"),
                std::env::var("TALUS_DS_KLD_GATE_PROBE_ROWS").ok(),
                std::env::var("TALUS_DS_KLD_GATE_PROBE_MODE").ok(),
            ) {
                (None, None, None) => None,
                (Some(dir), Some(positions), Some(mode)) if n_chunk == 1 => {
                    let positions = positions
                        .split(',')
                        .map(str::parse::<usize>)
                        .collect::<std::result::Result<std::collections::BTreeSet<_>, _>>()
                        .map_err(|_| bad("invalid gate probe positions".into()))?;
                    if positions.is_empty()
                        || positions.len() > 16
                        || positions.iter().any(|&p| p < split || p >= n_ctx - 1)
                    {
                        return Err(bad("gate probe needs 1–16 serial positions".into()));
                    }
                    let dir = PathBuf::from(dir);
                    let replay = match mode.as_str() {
                        "capture" => {
                            std::fs::create_dir(&dir).map_err(io(&dir))?;
                            false
                        }
                        "replay" => true,
                        _ => return Err(bad("unknown gate probe mode".into())),
                    };
                    Some(super::engine::GateProbe {
                        dir,
                        positions,
                        replay,
                    })
                }
                _ => return Err(bad("incomplete gate probe settings".into())),
            };
            eprintln!("ds41 kld: stock prefill to {split}, forced serial decode thereafter");
            if let Some(path) = std::env::var_os("TALUS_DS_KLD_L38_EXACT_MASK") {
                if n_chunk != 1 {
                    return Err(bad("stock gate recovery requires one KLD chunk".into()));
                }
                let mode = std::env::var("TALUS_DS_KLD_L38_EXACT_PHASE")
                    .unwrap_or_else(|_| "decode".into());
                let (prefill, decode) = match mode.as_str() {
                    "prefill" => (true, false),
                    "decode" => (false, true),
                    "both" => (true, true),
                    _ => return Err(bad("unknown gate recovery phase".into())),
                };
                let partition = match std::env::var("TALUS_DS_KLD_L38_EXACT_DISPATCH").as_deref() {
                    Ok("partition") => true,
                    Ok("additive") | Err(std::env::VarError::NotPresent) => false,
                    _ => return Err(bad("unsupported L38 gate recovery dispatch".into())),
                };
                eng.set_gate_recovery(Path::new(&path), prefill, decode, partition)?;
            }
            if let Ok(value) = std::env::var("TALUS_DS_KLD_L38_DYNAMIC_TOP") {
                let serial_static = std::env::var_os("TALUS_DS_KLD_L38_EXACT_MASK").is_some()
                    && std::env::var("TALUS_DS_KLD_L38_EXACT_PHASE").as_deref() != Ok("prefill");
                if n_chunk != 1 || serial_static {
                    return Err(bad(
                        "on-demand gate requires one KLD chunk and no static serial mask".into(),
                    ));
                }
                let top = value
                    .parse::<usize>()
                    .map_err(|_| bad("invalid on-demand L38 width".into()))?;
                eng.set_gate_on_demand(top)?;
            }
            eng.prefill(&toks[..split], first.min(split), &mut |p, l| row(p, l))?;
            eng.gate_probe = gate_probe;
            for (p, &tok) in toks.iter().enumerate().take(n_ctx - 1).skip(split) {
                let dump = ffn_capture
                    .as_ref()
                    .and_then(|(positions, dump)| positions.contains(&p).then_some(dump));
                if let Some(l) = eng.decode(tok, p >= first, dump)? {
                    row(p, &l)?;
                }
            }
        } else if ffn_capture.is_some() {
            return Err(bad("L38 capture requires forced serial decode".into()));
        } else if pf {
            eng.prefill(&toks[..n_ctx - 1], first, &mut |p, l| row(p, l))?;
        } else {
            for (p, &tok) in toks.iter().enumerate().take(n_ctx - 1) {
                if let Some(l) = eng.decode(tok, p >= first, None)? {
                    row(p, &l)?;
                }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "kld chunk {} : {:.6} (eval {:.1} s, {:.2} tok/s, staged {:.2} GB in {:.1} s) | running mean {:.6} same top {:.2}%",
            ch + 1,
            ck / cn.max(1) as f64,
            dt,
            (n_ctx - 1) as f64 / dt,
            (eng.staged_bytes - st0) as f64 / 1e9,
            eng.t_stage - ss0,
            s_kld / count as f64,
            100.0 * same as f64 / count as f64
        );
    }
    if let Some((mut w, sp)) = save {
        std::io::Write::flush(&mut w).map_err(io(&sp))?;
        eprintln!("ds41: wrote KLD base {}", sp.display());
    }
    if let Some(mut writer) = raw {
        std::io::Write::flush(&mut writer)
            .map_err(|error| bad(format!("raw KLD output: {error}")))?;
    }
    if count < 2 {
        return Err(bad("no KLD rows".into()));
    }
    let mean = s_kld / count as f64;
    let unc = ((s_kld2 / count as f64 - mean * mean) / (count as f64 - 1.0))
        .max(0.0)
        .sqrt();
    kvals.sort_by(|a, b| a.total_cmp(b));
    let p = same as f64 / count as f64;
    println!(
        "Mean    KLD: {mean:10.6} ± {unc:10.6}\nMedian  KLD: {:10.6}\nSame top p: {:6.3} ± {:5.3} %\nMean ln(PPL(Q)/PPL(base)): {:.6}\ncount {count}",
        kvals[kvals.len() / 2],
        100.0 * p,
        100.0 * (p * (1.0 - p) / (count as f64 - 1.0)).sqrt(),
        (s_nll - s_nll_base) / count as f64
    );
    Ok(())
}

/// One row of a llama-perplexity KLD base file: scale, min log-prob (f32 each), then the logits as u16 steps of
/// `scale` above max(min, max - 16), in `nv` u16 slots (the reader in run_kld is the inverse).
fn kld_row(l: &[f32], nv: usize) -> Vec<u8> {
    let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mn = l
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min)
        .max(mx - 16.0);
    let se: f64 = l.iter().map(|&v| ((v - mx) as f64).exp()).sum();
    let lse = mx + se.ln() as f32;
    let scale = (mx - mn) / 65535.0;
    let mut out = vec![0u8; nv * 2];
    out[0..4].copy_from_slice(&scale.to_le_bytes());
    out[4..8].copy_from_slice(&(mn - lse).to_le_bytes());
    for (j, &v) in l.iter().enumerate() {
        let q = ((v - mn) / scale).round().clamp(0.0, 65535.0) as u16;
        out[8 + 2 * j..10 + 2 * j].copy_from_slice(&q.to_le_bytes());
    }
    out
}

fn run_pf_check(c: &Cli, eng: &mut Ds41Engine) -> Result<()> {
    let prompt = read_ids(c.prompt.as_ref().unwrap())?;
    let bc = eng.prefill_chunk();
    if prompt.is_empty() || bc == 0 {
        return Err(bad(
            "--pf-check needs --prompt-ids and --prefill-chunk".into()
        ));
    }
    eng.reset()?;
    let mut refl = Vec::with_capacity(prompt.len());
    for &t in &prompt {
        refl.push(eng.decode(t, true, None)?.unwrap());
    }
    eng.reset()?;
    let nb = bc.div_ceil(64);
    let (mut sk, mut stop, mut sbit, mut cnt) = (0f64, 0usize, 0usize, 0usize);
    let mut by_off = vec![(0f64, 0usize); nb];
    let mut by_chunk: Vec<(f64, usize)> = Vec::new();
    let mut worst: Vec<(f64, usize)> = Vec::new();
    // TALUS_PFC_HEAD=N: also print position, KLD and top-1 match for the first N positions
    let head_n: usize = std::env::var("TALUS_PFC_HEAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut head: Vec<String> = Vec::new();
    eng.prefill(&prompt, 0, &mut |p, l| {
        let r = &refl[p];
        let lse = |v: &[f32]| {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (lr, lq) = (lse(r), lse(l));
        let kl: f64 = r
            .iter()
            .zip(l)
            .map(|(&a, &b)| {
                let pa = a as f64 - lr;
                pa.exp() * (pa - (b as f64 - lq))
            })
            .sum();
        sk += kl;
        cnt += 1;
        stop += (argmax(r) == argmax(l)) as usize;
        sbit += (r.iter().zip(l).all(|(a, b)| a.to_bits() == b.to_bits())) as usize;
        let o = &mut by_off[(p % bc) / 64];
        o.0 += kl;
        o.1 += 1;
        if by_chunk.len() <= p / bc {
            by_chunk.push((0.0, 0));
        }
        by_chunk[p / bc].0 += kl;
        by_chunk[p / bc].1 += 1;
        worst.push((kl, p));
        if p < head_n {
            let m = if argmax(r) == argmax(l) { "" } else { "*" };
            head.push(format!("{p}:{kl:.4}{m}"));
        }
        Ok(())
    })?;
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "pf-check: {cnt} positions, chunk {bc}: mean KLD {:.6}, top-1 {:.2} %, bitwise rows {sbit}",
        sk / cnt as f64,
        100.0 * stop as f64 / cnt as f64
    );
    let fmt = |v: &[(f64, usize)]| {
        v.iter()
            .map(|(k, n)| format!("{:.5}", k / (*n).max(1) as f64))
            .collect::<Vec<_>>()
            .join(" ")
    };
    println!("pf-check: KLD by chunk offset /64: {}", fmt(&by_off));
    println!("pf-check: KLD by chunk: {}", fmt(&by_chunk));
    let w: Vec<String> = worst
        .iter()
        .take(12)
        .map(|(k, p)| format!("{p}:{k:.4}"))
        .collect();
    println!("pf-check: worst {}", w.join(" "));
    if head_n > 0 {
        println!("pf-check: head (* = top-1 differs) {}", head.join(" "));
    }
    Ok(())
}

fn run_gen(c: &Cli, eng: &mut Ds41Engine) -> Result<()> {
    let prompt = read_ids(c.prompt.as_ref().unwrap())?;
    if prompt.is_empty() {
        return Err(bad("empty prompt".into()));
    }
    eng.reset()?;
    let tl = Instant::now();
    if let Some(f) = &c.state_load {
        eng.state_load(f)?;
        if eng.pos >= prompt.len() || eng.hist() != &prompt[..eng.pos] {
            return Err(bad(format!(
                "{}: saved history is not a proper prefix of the prompt",
                f.display()
            )));
        }
        eprintln!(
            "ds41 state: loaded {} (pos {}) in {:.1} s",
            f.display(),
            eng.pos,
            tl.elapsed().as_secs_f64()
        );
    }
    let p0 = eng.pos;
    let end = c.prefill_stop.map_or(prompt.len(), |s| s.min(prompt.len()));
    if end <= p0 {
        return Err(bad(format!(
            "--prefill-stop {end} <= resumed position {p0}"
        )));
    }
    let toks = &prompt[p0..end];
    let stop = end < prompt.len();
    let t0 = Instant::now();
    let mut last = None;
    if eng.prefill_chunk() > 0 {
        let want = if stop { usize::MAX } else { toks.len() - 1 };
        eng.prefill(toks, want, &mut |_, l| {
            last = Some(l.to_vec());
            Ok(())
        })?;
    } else {
        for (i, &t) in toks.iter().enumerate() {
            last = eng.decode(t, !stop && i + 1 == toks.len(), None)?;
        }
    }
    let tp = t0.elapsed().as_secs_f64();
    let prompt = &prompt[p0..end];
    if let Some(f) = &c.state_save {
        let ts = Instant::now();
        let b = eng.state_save(f, serde_json::json!({"prefill_chunk": eng.prefill_chunk()}))?;
        eprintln!(
            "ds41 state: saved {} (pos {}, {:.1} MB) in {:.1} s",
            f.display(),
            eng.pos,
            b as f64 / 1e6,
            ts.elapsed().as_secs_f64()
        );
    }
    if stop {
        eprintln!(
            "ds41 prefill: chunk {}, {} tok in {tp:.1} s = {:.1} tok/s (stopped at {end})",
            eng.prefill_chunk(),
            prompt.len(),
            prompt.len() as f64 / tp
        );
        let js = format!(
            "{{\"prompt_len\": {}, \"pos\": {}, \"stopped\": true}}",
            prompt.len(),
            eng.pos
        );
        println!("{js}");
        if let Some(o) = &c.out {
            std::fs::write(o, &js).map_err(io(o))?;
        }
        return Ok(());
    }
    if eng.prefill_chunk() > 0 {
        let (ts, bs) = eng.prefill_stream_stats();
        eprintln!(
            "ds41 prefill: chunk {}, {} tok in {tp:.1} s = {:.1} tok/s; expert streaming / unpack {ts:.1} s, {:.2} GB read",
            eng.prefill_chunk(),
            prompt.len(),
            prompt.len() as f64 / tp,
            bs as f64 / 1e9
        );
        if let Some((pa, pl)) = eng.prefill_prof() {
            let tot: f64 = pa.iter().sum();
            let secs: Vec<String> = super::engine::PF_PROF_NAMES
                .iter()
                .zip(pa)
                .map(|(k, v)| format!("{k} {v:.2} s ({:.1} ms/tok)", v * 1e3 / prompt.len() as f64))
                .collect();
            eprintln!("ds41 pf prof: total {tot:.2} s; {}", secs.join(", "));
            let ls: Vec<String> = pl.iter().map(|v| format!("{v:.2}")).collect();
            eprintln!("ds41 pf prof ffn s per layer: {}", ls.join(" "));
            if let Some(ac) = eng.prefill_prof_ac() {
                let f0 = super::engine::PF_FFN0;
                let fmt = |r: std::ops::Range<usize>| -> String {
                    super::engine::PF_AC_NAMES[r.clone()]
                        .iter()
                        .zip(&ac[r])
                        .map(|(k, v)| {
                            format!("{k} {v:.2} s ({:.2} ms/tok)", v * 1e3 / prompt.len() as f64)
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                eprintln!("ds41 pf prof attn_core: {}", fmt(0..f0));
                let n = super::engine::PF_FFN_N;
                eprintln!("ds41 pf prof ffn resident: {}", fmt(f0..f0 + n));
                eprintln!("ds41 pf prof ffn streamed: {}", fmt(f0 + n..f0 + 2 * n));
            }
            if let Some(fa) = eng.prefill_prof_fa() {
                let st: Vec<String> = ["win", "rlo", "rhi"]
                    .iter()
                    .zip(fa)
                    .map(|(k, [n, kv, pb])| {
                        let d = n.max(1.0);
                        format!(
                            "{k} rows {n:.0} avg n_kv {:.1} avg pb {:.2}",
                            kv / d,
                            pb / d
                        )
                    })
                    .collect();
                eprintln!("ds41 pf prof fa: {}", st.join("; "));
            }
        }
    }
    let mut out = Vec::with_capacity(c.gen);
    let _ = eng.prof_take();
    // decode-phase markers on stderr (harness /proc/<pid>/io sampling) and staged-expert bytes of the gen phase
    eprintln!("ds41 gen: decode start");
    let (st0, ss0) = (eng.staged_bytes, eng.t_stage);
    let rc0 = eng.res_cnt;
    let (rt0, rn0) = (eng.res_t, eng.res_calls);
    // PLD: expert streaming and TALUS_DS_PF_PROF sections of the verify / replay prefills = their diff over the gen phase
    let pst0 = eng.prefill_stream_stats();
    let pprof0 = eng.prefill_prof().map(|p| p.0.clone());
    let t1 = Instant::now();
    let mut l = last.unwrap();
    // FNV-1a over the bits of every generated step's logits: store-on vs staging must match bitwise
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    // TALUS_DS_GEN_TOPK=N: also report each step's top-N (id, log-softmax) for greedy-divergence diagnosis
    let topk: usize = std::env::var("TALUS_DS_GEN_TOPK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut tops: Vec<String> = Vec::new();
    // TALUS_DS_TOK_MS=1: also report each decode step's wall ms (and, on a cluster head, the worker's ms)
    let tok_ms = std::env::var("TALUS_DS_TOK_MS").is_ok_and(|v| v.trim() == "1");
    let mut tms: Vec<f64> = Vec::new();
    let w0 = eng.cluster_step_us().map_or(0, |v| v.len());
    // TALUS_DS_VERIFY_DEC (default on): drafts verified on the decode path (verify_dec / verify_keep), bitwise with plain
    // decode. Engines that cannot run it (expert store, streamed layers, clusters, traces, ...) fall back to plain
    // decode unless VERIFY_DEC=1 was asked for.
    let vd_why = eng.vd_unsupported();
    let vdec =
        super::engine::verify_dec_on() && (vd_why.is_none() || super::engine::verify_dec_asked());
    // TALUS_DS_VERIFY_DEC_K=2,3,4: cost bench, plain steps alternating with verifies of K drafts (K cycling over the list;
    // the PLD draft padded with a context span); the output stays plain decode's
    let vks: Vec<usize> = std::env::var("TALUS_DS_VERIFY_DEC_K")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|x| x.trim().parse().ok())
                .filter(|&k: &usize| (1..super::engine::verify_rows()).contains(&k))
                .collect()
        })
        .unwrap_or_default();
    let vdec = vdec || !vks.is_empty();
    let (mut vstep, mut vki) = (0usize, 0usize);
    let mut vplain = (0u64, 0f64);
    let pld = super::pld::PldCfg::from_env().filter(|cfg| {
        if !cfg.asked {
            return vdec;
        }
        let ok = eng.prefill_chunk() > 0 || vdec;
        if !ok {
            eprintln!(
                "ds41: warning: TALUS_DS_PLD needs --prefill-chunk (batched verify); plain decode"
            );
        }
        ok
    });
    let mut ctx: Vec<u32> = eng.hist().to_vec();
    let mut ps = PldStats::default();
    let mut adapt = pld.as_ref().map(super::pld::Adapt::new);
    if let Some(cfg) = pld.as_ref().filter(|c| c.kadapt) {
        eprintln!(
            "ds41 gen: PLD adaptive draft length on (TALUS_DS_PLD_KADAPT; K 3..{})",
            cfg.kmax
        );
    }
    if let Some(cfg) = pld.as_ref().filter(|c| c.nmax != 4) {
        eprintln!(
            "ds41 gen: PLD longest suffix {} (TALUS_DS_PLD_NMAX)",
            cfg.nmax
        );
    }
    // TALUS_DS_DSPARK_EXT: [blocks extended, tokens added, added tokens accepted]
    let mut ext = [0u64; 3];
    // Diagnostic only. Buffer trace rows and print them after timed decode.
    let trace_rounds =
        std::env::var("TALUS_DS_VERIFY_ROUNDS").is_ok_and(|value| value.trim() == "1");
    let mut round_trace = Vec::new();
    while out.len() < c.gen {
        for x in &l {
            hash = (hash ^ x.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let tok = argmax(&l) as u32;
        out.push(tok);
        ctx.push(tok);
        if topk > 0 {
            tops.push(top_logprobs(&l, topk));
        }
        if out.len() == c.gen {
            break;
        }
        let ts = Instant::now();
        // draft tokens beyond the gen budget are not needed: out gains a + 1 tokens for a accepted
        let room = c.gen - out.len() - 1;
        let mut d = match (&pld, adapt.as_mut()) {
            (Some(cfg), Some(ad)) if room > 0 && vks.is_empty() => {
                if ad.may_draft() {
                    // verify_dec takes at most VERIFY_MAX_ROWS rows (the token + drafts)
                    let kv = if vdec {
                        (super::engine::verify_rows() - 1)
                            .min(eng.max_ctx().saturating_sub(eng.hist().len() + 1))
                    } else {
                        usize::MAX
                    };
                    super::pld::draft(&ctx, cfg.nmax, cfg.nmin, ad.k(cfg).min(room).min(kv))
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        if !vks.is_empty() {
            vstep += 1;
            if vstep % 2 == 0 && room > 0 {
                let kq = vks[vki % vks.len()].min(room);
                vki += 1;
                if let Some(cfg) = &pld {
                    d = super::pld::draft(&ctx, cfg.nmax, cfg.nmin, kq);
                }
                // pad with real text: a context span at a step-dependent offset
                let n = ctx.len();
                let mut j = (vstep * 7919) % n.saturating_sub(kq).max(1);
                while d.len() < kq {
                    d.push(ctx[j % n]);
                    j += 1;
                }
            }
        }
        // DSpark P2 (TALUS_DS_DSPARK): when PLD has no draft, the drafter's gated draft through the same verify_dec
        let (mut from_dsp, mut nd) = (false, 0);
        if d.is_empty() && vdec && vks.is_empty() && room > 0 && eng.dspark_on() {
            let kv = (super::engine::verify_rows() - 1)
                .min(eng.max_ctx().saturating_sub(eng.hist().len() + 1));
            d = eng.dspark_propose(tok, room.min(kv))?;
            from_dsp = !d.is_empty();
            nd = d.len();
            if let Some(n) = super::pld::dspark_ext() {
                let full = super::dspark::DSP_BS;
                let x = super::pld::extend_full(&ctx, &mut d, full, n, room.min(kv));
                ext[0] += (x > 0) as u64;
                ext[1] += x as u64;
            }
        }
        if d.is_empty() {
            l = eng.decode(tok, true, None)?.unwrap();
            ps.plain += 1;
            ps.t[4] += ts.elapsed().as_secs_f64();
            if !vks.is_empty() {
                vplain.0 += 1;
                vplain.1 += ts.elapsed().as_secs_f64();
            }
            if let Some(ad) = adapt.as_mut() {
                ad.plain(ts.elapsed().as_secs_f64());
            }
        } else if vdec {
            let mut seq = vec![tok];
            seq.extend_from_slice(&d);
            let tq = Instant::now();
            let mut rows = eng.verify_dec(&seq)?;
            let verify_elapsed = tq.elapsed();
            ps.t[1] += verify_elapsed.as_secs_f64();
            let pred: Vec<u32> = rows.iter().map(|r| argmax(r) as u32).collect();
            let a = super::pld::accepted(&pred, &d);
            ps.verifies += 1;
            ps.drafted += d.len() as u64;
            ps.accepted += a as u64;
            let check = pld.as_ref().is_some_and(|c| c.check);
            if from_dsp {
                eng.dspark_note(a.min(nd));
                ext[2] += a.saturating_sub(nd) as u64;
            } else if let (Some(cfg), Some(ad), true) = (&pld, adapt.as_mut(), vks.is_empty()) {
                ad.update(cfg, a);
            }
            let tq = Instant::now();
            if check {
                // back to before the verify, then the verified positions through plain decode: bitwise vs the rows
                eng.verify_keep(0)?;
                for (j, &t) in seq[..=a].iter().enumerate() {
                    let ld = eng.decode(t, true, None)?.unwrap();
                    let k = super::pld::kld(&ld, &rows[j]);
                    ps.kld_sum += k;
                    ps.kld_max = ps.kld_max.max(k);
                    ps.kld_n += 1;
                    ps.am_eq += (argmax(&ld) as u32 == pred[j]) as u64;
                    ps.bit_eq += ld
                        .iter()
                        .zip(&rows[j])
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                        as u64;
                }
            } else {
                eng.verify_keep(a + 1)?;
            }
            ps.t[2] += tq.elapsed().as_secs_f64();
            for j in 0..a {
                for x in &rows[j] {
                    hash = (hash ^ x.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
                }
                out.push(d[j]);
                ctx.push(d[j]);
                if topk > 0 {
                    tops.push(top_logprobs(&rows[j], topk));
                }
            }
            l = rows.swap_remove(a);
            if let (Some(cfg), Some(ad), false, true, false) =
                (&pld, adapt.as_mut(), check, vks.is_empty(), from_dsp)
            {
                ad.cost(cfg, ts.elapsed().as_secs_f64(), a + 1);
            }
            if trace_rounds {
                let origin = if !vks.is_empty() {
                    "forced"
                } else if from_dsp {
                    "dspark"
                } else {
                    "lookup"
                };
                round_trace.push((
                    origin,
                    seq.len(),
                    a,
                    nd,
                    verify_elapsed.as_micros(),
                    ts.elapsed().as_micros(),
                ));
            }
        } else {
            let cfg = pld.as_ref().unwrap();
            let mut seq = vec![tok];
            seq.extend_from_slice(&d);
            let tq = Instant::now();
            let snap = match (cfg.v, cfg.check) {
                // the check replays the accepted positions through decode: light regions cover a + 1 <= seq tokens
                (1.., _) => match eng.snap_light(seq.len())? {
                    Some(s) => PldSnap::Light(s),
                    None => PldSnap::Full(eng.snapshot()?),
                },
                _ => PldSnap::Full(eng.snapshot()?),
            };
            ps.t[0] += tq.elapsed().as_secs_f64();
            let tq = Instant::now();
            eng.set_pf_sparse(cfg.v >= 1);
            eng.set_pf_mmq(cfg.v >= 2);
            let mut rows: Vec<Vec<f32>> = Vec::with_capacity(seq.len());
            let r = eng.prefill(&seq, 0, &mut |_, lg| {
                rows.push(lg.to_vec());
                Ok(())
            });
            eng.set_pf_sparse(false);
            eng.set_pf_mmq(false);
            r?;
            ps.t[1] += tq.elapsed().as_secs_f64();
            let pred: Vec<u32> = rows.iter().map(|r| argmax(r) as u32).collect();
            let a = super::pld::accepted(&pred, &d);
            ps.verifies += 1;
            ps.drafted += d.len() as u64;
            ps.accepted += a as u64;
            adapt.as_mut().unwrap().update(cfg, a);
            if cfg.check {
                // the verified positions through plain decode from the same state: KLD / argmax vs the verify rows
                snap.restore(eng)?;
                for (j, &t) in seq[..=a].iter().enumerate() {
                    let ld = eng.decode(t, true, None)?.unwrap();
                    let k = super::pld::kld(&ld, &rows[j]);
                    ps.kld_sum += k;
                    ps.kld_max = ps.kld_max.max(k);
                    ps.kld_n += 1;
                    ps.am_eq += (argmax(&ld) as u32 == pred[j]) as u64;
                }
            } else if a < d.len() {
                let tq = Instant::now();
                snap.restore(eng)?;
                ps.t[2] += tq.elapsed().as_secs_f64();
                let tq = Instant::now();
                eng.set_pf_sparse(cfg.v >= 1);
                eng.set_pf_mmq(cfg.v >= 2);
                let r = eng.prefill(&seq[..=a], usize::MAX, &mut |_, _| Ok(()));
                eng.set_pf_sparse(false);
                eng.set_pf_mmq(false);
                r?;
                ps.t[3] += tq.elapsed().as_secs_f64();
                ps.replays += 1;
            }
            for j in 0..a {
                for x in &rows[j] {
                    hash = (hash ^ x.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
                }
                out.push(d[j]);
                ctx.push(d[j]);
                if topk > 0 {
                    tops.push(top_logprobs(&rows[j], topk));
                }
            }
            l = rows.swap_remove(a);
            if !cfg.check {
                adapt
                    .as_mut()
                    .unwrap()
                    .cost(cfg, ts.elapsed().as_secs_f64(), a + 1);
            }
        }
        tms.push(ts.elapsed().as_secs_f64() * 1e3);
    }
    let tg = t1.elapsed().as_secs_f64();
    let list: Vec<String> = out.iter().map(|t| t.to_string()).collect();
    let mut top = if topk > 0 {
        format!(", \"top\": [{}]", tops.join(", "))
    } else {
        String::new()
    };
    if tok_ms {
        let f = |v: &mut dyn Iterator<Item = f64>| {
            v.map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(", ")
        };
        top += &format!(", \"tok_ms\": [{}]", f(&mut tms.iter().copied()));
        if let Some(w) = eng.cluster_step_us() {
            top += &format!(
                ", \"worker_ms\": [{}]",
                f(&mut w[w0..].iter().map(|&u| u as f64 * 1e-3))
            );
        }
    }
    let js = format!(
        "{{\"prompt_len\": {}, \"logits_fnv\": \"{hash:016x}\", \"tokens\": [{}]{top}}}",
        prompt.len(),
        list.join(", ")
    );
    println!("{js}");
    eprintln!(
        "ds41 gen: prompt {} tok in {tp:.1} s ({:.2} tok/s), {} tok in {tg:.1} s ({:.2} tok/s)",
        prompt.len(),
        prompt.len() as f64 / tp,
        c.gen,
        c.gen as f64 / tg
    );
    eprintln!(
        "ds41 gen io: staged {:.1} MiB/tok ({:.2} GB in {:.1} s stage wait)",
        (eng.staged_bytes - st0) as f64 / c.gen.max(1) as f64 / (1u64 << 20) as f64,
        (eng.staged_bytes - st0) as f64 / 1e9,
        eng.t_stage - ss0
    );
    if vdec {
        let st: Vec<String> = eng
            .verify_dec_stats()
            .iter()
            .map(|&(r, n, ms)| format!("R{r} {n} x {ms:.2} ms"))
            .collect();
        if vplain.0 == 0 {
            vplain = (ps.plain, ps.t[4]);
        }
        let pm = vplain.1 * 1e3 / vplain.0.max(1) as f64;
        let mult: Vec<String> = eng
            .verify_dec_stats()
            .iter()
            .map(|&(r, _, ms)| format!("K{} {:.2}x", r - 1, ms / pm))
            .collect();
        eprintln!(
            "ds41 gen verify_dec: {}; plain steps {} x {pm:.2} ms; verify / plain: {}; keep/check wall {:.2} s{}",
            st.join(", "),
            vplain.0,
            mult.join(", "),
            ps.t[2],
            if ps.kld_n > 0 {
                format!("; check: {} of {} rows bitwise", ps.bit_eq, ps.kld_n)
            } else {
                String::new()
            }
        );
    }
    if let Some(line) = eng.dspark_line() {
        eprintln!("{line}");
    }
    for (origin, rows, accepted, dspark_drafts, verify_us, step_us) in round_trace {
        eprintln!(
            "ds41 verify round: {origin} rows={rows} accepted={accepted} dspark_drafts={dspark_drafts} verify_us={verify_us} step_us={step_us}"
        );
    }
    if super::pld::dspark_ext().is_some() {
        eprintln!(
            "ds41 dspark ext: {} blocks extended, {} drafted, {} accepted",
            ext[0], ext[1], ext[2]
        );
    }
    if pld.is_some() {
        eprintln!(
            "ds41 gen pld: {} verifies, {} drafted, {} accepted ({:.2} / verify), {} plain steps, {} replays; wall s \
             snapshot {:.2} verify {:.2} restore {:.2} replay {:.2} plain {:.2}; expert streaming {:.2} s, {:.2} GB{}",
            ps.verifies,
            ps.drafted,
            ps.accepted,
            ps.accepted as f64 / ps.verifies.max(1) as f64,
            ps.plain,
            ps.replays,
            ps.t[0],
            ps.t[1],
            ps.t[2],
            ps.t[3],
            ps.t[4],
            eng.prefill_stream_stats().0 - pst0.0,
            (eng.prefill_stream_stats().1 - pst0.1) as f64 / 1e9,
            if ps.kld_n > 0 {
                format!(
                    "; check vs decode: {} positions, KLD mean {:.6} max {:.6}, argmax equal {:.4}",
                    ps.kld_n,
                    ps.kld_sum / ps.kld_n as f64,
                    ps.kld_max,
                    ps.am_eq as f64 / ps.kld_n as f64
                )
            } else {
                String::new()
            }
        );
    }
    if let (true, Some(p0), Some((pa, _))) = (pld.is_some(), &pprof0, eng.prefill_prof()) {
        let n = ps.verifies + ps.replays;
        let secs: Vec<String> = super::engine::PF_PROF_NAMES
            .iter()
            .zip(pa.iter().zip(p0))
            .map(|(k, (a, b))| {
                format!(
                    "{k} {:.2} s ({:.1} ms/call)",
                    a - b,
                    (a - b) * 1e3 / n.max(1) as f64
                )
            })
            .collect();
        eprintln!(
            "ds41 gen pld pf prof: {n} prefill calls; {}",
            secs.join(", ")
        );
    }
    let rc: Vec<u64> = eng.res_cnt.iter().zip(&rc0).map(|(a, b)| a - b).collect();
    if rc[0] > 0 {
        let g = c.gen.max(1) as f64;
        eprintln!(
            "ds41 gen res: {:.1} misses/tok, kept {:.1}, prefetched used {:.1} of {:.1} issued ({:.0} % of misses served without a read)",
            rc[0] as f64 / g,
            rc[1] as f64 / g,
            rc[2] as f64 / g,
            rc[3] as f64 / g,
            100.0 * (rc[1] + rc[2]) as f64 / rc[0] as f64
        );
    }
    let rn = [eng.res_calls[0] - rn0[0], eng.res_calls[1] - rn0[1]];
    if let Some(v) = eng.vsplit {
        eprintln!(
            "ds41 gen vsplit: {} split groups, {} all-miss fallbacks, {} miss positions recomputed (one launch per position), {} of them sharing their expert with another miss position; sentinel checks {} ok / {} failed",
            v[0], v[1], v[2], v[3], v[4], v[5]
        );
    }
    if let Some(l) = super::engine::vidx_line() {
        eprintln!("{l}");
    }
    if let Some(l) = super::engine::vrow_line() {
        eprintln!("{l}");
    }
    if let Some(v) = eng.vstage {
        let n = v[0].max(1.0);
        eprintln!(
            "ds41 gen vstage: {:.0} verify hybrid-layer calls, {:.2} groups / call, {:.2} experts loaded / call; ms total: drain {:.1}, ids d2h+group {:.1}, inter-group sync {:.1}, pread {:.1}, h2d/repack {:.1} | ms / call: pread {:.3}, h2d {:.3}, syncs {:.3}",
            v[0],
            v[1] / n,
            v[2] / n,
            v[3] * 1e3,
            v[4] * 1e3,
            v[5] * 1e3,
            v[6] * 1e3,
            v[7] * 1e3,
            v[6] * 1e3 / n,
            v[7] * 1e3 / n,
            v[5] * 1e3 / n
        );
    }
    if let Some(g) = eng.tokgap {
        // whole run incl. prompt-tail calls; plain decode only (verify steps don't go through decode())
        let n = g[5].max(1.0);
        let ms = |i: usize| g[i] * 1e3 / n;
        eprintln!(
            "ds41 gen tokgap: {:.0} plain calls; ms/call: caller {:.3} (argmax, hash, PLD) + embd row {:.3} + step setup/h2d {:.3} = host {:.3} | GPU drain wait {:.3}, logits d2h {:.3}",
            g[5],
            ms(0),
            ms(1),
            ms(2),
            ms(0) + ms(1) + ms(2),
            ms(3),
            ms(4)
        );
    }
    if rn[0] > 0 {
        let g = c.gen.max(1) as f64;
        let ms = |i: usize| (eng.res_t[i] - rt0[i]) * 1e3 / g;
        eprintln!(
            "ds41 gen res idle: {:.1} hybrid layers/tok ({:.1} with reads); host after sync {:.2} ms/tok = pread {:.2} + h2d/repack {:.2} + other {:.2}",
            rn[0] as f64 / g,
            rn[1] as f64 / g,
            ms(0),
            ms(1),
            ms(2),
            ms(0) - ms(1) - ms(2)
        );
    }
    if let Some((ms, n)) = eng.prof_take() {
        let parts: Vec<String> = super::engine::PROF_NAMES
            .iter()
            .zip(&ms)
            .map(|(k, v)| format!("{k} {v:.2}"))
            .collect();
        eprintln!(
            "ds41 prof: {n} decode steps, ms/token: {} | sum {:.2}",
            parts.join(", "),
            ms.iter().sum::<f64>()
        );
    }
    if let Some(o) = &c.out {
        std::fs::write(o, &js).map_err(io(o))?;
    }
    if let Some(l) = super::engine::vpin_fail_line() {
        // VPIN_CHECK / VPIN_SLOTCHECK found a difference: fail the run (after the json, for the harness)
        eprintln!("{l}");
        return Err(bad(l));
    }
    if let Some(l) = super::engine::vunion_fail_line() {
        // a VUNION shadow compare found a difference: fail the run (after the json, for the harness)
        eprintln!("{l}");
        return Err(bad(l));
    }
    Ok(())
}

fn run_dump(c: &Cli, eng: &mut Ds41Engine) -> Result<()> {
    let ids = read_ids(c.ids.as_ref().unwrap())?;
    let dir = c.dump.clone().unwrap();
    std::fs::create_dir_all(&dir).map_err(io(&dir))?;
    let d = Dump {
        dir,
        every: c.dump_every,
        logits_every: c.logits_every,
        only_ffn_layer: None,
    };
    eng.reset()?;
    let t0 = Instant::now();
    let n = c.n.min(ids.len());
    for &t in &ids[..n] {
        eng.decode(t, false, Some(&d))?;
    }
    eprintln!(
        "ds41 dump: {n} tokens in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run(argv: &[String]) -> i32 {
    let c = match parse(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let Some(model) = c.model.clone() else {
        eprintln!("deepseek41: --model required");
        return 2;
    };
    // Talus 2.0 profile (P*): sets the profile's TALUS_DS_* defaults (never over a variable already set) before the
    // engine loads or starts a thread
    match super::profile::select(c.profile.as_deref()) {
        Ok(p) => eprintln!("{}", super::profile::apply(p, &model).summary),
        Err(e) => {
            eprintln!("deepseek41: {e}");
            return 2;
        }
    }
    let r = (|| -> Result<()> {
        let tl = Instant::now();
        let mut eng = Ds41Engine::load(&model, c.opts.clone())?;
        let r = (|| -> Result<()> {
            if c.opts
                .cluster
                .as_ref()
                .is_some_and(|s| s.role == talus_cluster::Role::Worker)
            {
                return super::engine::serve_worker(&mut eng);
            }
            if c.serve {
                if let Some(top) = std::env::var_os("TALUS_DS_EXPERIMENT_SERVE_L38_TOP") {
                    if std::env::var("TALUS_DS_SERVE_PLD").as_deref() != Ok("0")
                        || eng.dspark_on()
                        || c.opts.cluster.is_some()
                    {
                        return Err(bad("experimental L38 serve gate requires single-host plain decode without drafting".into()));
                    }
                    let top = top
                        .to_str()
                        .and_then(|s| s.parse::<usize>().ok())
                        .ok_or_else(|| bad("invalid experimental L38 serve budget".into()))?;
                    if let Some(mask) = std::env::var_os("TALUS_DS_EXPERIMENT_SERVE_L38_MASK") {
                        eng.set_gate_recovery(Path::new(&mask), true, false, false)?;
                    }
                    eng.set_gate_on_demand(top)?;
                    eprintln!("ds41: experimental L38 serve gate, {top} stock slots");
                }
                return super::serve::serve_main(&mut eng, tl.elapsed().as_secs_f64());
            }
            if c.kld.is_some() {
                run_kld(&c, &mut eng)?;
            }
            if c.prompt.is_some() && c.pf_check {
                run_pf_check(&c, &mut eng)?;
            } else if c.prompt.is_some() {
                run_gen(&c, &mut eng)?;
            }
            if c.dump.is_some() {
                run_dump(&c, &mut eng)?;
            }
            if let Some(tr) = &c.dsp_replay {
                // DSpark P1a: drafter replay over recorded target hiddens (reads the target's LM head / embedding only)
                let (Some(sc), Some(ex), Some(out)) = (&c.dsp_sidecar, &c.dsp_experts, &c.out)
                else {
                    return Err(bad(
                        "--dspark-replay needs --dspark-sidecar, --dspark-experts and --out".into(),
                    ));
                };
                let traces: Vec<PathBuf> = tr
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect();
                eng.dspark_replay(sc, ex, &traces, out, c.dsp_max)?;
            }
            Ok(())
        })();
        if let Err(e) = r {
            // after a device fault, freeing the engine's buffers can spin forever: exit without Drop
            eprintln!("deepseek41: {e}");
            std::process::exit(1);
        }
        Ok(())
    })();
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("deepseek41: {e}");
            1
        }
    }
}
