//! TALUS_DS_PLD (default on with TALUS_DS_VERIFY_DEC, bitwise there; `=0` kill switch; `=1` with VERIFY_DEC=0 is the
//! older prefill-path verify, not bitwise): prompt-lookup drafting for `gen`. The last n tokens (n = NMAX down to NMIN)
//! are looked up earlier in the context; the tokens that followed are the draft. One batched forward (the prefill
//! path) of [last, draft..] verifies it: the longest prefix whose greedy argmax equals the draft is accepted, plus the
//! model's next token. v0 rollback: the sequence state is snapshotted before the verify and, when a draft token is
//! rejected, restored and the accepted tokens prefilled again (correct by construction, not yet fast). v1
//! (TALUS_DS_PLD_V=1, default under PLD): the same forwards fetch only the experts with rows, and the rollback saves /
//! restores only what a forward of k + 1 tokens can write (no reset); outputs equal v0's.
//! Adaptive: an EMA of accepted tokens per verify; below `min_ema` the next `cool` steps are plain decode.
//! TALUS_DS_PLD_COOL default 256 (was 32; faster chat on both test hosts,
//! edit and copy-heavy 8K/32K unchanged because the cool-off only fires after misses; TALUS_DS_PLD_COOL=32 restores it).
//! TALUS_DS_PLD_COST=1 (opt-in) adds a wall-time test: a drafting step whose seconds per emitted token exceed the
//! EMA of plain decode steps cools off too, with the cool-off doubling on each consecutive loss (up to 16 x `cool`).
//! The baseline is kept fresh: with no plain sample yet, or after `PLAIN_EVERY` drafting steps without one, the next
//! step is plain decode.
//! TALUS_DS_PLD_KADAPT (DEFAULT ON since Talus 2.0; `=0` = fixed TALUS_DS_PLD_K): the draft length follows acceptance, K = clamp(ceil(EMA) + 1, 3, TALUS_DS_PLD_K)
//! instead of always PLD_K. Code accepts ~3 tokens per verify and runs faster at than edit accepts
//! ~5.9 and wants K 5-8 is slower there); with all drafts accepted K grows by one per verify, so edit still reaches the max.
//! Output is the greedy-verified sequence at any K: bitwise.

pub struct PldCfg {
    pub kmax: usize,
    pub nmax: usize,
    pub nmin: usize,
    pub min_ema: f64,
    pub cool: usize,
    /// TALUS_DS_PLD_CHECK=1: also run the verified positions through plain decode (KLD / argmax match vs decode)
    pub check: bool,
    /// TALUS_DS_PLD_V (default 1): 1 = verify / replay forwards fetch only the routed experts that have rows (hybrid and
    /// streamed layers; resident ones in place) and roll back by the regions a forward writes (`snap_light`);
    /// 0 = v0 (whole-run expert reads, full snapshot / reset + restore). Same numerics. 2 = v1 + the verify / replay
    /// dense products on the int8 MMQ instead of TALUS_DS_PF_F16 (different numerics; no per-call FP16 weight dequant).
    pub v: u8,
    /// TALUS_DS_PLD_COST=1: cost-based cool-off (drafting slower per token than plain decode)
    pub cost: bool,
    /// TALUS_DS_PLD=1 set explicitly (else the default: only with verify_dec on a supporting engine)
    pub asked: bool,
    /// TALUS_DS_PLD_KADAPT (default on, `=0` off): draft length from the acceptance EMA (`Adapt::k`)
    pub kadapt: bool,
}

impl PldCfg {
    /// None with TALUS_DS_PLD=0, or unset with TALUS_DS_VERIFY_DEC=0.
    pub fn from_env() -> Option<PldCfg> {
        let v = |k: &str| std::env::var(k).ok().map(|s| s.trim().to_string());
        let asked = match v("TALUS_DS_PLD").as_deref() {
            Some("1") => true,
            None if super::engine::verify_dec_on() => false,
            _ => return None,
        };
        let num = |k: &str, d: f64| v(k).and_then(|s| s.parse::<f64>().ok()).unwrap_or(d);
        Some(PldCfg {
            // K = 7 drafts is the shipped cap (8 rows clamp the default 8 to 7). With the opt-in TALUS_DS_VERIFY_ROWS
            // > 8 the default stays 7: wider drafts need an explicit TALUS_DS_PLD_K.
            kmax: num(
                "TALUS_DS_PLD_K",
                if super::engine::verify_rows() > 8 {
                    7.0
                } else {
                    8.0
                },
            )
            .clamp(1.0, 64.0) as usize,
            nmax: nmax_of(v("TALUS_DS_PLD_NMAX").as_deref()),
            nmin: num("TALUS_DS_PLD_NMIN", 2.0).clamp(1.0, 4.0) as usize,
            min_ema: num("TALUS_DS_PLD_MIN", 1.0),
            cool: num("TALUS_DS_PLD_COOL", 256.0) as usize,
            check: v("TALUS_DS_PLD_CHECK").as_deref() == Some("1"),
            v: match v("TALUS_DS_PLD_V").as_deref() {
                Some("0") => 0,
                Some("2") => 2,
                _ => 1,
            },
            cost: v("TALUS_DS_PLD_COST").as_deref() == Some("1"),
            asked,
            kadapt: super::engine::env_default_on(v("TALUS_DS_PLD_KADAPT").as_deref()),
        })
    }
}

/// TALUS_DS_PLD_NMAX=<n> (4..=56, opt-in, default 4): the longest suffix length the lookup tries first. A longer match picks a
/// more specific earlier occurrence where a 4-token suffix repeats (edits); the verify decides every token as before.
fn nmax_of(v: Option<&str>) -> usize {
    v.and_then(|x| x.trim().parse::<usize>().ok())
        .map_or(4, |n| n.clamp(4, 56))
}

/// `draft` for nmax > 4 in one backward pass: the same occurrence (longest match up to `nmax`, the most recent of equal length).
fn draft_long(ctx: &[u32], nmax: usize, nmin: usize, k: usize) -> Vec<u32> {
    draft_long_capped(ctx, nmax, nmin, k, false)
}

/// The causal R24 experiment uses the same occurrence but caps weak matches.
fn draft_long_capped(
    ctx: &[u32],
    nmax: usize,
    nmin: usize,
    k: usize,
    limit_short_match: bool,
) -> Vec<u32> {
    let len = ctx.len();
    let (mut best, mut at) = (0, 0);
    // e = exclusive end of an earlier occurrence (a continuation ctx[e] exists)
    for e in (1..len).rev() {
        let m = ctx[..e]
            .iter()
            .rev()
            .zip(ctx.iter().rev())
            .take(nmax)
            .take_while(|(a, b)| a == b)
            .count();
        if m > best {
            (best, at) = (m, e);
            if best == nmax {
                break;
            }
        }
    }
    if best < nmin.max(1) {
        return Vec::new();
    }
    let k = if limit_short_match && best < 8 {
        k.min(15)
    } else {
        k
    };
    ctx[at..(at + k).min(len)].to_vec()
}

pub(super) fn draft_causal_wide(
    ctx: &[u32],
    nmin: usize,
    k: usize,
    last_accepted: usize,
) -> Vec<u32> {
    let k = if last_accepted >= 15 { k } else { k.min(15) };
    draft_long_capped(ctx, 56, nmin, k, true)
}

/// Draft up to `k` tokens: the continuation of the most recent earlier occurrence of the longest suffix of `ctx`
/// (length nmax down to nmin). Empty when nothing matches.
pub fn draft(ctx: &[u32], nmax: usize, nmin: usize, k: usize) -> Vec<u32> {
    if nmax > 4 {
        return draft_long(ctx, nmax, nmin, k);
    }
    draft_scan(ctx, nmax, nmin, k)
}

fn draft_scan(ctx: &[u32], nmax: usize, nmin: usize, k: usize) -> Vec<u32> {
    let len = ctx.len();
    for n in (nmin.max(1)..=nmax).rev() {
        if len <= n {
            continue;
        }
        let suf = &ctx[len - n..];
        // occurrences starting at s with s + n < len (a continuation exists), most recent first
        for s in (0..len - n).rev() {
            if &ctx[s..s + n] == suf {
                let a = s + n;
                let b = (a + k).min(len);
                return ctx[a..b].to_vec();
            }
        }
    }
    Vec::new()
}

/// TALUS_DS_DSPARK_EXT=<n> (2..=4, opt-in, default off): a full DSpark block (every draft position passed the gate) is
/// extended by prompt lookup with a suffix match of at least `n` tokens (longest first, up to 4), up to the verify row limit.
/// The verify decides every token as before.
pub fn dspark_ext() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TALUS_DS_DSPARK_EXT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| (2..=4).contains(n))
    })
}

/// Extend the DSpark draft `d` (of `full` positions when complete) after `ctx` to at most `kmax` tokens; returns the number added.
pub fn extend_full(ctx: &[u32], d: &mut Vec<u32>, full: usize, nmin: usize, kmax: usize) -> usize {
    if d.len() < full || d.len() >= kmax {
        return 0;
    }
    let mut c = ctx.to_vec();
    c.extend_from_slice(d);
    let e = draft(&c, 4, nmin, kmax - d.len());
    d.extend_from_slice(&e);
    e.len()
}

/// Accepted draft tokens: the longest prefix with `pred[j] == draft[j]` (pred[j] = greedy token after position j).
pub fn accepted(pred: &[u32], draft: &[u32]) -> usize {
    pred.iter().zip(draft).take_while(|(a, b)| a == b).count()
}

/// KL(softmax(p) || softmax(q)) in nats.
pub fn kld(p: &[f32], q: &[f32]) -> f64 {
    let lse = |x: &[f32]| {
        let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter()
        .zip(q)
        .map(|(&a, &b)| {
            let la = a as f64 - lp;
            la.exp() * (la - (b as f64 - lq))
        })
        .sum::<f64>()
        .max(0.0)
}

/// Adaptive on/off: drafting while the EMA of accepted tokens per verify stays >= min_ema; else `cool` plain steps,
/// then probe again from min_ema.
pub struct Adapt {
    pub ema: f64,
    cool_left: usize,
    /// EMA of plain decode step seconds (cost mode)
    plain_s: Option<f64>,
    /// consecutive cost losses (cost mode back-off)
    losses: u32,
    /// cost mode on; drafting steps since the last plain sample
    cost: bool,
    since_plain: usize,
}

/// Cost mode: drafting steps after which one plain step refreshes the baseline.
const PLAIN_EVERY: usize = 16;

impl Adapt {
    pub fn new(cfg: &PldCfg) -> Adapt {
        Adapt {
            ema: cfg.min_ema.max(0.0) + 1.0,
            cool_left: 0,
            plain_s: None,
            losses: 0,
            cost: cfg.cost,
            since_plain: 0,
        }
    }

    /// Whether this step may draft (counts down a cool-off).
    pub fn may_draft(&mut self) -> bool {
        if self.cool_left > 0 {
            self.cool_left -= 1;
            return false;
        }
        // cost mode needs a plain baseline: take one first, then refresh it every PLAIN_EVERY drafting steps
        !(self.cost && (self.plain_s.is_none() || self.since_plain >= PLAIN_EVERY))
    }

    /// A plain decode step took `secs`.
    pub fn plain(&mut self, secs: f64) {
        self.plain_s = Some(self.plain_s.map_or(secs, |p| 0.8 * p + 0.2 * secs));
        self.since_plain = 0;
    }

    /// Cost mode: a drafting step took `secs` for `emitted` tokens; slower per token than plain decode -> cool off.
    pub fn cost(&mut self, cfg: &PldCfg, secs: f64, emitted: usize) {
        let Some(p) = self.plain_s.filter(|_| cfg.cost) else {
            return;
        };
        self.since_plain += 1;
        if secs / emitted.max(1) as f64 > p {
            self.cool_left = self.cool_left.max(cfg.cool << self.losses.min(4));
            self.losses += 1;
        } else {
            self.losses = 0;
        }
    }

    /// start the configured cool-off now (hybrid cost switch).
    pub fn force_cool(&mut self, cfg: &PldCfg) {
        self.cool_left = cfg.cool;
    }

    /// Draft length for the next verify: `cfg.kmax`, or with KADAPT clamp(ceil(ema) + 1, 3, kmax).
    pub fn k(&self, cfg: &PldCfg) -> usize {
        if !cfg.kadapt {
            return cfg.kmax;
        }
        ((self.ema.ceil() as usize) + 1).clamp(3.min(cfg.kmax), cfg.kmax)
    }

    pub fn update(&mut self, cfg: &PldCfg, acc: usize) {
        self.ema = 0.7 * self.ema + 0.3 * acc as f64;
        if self.ema < cfg.min_ema {
            self.cool_left = cfg.cool;
            self.ema = cfg.min_ema;
        }
    }
}

/// set by the serve loop (hybrid lazy ring) while lookup drafts; the drafter skips decode / verify ring pushes.
pub static DSP_PAUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// modeled verify ms for `rows` verified rows (from a warm trace, linear between measured points).
pub fn hybrid_verify_ms(rows: usize) -> f64 {
    const P: [(f64, f64); 8] = [
        (1.0, 62.0),
        (3.0, 88.0),
        (5.0, 111.0),
        (9.0, 185.0),
        (11.0, 190.0),
        (14.0, 223.0),
        (16.0, 250.0),
        (24.0, 350.0),
    ];
    let r = (rows as f64).clamp(1.0, 24.0);
    for w in P.windows(2) {
        let ((r0, c0), (r1, c1)) = (w[0], w[1]);
        if r <= r1 {
            return c0 + (c1 - c0) * (r - r0) / (r1 - r0);
        }
    }
    350.0
}

/// set by the serve loop around a greedy-plain verify when the device argmax is loaded.
pub static GREEDY_IDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `talus_ds_argmax_rows(x, r, nv, host_out[2r], stream)` from libtalus_kernels.so (Talus 2.0 fold), or the
/// legacy sidecar's `p6231_argmax_rows` at TALUS_DS_EXPERIMENT_ARGMAX_LIB. Resolved once, after the engine loaded the
/// kernels library.
pub type ArgmaxRows =
    unsafe extern "C" fn(*const f32, i32, i32, *mut i32, *mut std::ffi::c_void) -> i32;

pub fn argmax_rows() -> Option<ArgmaxRows> {
    extern "C" {
        fn dlopen(file: *const std::ffi::c_char, flags: std::ffi::c_int) -> *mut std::ffi::c_void;
        fn dlsym(
            handle: *mut std::ffi::c_void,
            name: *const std::ffi::c_char,
        ) -> *mut std::ffi::c_void;
    }
    static F: std::sync::OnceLock<Option<ArgmaxRows>> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        // SAFETY: dlopen / dlsym with valid C strings; both symbols have the ArgmaxRows ABI.
        let s = match std::env::var("TALUS_DS_EXPERIMENT_ARGMAX_LIB") {
            Ok(path) => unsafe {
                let c = std::ffi::CString::new(path).ok()?;
                let h = dlopen(c.as_ptr(), 2);
                if h.is_null() {
                    return None;
                }
                dlsym(h, c"p6231_argmax_rows".as_ptr())
            },
            Err(_) => crate::ds41::ffi::kernels_sym(c"talus_ds_argmax_rows"),
        };
        (!s.is_null())
            .then(|| unsafe { std::mem::transmute::<*mut std::ffi::c_void, ArgmaxRows>(s) })
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn kadapt_default_on() {
        // the parse goes through the same default-on switch as the xcache flags
        assert!(crate::ds41::engine::env_default_on(None));
        assert!(!crate::ds41::engine::env_default_on(Some("0")));
    }

    #[test]
    fn kadapt_follows_acceptance() {
        let mut cfg = super::PldCfg {
            kmax: 8,
            nmax: 4,
            nmin: 2,
            min_ema: 1.0,
            cool: 256,
            check: false,
            v: 1,
            cost: false,
            asked: false,
            kadapt: false,
        };
        let mut a = super::Adapt::new(&cfg);
        assert_eq!(a.k(&cfg), 8, "off: always kmax");
        cfg.kadapt = true;
        assert_eq!(a.k(&cfg), 3, "starts low (ema = min_ema + 1)");
        // full acceptance grows K by about one per verify up to kmax
        for _ in 0..12 {
            let k = a.k(&cfg);
            a.update(&cfg, k);
        }
        assert_eq!(a.k(&cfg), 8);
        // ~2-3 accepted per verify settles at K 3-4
        for _ in 0..20 {
            a.update(&cfg, 2);
        }
        assert!((3..=4).contains(&a.k(&cfg)), "{}", a.k(&cfg));
        cfg.kmax = 2;
        assert_eq!(a.k(&cfg), 2, "never above kmax");
    }

    use super::*;

    #[test]
    fn draft_longest_most_recent() {
        // suffix [1,2,3] last seen at 4..7 -> continuation 9, 1, 2 (k 3)
        let c = [1, 2, 3, 7, 1, 2, 3, 9, 1, 2, 3];
        assert_eq!(draft(&c, 4, 2, 3), vec![9, 1, 2]);
        // capped by the end of the context
        assert_eq!(draft(&c, 4, 2, 8), vec![9, 1, 2, 3]);
        // no repeat of any 2-gram -> empty
        assert!(draft(&[1, 2, 3, 4], 4, 2, 4).is_empty());
        // longer n preferred over a more recent shorter match
        let c = [5, 6, 7, 8, 0, 6, 7, 1, 5, 6, 7];
        assert_eq!(draft(&c, 4, 2, 2), vec![8, 0]);
    }

    #[test]
    fn nmax_is_opt_in_and_bounded() {
        for (v, want) in [
            (None, 4),
            (Some(""), 4),
            (Some("x"), 4),
            (Some("2"), 4),
            (Some("4"), 4),
            (Some("8"), 8),
            (Some(" 12 "), 12),
            (Some("24"), 24),
            (Some("32"), 32),
            (Some("40"), 40),
            (Some("56"), 56),
            (Some("99"), 56),
        ] {
            assert_eq!(nmax_of(v), want, "{v:?}");
        }
    }

    /// The one-pass search equals the length-by-length scan for every bound, small alphabets (many repeats) included.
    #[test]
    fn draft_long_equals_scan() {
        let mut x = 88172645463325252u64;
        let mut r = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut hits = 0;
        for i in 0..4000usize {
            let a = [2, 3, 5, 20][i % 4] as u64;
            let len = (r() % 90) as usize;
            let mut c: Vec<u32> = (0..len).map(|_| (r() % a) as u32).collect();
            // copy a span so long matches exist
            if len > 30 {
                let (s, n) = ((r() % 10) as usize, 10 + (r() % 12) as usize);
                let t = c[s..s + n].to_vec();
                c.extend(t);
            }
            for nmax in [5, 8, 12, 16, 24, 32, 40, 56] {
                for nmin in [1, 2, 4] {
                    let k = 1 + (r() % 8) as usize;
                    let want = draft_scan(&c, nmax, nmin, k);
                    assert_eq!(
                        draft_long(&c, nmax, nmin, k),
                        want,
                        "{c:?} {nmax} {nmin} {k}"
                    );
                    hits += usize::from(!want.is_empty());
                }
            }
            // default bound goes through the unchanged scan
            assert_eq!(draft(&c, 4, 2, 7), draft_scan(&c, 4, 2, 7));
        }
        assert!(hits > 10_000, "{hits}");
        // a longer match beats a more recent shorter one: the 5-token suffix (2 1 5 6 7) points at 9, the 4-token one at 8
        let c = [2, 1, 5, 6, 7, 9, 3, 1, 5, 6, 7, 8, 2, 1, 5, 6, 7];
        assert_eq!(draft(&c, 4, 2, 2), vec![8, 2]);
        assert_eq!(draft(&c, 8, 2, 2), vec![9, 3]);
        assert!(draft(&[], 12, 2, 4).is_empty() && draft(&[1], 12, 2, 4).is_empty());
    }

    #[test]
    fn extend_full_rules() {
        let ctx = [1, 2, 3, 4, 9, 8, 7, 5];
        // the block ends in 1 2 3 4, seen at the start: continue with 9 8 (kmax 7)
        let mut d = vec![6, 1, 2, 3, 4];
        assert_eq!(extend_full(&ctx, &mut d, 5, 4, 7), 2);
        assert_eq!(d, vec![6, 1, 2, 3, 4, 9, 8]);
        // a partial block, a full verify, or a match shorter than nmin: unchanged
        let mut d = vec![1, 2, 3, 4];
        assert_eq!(extend_full(&ctx, &mut d, 5, 4, 7), 0);
        let mut d = vec![6, 1, 2, 3, 4];
        assert_eq!(extend_full(&ctx, &mut d, 5, 4, 5), 0);
        let mut d = vec![6, 6, 6, 3, 4];
        assert_eq!(extend_full(&ctx, &mut d, 5, 3, 7), 0);
        assert_eq!(extend_full(&ctx, &mut d, 5, 2, 7), 2);
    }

    #[test]
    fn accept_prefix() {
        assert_eq!(accepted(&[4, 5, 6], &[4, 5, 7]), 2);
        assert_eq!(accepted(&[1, 5], &[4, 5]), 0);
        assert_eq!(accepted(&[4, 5, 6, 9], &[4, 5, 6]), 3);
    }

    #[test]
    fn kld_basic() {
        let p = [1.0f32, 2.0, 3.0];
        assert!(kld(&p, &p).abs() < 1e-12);
        assert!(kld(&p, &[3.0, 2.0, 1.0]) > 0.1);
        // shift-invariant
        assert!(kld(&p, &[11.0, 12.0, 13.0]).abs() < 1e-12);
    }

    #[test]
    fn adapt_cools_off() {
        let cfg = PldCfg {
            kmax: 8,
            nmax: 4,
            nmin: 2,
            min_ema: 1.0,
            cool: 3,
            check: false,
            v: 1,
            cost: false,
            asked: true,
            kadapt: false,
        };
        let mut a = Adapt::new(&cfg);
        assert!(a.may_draft());
        for _ in 0..4 {
            a.update(&cfg, 0);
        }
        assert!((0..3).all(|_| !a.may_draft()));
        assert!(a.may_draft());
        a.update(&cfg, 5);
        assert!(a.ema > 1.0 && a.may_draft());
    }

    #[test]
    fn adapt_cost_backs_off() {
        let cfg = PldCfg {
            kmax: 8,
            nmax: 4,
            nmin: 2,
            min_ema: 1.0,
            cool: 2,
            check: false,
            v: 2,
            cost: true,
            asked: true,
            kadapt: false,
        };
        let mut a = Adapt::new(&cfg);
        // no plain sample yet: no judgement, and the next step is plain
        a.cost(&cfg, 10.0, 1);
        assert!(!a.may_draft());
        a.plain(0.1);
        // 0.7 s for 8 tokens = 0.0875 s/token < 0.1: keeps drafting
        a.cost(&cfg, 0.7, 8);
        assert!(a.may_draft());
        // 0.7 s for 5 tokens: loses -> cool 2, then 4
        a.cost(&cfg, 0.7, 5);
        assert!((0..2).all(|_| !a.may_draft()));
        assert!(a.may_draft());
        a.cost(&cfg, 0.7, 5);
        assert!((0..4).all(|_| !a.may_draft()));
        assert!(a.may_draft());
        // a win resets the back-off; PLAIN_EVERY drafting steps force one plain refresh
        a.cost(&cfg, 0.4, 8);
        for _ in 0..PLAIN_EVERY - 4 {
            assert!(a.may_draft());
            a.cost(&cfg, 0.4, 8);
        }
        assert!(!a.may_draft());
        a.plain(0.1);
        assert!(a.may_draft());
        // off without the flag
        let off = PldCfg { cost: false, ..cfg };
        let mut b = Adapt::new(&off);
        b.plain(0.1);
        b.cost(&off, 9.0, 1);
        assert!(b.may_draft());
    }
}
