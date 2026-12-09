//! Prompt cut & message checkpoint boundary planning for Flash-Next (`qwen4exp`),
//! ported 1:1 from:
//! - `include/strata/program/message_boundary.hpp`
//! - `src/program/generate.cpp` (`turn_at`, `root_at`, `message_at`, `cuts` computation).

/// 1:1 port of `strata::program::message_checkpoint_boundary`
/// (`include/strata/program/message_boundary.hpp`).
pub fn message_checkpoint_boundary(
    ids: &[i64],
    resume: i64,
    turn_at: i64,
    turn_token: i64,
    min_prefix: i64,
    max_tail: i64,
) -> i64 {
    let n = ids.len() as i64;
    if resume < 0
        || turn_token < 0
        || turn_at <= resume
        || turn_at >= n
        || ids[turn_at as usize] != turn_token
        || min_prefix < 0
        || max_tail <= 0
    {
        return -1;
    }
    for i in ((resume + 1)..turn_at).rev() {
        if turn_at - i > max_tail {
            return -1;
        }
        if ids[i as usize] == turn_token {
            return if i >= min_prefix { i } else { -1 };
        }
    }
    -1
}

/// talus#60: a checkpoint at the prompt's end (`n - 1`, the state the reply starts from) for a request whose cuts
/// leave none near it (1:1 with `strata::program::prompt_end_checkpoint`, `message_boundary.hpp`).
///
/// Flash-Next is hybrid-recurrent (GDN layers): a request resumes only from the live state when it is a strict prefix
/// of the new prompt, or from a checkpoint. Checkpoints were taken only at turn tokens (and every
/// `--prompt-cache-every` tokens), so a raw `/completion` prompt without a turn token kept none: the same prompt again,
/// a longer one, or a `/slots` restore of it reused 0 tokens. Returns `n - 1`, or -1 when one of this request's
/// checkpoints is within `short_read` tokens of the end already (a chat prompt: its turn checkpoint) or there is no
/// conversation cache.
///
/// `resumed_checkpoint`: the checkpoint this request mounted (0 = none, or it resumed from the live state, which is not
/// kept): it counts as near too. A chat prompt sent again resumes at its turn checkpoint with no turn left to read, and
/// an extra checkpoint at `n - 1` would move where the next turn of that chat resumes, and so change that turn's output.
#[allow(clippy::too_many_arguments)]
pub fn prompt_end_checkpoint(
    n: i64,
    turn_at: i64,
    root_at: i64,
    message_at: i64,
    pin_at: i64,
    prompt_cache: i32,
    req_ckpt: bool,
    short_read: i64,
    resumed_checkpoint: i64,
) -> i64 {
    let end = n - 1;
    if prompt_cache <= 0 || !req_ckpt || end < 1 {
        return -1;
    }
    let nearest = [turn_at, root_at, message_at, pin_at, resumed_checkpoint]
        .into_iter()
        .filter(|&c| c <= end)
        .fold(0, i64::max);
    if end - nearest > short_read.max(0) {
        end
    } else {
        -1
    }
}

/// q4-prefill A': the Qwen4 prompt cut grid (generate.cpp `kQwen4CutGrain`: the C3 prompt attention's 4-query tile and the
/// indexer's 4-cell block) and the shortest part a cut may leave (`kQwen4MinPart`).
#[cfg(feature = "qwen4_35b")]
pub const Q4_CUT_GRAIN: i64 = 4;
#[cfg(feature = "qwen4_35b")]
pub const Q4_MIN_PART: i64 = 128;
#[cfg(all(feature = "qwen4_35b", test))]
thread_local! {
    /// tests: force the prompt path seen by `q4_reference_path` (None = the environment)
    static Q4_REF_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
#[cfg(feature = "qwen4_35b")]
fn q4_reference_path() -> bool {
    #[cfg(test)]
    if let Some(v) = Q4_REF_TEST.with(|c| c.get()) {
        return v;
    }
    static REF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REF.get_or_init(|| std::env::var("STRATA_Q4_PREFILL_REFERENCE").is_ok_and(|v| v.starts_with('1')))
}
#[cfg(feature = "qwen4_35b")]
fn q4_snap(c: i64) -> i64 {
    if c > 0 {
        c - c % Q4_CUT_GRAIN
    } else {
        c
    }
}

/// q4-prefill: the serve loop's prompt chunk (`--prefill`, generate.cpp `o.prefill_chunk`), from its serve info
/// (engine.rs `cb_run_serve_loop`); 16384 (the Qwen4 `auto:16384` chunk) until set.
#[cfg(feature = "qwen4_35b")]
static Q4_PREFILL_CHUNK: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(16384);
#[cfg(feature = "qwen4_35b")]
pub fn q4_set_prefill_chunk(m: i64) {
    Q4_PREFILL_CHUNK.store(m, std::sync::atomic::Ordering::Relaxed);
}

/// message_boundary.hpp `qwen4_part_ok`: a part of `len` tokens read in chunks of at most `m` (m <= 0: one chunk), every
/// chunk `Q4_MIN_PART`+ tokens.
#[cfg(feature = "qwen4_35b")]
pub fn q4_part_ok(len: i64, m: i64) -> bool {
    if len < Q4_MIN_PART {
        return false;
    }
    if m <= 0 || len <= m {
        return true;
    }
    let r = len % m;
    r == 0 || r >= Q4_MIN_PART
}

/// message_boundary.hpp `qwen4_tail_ok`: the plan's last part `[c, end)` of a read from `from`.
#[cfg(feature = "qwen4_35b")]
pub fn q4_tail_ok(c: i64, from: i64, end: i64, m: i64) -> bool {
    let span = end - from;
    if m > 0 && span > m && span % m != 0 && span % m < Q4_MIN_PART {
        return (c - from) % m == 0;
    }
    q4_part_ok(end - c, m)
}

/// message_boundary.hpp `qwen4_finalize_cuts` (1:1; see the rule there): the served cut plan of a read `[from, n - 1)`.
/// Returns (cuts ascending ending in n - 1, root_at, turn_at, message_at), -1 = no such cut.
#[cfg(feature = "qwen4_35b")]
#[allow(clippy::too_many_arguments)]
pub fn q4_finalize_cuts(
    root_at: i64,
    turn_at: i64,
    message_at: i64,
    pin_at: i64,
    reread_to: i64,
    from: i64,
    n: i64,
    m: i64,
    reference: bool,
) -> (Vec<i64>, i64, i64, i64) {
    #[derive(Clone, Copy)]
    struct Cut {
        pos: i64,
        orig: i64,
        kinds: u32,
        fixed: bool,
    }
    let end = n - 1;
    let (root_at, turn_at, message_at) = if reference { (-1, -1, -1) } else { (root_at, turn_at, message_at) };
    let mut items: Vec<Cut> = Vec::with_capacity(5);
    for f in [pin_at, reread_to] {
        if f > from && f < end {
            items.push(Cut { pos: f, orig: f, kinds: 0, fixed: true });
        }
    }
    let mut at_end = 0u32; // a template position at n - 1 makes no part: it stays, with its kind
    for (k, c) in [root_at, turn_at, message_at].into_iter().enumerate() {
        if c > from && c < end {
            items.push(Cut { pos: c, orig: c, kinds: 1 << k, fixed: false });
        }
        if c == end && end > from {
            at_end |= 1 << k;
        }
    }
    // std::sort with the same strict order: by position, fixed first (equal keys are equal items, so stability is moot)
    items.sort_by(|a, b| a.orig.cmp(&b.orig).then(b.fixed.cmp(&a.fixed)));
    let ok = |a: i64, b: i64| if b == end { q4_tail_ok(a, from, end, m) } else { q4_part_ok(b - a, m) };
    let mut kept: Vec<Cut> = Vec::with_capacity(items.len());
    let mut prev = from;
    for it in items {
        if let Some(last) = kept.last_mut() {
            if last.orig == it.orig {
                last.kinds |= it.kinds;
                continue;
            }
        }
        if it.fixed {
            kept.push(it);
            prev = it.pos;
            continue;
        }
        let mut c = q4_snap(it.orig.min(end - Q4_MIN_PART));
        while c >= prev + Q4_MIN_PART {
            if q4_part_ok(c - prev, m) {
                kept.push(Cut { pos: c, ..it });
                prev = c;
                break;
            }
            c -= Q4_CUT_GRAIN;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        let mut b = Vec::with_capacity(kept.len() + 2);
        b.push(from);
        b.extend(kept.iter().map(|c| c.pos));
        b.push(end);
        let kn = kept.len();
        let mut j = kn + 1;
        while j > 0 && !changed {
            j -= 1;
            if ok(b[j], b[j + 1]) {
                continue;
            }
            for side in 0..2 {
                if changed || (if side == 0 { j == 0 } else { j >= kn }) {
                    continue;
                }
                let k = if side == 0 { j - 1 } else { j };
                if kept[k].fixed {
                    continue;
                }
                let (lo, hi) = (b[k], b[k + 2]);
                let mut placed = -1;
                let mut c = kept[k].pos - Q4_CUT_GRAIN;
                while c >= lo + Q4_MIN_PART {
                    if ok(lo, c) && ok(c, hi) {
                        placed = c;
                        break;
                    }
                    c -= Q4_CUT_GRAIN;
                }
                if placed >= 0 {
                    kept[k].pos = placed;
                } else {
                    kept.remove(k);
                }
                changed = true;
            }
        }
    }
    let (mut r, mut t, mut msg) = (-1, -1, -1);
    let mut cuts = Vec::with_capacity(kept.len() + 1);
    for c in &kept {
        cuts.push(c.pos);
        if c.kinds & 1 != 0 {
            r = c.pos;
        }
        if c.kinds & 2 != 0 {
            t = c.pos;
        }
        if c.kinds & 4 != 0 {
            msg = c.pos;
        }
    }
    if end > from {
        cuts.push(end); // nothing left to read: no part at all
    }
    if at_end & 1 != 0 {
        r = end;
    }
    if at_end & 2 != 0 {
        t = end;
    }
    if at_end & 4 != 0 {
        msg = end;
    }
    (cuts, r, t, msg)
}

/// Output of `compute_prompt_cuts` for a `--serve` `GEN` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCutPlan {
    pub turn_at: i64,
    pub root_at: i64,
    pub message_at: i64,
    pub cuts: Vec<i64>,
}

/// 1:1 port of `src/program/generate.cpp` lines 11928–11960:
/// computes `turn_at`, `root_at`, `message_at`, and the sorted deduplicated `cuts` vector.
pub fn compute_prompt_cuts(
    ids: &[i64],
    resume: i64,
    read_from: i64,
    resumed_from0: bool,
    reread_to: i64,
    prompt_cache: i32,
    turn_token: i64,
    tail_role_token: i64,
    prompt_cache_root: i64,
    req_ckpt: bool,
    multi_gpu: bool,
    message_checkpoint_env: bool,
    pin_at: i64,
) -> PromptCutPlan {
    let n = ids.len() as i64;

    // 1. turn_at
    let mut turn_at = -1i64;
    if prompt_cache > 0 && turn_token >= 0 {
        for i in ((resume + 1)..n).rev() {
            if ids[i as usize] == turn_token {
                turn_at = i;
                break;
            }
        }
    }
    // #458 (opt-in): a short turn of --tail-role-token's role right before the new assistant turn
    if turn_at > 0 && tail_role_token >= 0 {
        for i in ((resume + 1)..turn_at).rev() {
            if ids[i as usize] == turn_token {
                if (i + 1) < n && ids[(i + 1) as usize] == tail_role_token {
                    turn_at = i;
                }
                break;
            }
        }
    }
    let last_turn = turn_at;
    if !req_ckpt {
        turn_at = -1;
    }

    // 2. root_at
    let mut root_at = -1i64;
    if prompt_cache > 0
        && turn_token >= 0
        && prompt_cache_root > 0
        && (read_from == 0 || resumed_from0)
    {
        for i in 1..last_turn {
            if ids[i as usize] == turn_token {
                if i >= prompt_cache_root {
                    root_at = i;
                }
                break;
            }
        }
    }

    // 3. message_at
    let message_at = if message_checkpoint_env && !multi_gpu && prompt_cache > 0 {
        message_checkpoint_boundary(ids, resume, turn_at, turn_token, 8192, 1024)
    } else {
        -1
    };

    // 4. cuts: sorted deduplicated positions in (read_from, n - 1]
    let mut cuts = Vec::with_capacity(6);
    for c in [reread_to, pin_at, root_at, message_at, turn_at, n - 1] {
        if c > read_from && c < n {
            cuts.push(c);
        }
    }
    cuts.sort_unstable();
    cuts.dedup();

    // q4-prefill (message_boundary.hpp qwen4_finalize_cuts): the served plan's chunks are the cold read's, or 128+ pieces
    // of them on the 4-query grid; root / turn / message move down or go, a pin and a reread stay
    #[cfg(feature = "qwen4_35b")]
    let (cuts, root_at, turn_at, message_at) = {
        let _ = cuts;
        q4_finalize_cuts(
            root_at,
            turn_at,
            message_at,
            pin_at,
            reread_to,
            read_from,
            n,
            Q4_PREFILL_CHUNK.load(std::sync::atomic::Ordering::Relaxed),
            q4_reference_path(),
        )
    };

    PromptCutPlan {
        turn_at,
        root_at,
        message_at,
        cuts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "qwen4_35b")]
    #[test]
    fn q4_cuts_snap_to_the_grid_and_skip_short_parts() {
        let t = 248045i64;
        // ids-200 p100's shape: turn tokens at 3227 / 3234, 12000 tokens
        let mut ids = vec![10i64; 12000];
        ids[3227] = t;
        ids[3234] = t;
        let p = compute_prompt_cuts(&ids, 0, 0, false, -1, 6, t, -1, 2048, true, false, false, -1);
        // root 3227 -> 3224; turn 3234 -> 3232 leaves 8 tokens after the root: dropped
        assert_eq!(p.root_at, 3224);
        assert_eq!(p.turn_at, -1);
        assert_eq!(p.cuts, vec![3224, 11999]);
        for c in &p.cuts[..p.cuts.len() - 1] {
            assert_eq!(c % Q4_CUT_GRAIN, 0);
        }
        // a chat's last turn 3 tokens before the end: its cut moves down to floor4(11999 - 128) = 11868
        let mut ids2 = vec![10i64; 12000];
        ids2[11996] = t;
        let p2 = compute_prompt_cuts(&ids2, 0, 0, false, -1, 6, t, -1, 2048, true, false, false, -1);
        assert_eq!(p2.turn_at, 11868);
        assert_eq!(p2.cuts, vec![11868, 11999]);
        // cache off: no cuts, as before
        let p3 = compute_prompt_cuts(&ids, 0, 0, false, -1, 0, t, -1, 2048, true, false, false, -1);
        assert_eq!(p3.cuts, vec![11999]);
    }

    #[cfg(feature = "qwen4_35b")]
    #[test]
    fn q4_finalize_matches_the_cpp_fixed_cases() {
        // src/program/q4_cuts_test.cpp fixed_cases, the same expectations
        let m = 16384;
        let f = |r, t, msg, pin, from, n| q4_finalize_cuts(r, t, msg, pin, -1, from, n, m, false);
        // ids-200 p183: root 15572 left [15572, 31999) = 16384 + 43; now 15484 (rest 131)
        assert_eq!(f(15572, -1, -1, -1, 0, 32000), (vec![15484, 31999], 15484, -1, -1));
        assert_eq!(f(3227, 11996, -1, -1, 0, 12000), (vec![3224, 11868, 11999], 3224, 11868, -1));
        assert_eq!(f(-1, 11999, -1, -1, 0, 12000), (vec![11999], -1, 11999, -1));
        // a short cold tail (n - 1 = 2 * 16384 + 40): the last cut on the chunk grid, or none
        assert_eq!(f(-1, 30000, -1, -1, 0, 32809), (vec![16384, 32808], -1, 16384, -1));
        assert_eq!(f(-1, 10000, -1, -1, 0, 16384 + 41), (vec![16384 + 40], -1, -1, -1));
        assert_eq!(f(15572, 20000, -1, -1, 0, 32000), (vec![15572, 20000, 31999], 15572, 20000, -1));
        assert_eq!(f(15572, -1, -1, 15600, 0, 32000), (vec![15472, 15600, 31999], 15472, -1, -1));
        assert_eq!(q4_finalize_cuts(3227, 11996, -1, 4096, -1, 0, 12000, m, true), (vec![4096, 11999], -1, -1, -1));
        assert_eq!(f(-1, 200, -1, -1, 0, 255), (vec![254], -1, -1, -1));
    }

    /// q4_cuts_test.cpp `chunks_of`: a part [a, b) in chunks of min(m, (b - a) rounded up to 256) from a
    #[cfg(feature = "qwen4_35b")]
    fn q4_chunks(a: i64, b: i64, m: i64, out: &mut Vec<(i64, i64)>) {
        let len = b - a;
        if len <= 0 {
            return;
        }
        let r256 = (len + 255) / 256 * 256;
        let c = if m > 0 { m.min(r256) } else { r256 };
        let mut x = a;
        while x < b {
            out.push((x, b.min(x + c)));
            x += c;
        }
    }

    /// q4_cuts_test.cpp `check`, ported: "" = ok
    #[cfg(feature = "qwen4_35b")]
    #[allow(clippy::too_many_arguments)]
    fn q4_check(
        from: i64,
        n: i64,
        m: i64,
        pin: i64,
        reread: i64,
        reference: bool,
        plan: &(Vec<i64>, i64, i64, i64),
        exempt: &mut u64,
    ) -> String {
        let end = n - 1;
        let mut cold = Vec::new();
        q4_chunks(from, end, m, &mut cold);
        let fixed = |x: i64| x == from || x == end || (x == pin && pin > from) || (x == reread && reread > from);
        let mut at = from;
        for &to in &plan.0 {
            if to <= at {
                return "cuts not ascending".into();
            }
            let mut part = Vec::new();
            q4_chunks(at, to, m, &mut part);
            for &(a, b) in &part {
                if b - a >= Q4_MIN_PART || cold.contains(&(a, b)) {
                    continue;
                }
                if fixed(at) && fixed(to) {
                    *exempt += 1;
                    continue;
                }
                return format!("short chunk [{a},{b}) not in the cold read");
            }
            at = to;
        }
        if end > from && plan.0.last() != Some(&end) {
            return "plan does not end at n - 1".into();
        }
        for t in [plan.1, plan.2, plan.3] {
            if t < 0 || t == end || t == pin || t == reread {
                continue;
            }
            if reference {
                return "a template cut on the reference path".into();
            }
            if t % Q4_CUT_GRAIN != 0 {
                return format!("template cut {t} off the 4-grid");
            }
            if t <= from || t > end - Q4_MIN_PART {
                return format!("template cut {t} out of range");
            }
        }
        if q4_finalize_cuts(plan.1, plan.2, plan.3, pin, reread, from, n, m, reference) != *plan {
            return "not idempotent".into();
        }
        String::new()
    }

    /// The cross-language check (q4-prefill; waves/qwen4/prefill/q4cuts/q4cuts.py gen): every case of Q4CUTS_CASES planned
    /// and checked as q4_cuts_test.cpp does, written to Q4CUTS_OUT in its format (the two outputs must be identical); the
    /// real prompts of Q4CUTS_CASES.real also planned end to end (compute_prompt_cuts on their ids) and compared.
    /// `cargo test --features qwen4_35b -- --ignored q4_cuts_file`
    #[cfg(feature = "qwen4_35b")]
    #[test]
    #[ignore]
    fn q4_cuts_file() {
        use std::io::Write;
        let cases = std::env::var("Q4CUTS_CASES").expect("Q4CUTS_CASES");
        let out = std::env::var("Q4CUTS_OUT").expect("Q4CUTS_OUT");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
        let (mut n_cases, mut bad, mut exempt) = (0u64, 0u64, 0u64);
        let mut planned = std::collections::HashMap::new();
        for line in std::fs::read_to_string(&cases).unwrap().lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            let id = it.next().unwrap();
            let v: Vec<i64> = it.map(|x| x.parse().unwrap()).collect();
            let (from, n, m, root, turn, msg, pin, reread, reference) =
                (v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8] != 0);
            let plan = q4_finalize_cuts(root, turn, msg, pin, reread, from, n, m, reference);
            let cuts: Vec<String> = plan.0.iter().map(|c| c.to_string()).collect();
            writeln!(w, "{id} {} {} {} {}", cuts.join(","), plan.1, plan.2, plan.3).unwrap();
            let e = q4_check(from, n, m, pin, reread, reference, &plan, &mut exempt);
            if !e.is_empty() {
                if bad < 20 {
                    eprintln!("FAIL {id}: {e} (plan {})", cuts.join(","));
                }
                bad += 1;
            }
            if id.starts_with("real:") {
                planned.insert(id.to_string(), plan);
            }
            n_cases += 1;
        }
        // end to end on the real ids: the serve loop's own detection (compute_prompt_cuts) gives the same plan
        let mut e2e = 0u64;
        for line in std::fs::read_to_string(format!("{cases}.real")).unwrap_or_default().lines() {
            let (id, path) = line.split_once(' ').unwrap();
            let ids: Vec<i64> = std::fs::read_to_string(path)
                .unwrap()
                .trim()
                .trim_matches(',')
                .split(',')
                .filter(|x| !x.is_empty())
                .map(|x| x.parse().unwrap())
                .collect();
            for (path_tag, reference) in [("c3", false), ("ref", true)] {
                Q4_REF_TEST.with(|c| c.set(Some(reference)));
                let p = compute_prompt_cuts(&ids, 0, 0, false, -1, 6, 248045, -1, 2048, true, false, false, -1);
                let want = &planned[&format!("real:{id}:{path_tag}")];
                if (p.cuts.clone(), p.root_at, p.turn_at, p.message_at) != *want {
                    eprintln!("FAIL real:{id}:{path_tag}: compute_prompt_cuts {:?} vs the case file's {:?}", p, want);
                    bad += 1;
                }
                e2e += 1;
            }
        }
        Q4_REF_TEST.with(|c| c.set(None));
        println!(
            "q4_cuts_file: {n_cases} cases, {bad} failed, {exempt} short chunks between two fixed positions; {e2e} real \
             prompt-path plans end to end"
        );
        assert_eq!(bad, 0);
    }

    #[cfg(feature = "qwen4_35b")]
    #[test]
    fn q4_reference_path_has_no_template_cuts() {
        let t = 248045i64;
        // ids-ho200 p111's shape (turn tokens at 265 / 272, 12000 tokens) and a root + last turn far apart
        let mut ids = vec![10i64; 12000];
        ids[265] = t;
        ids[272] = t;
        ids[3000] = t;
        ids[11996] = t;
        Q4_REF_TEST.with(|c| c.set(Some(true)));
        let p = compute_prompt_cuts(&ids, 0, 0, false, -1, 6, t, -1, 2048, true, false, false, -1);
        assert_eq!((p.root_at, p.turn_at, p.message_at), (-1, -1, -1));
        assert_eq!(p.cuts, vec![11999]);
        // a client's pin stays
        let p2 = compute_prompt_cuts(&ids, 0, 0, false, -1, 6, t, -1, 2048, true, false, false, 4096);
        assert_eq!(p2.cuts, vec![4096, 11999]);
        // C3 (the default) still cuts, on the grid
        Q4_REF_TEST.with(|c| c.set(Some(false)));
        let p3 = compute_prompt_cuts(&ids, 0, 0, false, -1, 6, t, -1, 2048, true, false, false, -1);
        assert!(p3.cuts.len() > 1);
        assert!(p3.cuts[..p3.cuts.len() - 1].iter().all(|c| c % Q4_CUT_GRAIN == 0));
        Q4_REF_TEST.with(|c| c.set(None));
    }

    #[test]
    fn message_checkpoint_boundary_matches_cpp() {
        let im_start = 151644i64;
        let mut ids = vec![10i64; 10000];
        ids[0] = im_start;
        ids[2500] = im_start;
        ids[9000] = im_start;
        ids[9500] = im_start;

        // 9500 - 9000 = 500 <= 1024 and 9000 >= 8192 -> returns 9000
        let b = message_checkpoint_boundary(&ids, 0, 9500, im_start, 8192, 1024);
        assert_eq!(b, 9000);

        // If min_prefix is 9200, 9000 < 9200 -> returns -1
        let b2 = message_checkpoint_boundary(&ids, 0, 9500, im_start, 9200, 1024);
        assert_eq!(b2, -1);

        // If max_tail is 400, 9500 - 9000 = 500 > 400 -> returns -1
        let b3 = message_checkpoint_boundary(&ids, 0, 9500, im_start, 8192, 400);
        assert_eq!(b3, -1);
    }

    #[test]
    fn compute_prompt_cuts_orders_and_deduplicates() {
        let im_start = 151644i64;
        let user_tok = 872i64;
        let asst_tok = 77091i64;
        let mut ids = vec![42i64; 10000];
        ids[0] = im_start;
        ids[2500] = im_start;
        ids[2501] = user_tok;
        ids[9000] = im_start;
        ids[9001] = user_tok;
        ids[9500] = im_start;
        ids[9501] = asst_tok;

        let plan = compute_prompt_cuts(
            &ids, 0,     // resume
            0,     // read_from
            false, // resumed_from0
            -1,    // reread_to
            8,     // prompt_cache
            im_start, -1,    // tail_role_token
            2048,  // prompt_cache_root
            true,  // req_ckpt
            false, // multi_gpu
            true,  // message_checkpoint_env
            -1,    // pin_at
        );
        assert_eq!(plan.turn_at, 9500);
        assert_eq!(plan.root_at, 2500);
        assert_eq!(plan.message_at, 9000);
        assert_eq!(plan.cuts, vec![2500, 9000, 9500, 9999]);
    }

    #[test]
    fn prompt_end_checkpoint_for_a_raw_prompt() {
        // talus#60: plain text, no turn token: the cuts take no checkpoint, so the prompt end gets one
        let im_start = 248045i64;
        let ids = vec![42i64; 2763];
        let plan = compute_prompt_cuts(
            &ids, 0, 0, false, -1, 6, im_start, -1, 0, true, false, false, -1,
        );
        assert_eq!(plan.turn_at, -1);
        assert_eq!(plan.cuts, vec![2762]);
        let end = prompt_end_checkpoint(
            2763,
            plan.turn_at,
            plan.root_at,
            plan.message_at,
            -1,
            6,
            true,
            64,
            0,
        );
        assert_eq!(end, 2762);
        // resumed from the live state at 2762 (nothing left to read): still the end, so a re-send finds it
        let plan = compute_prompt_cuts(
            &ids, 2762, 2762, false, -1, 6, im_start, -1, 0, true, false, false, -1,
        );
        assert!(plan.cuts.is_empty());
        assert_eq!(
            prompt_end_checkpoint(
                2763,
                plan.turn_at,
                plan.root_at,
                plan.message_at,
                -1,
                6,
                true,
                64,
                0
            ),
            2762
        );
    }

    #[test]
    fn prompt_end_checkpoint_skips_when_a_checkpoint_is_near_the_end() {
        // a chat prompt: the turn checkpoint is 3 tokens before the end (<|im_start|>assistant\n)
        assert_eq!(
            prompt_end_checkpoint(10000, 9996, -1, -1, -1, 6, true, 64, 0),
            -1
        );
        // the turn is far from the end (a raw continuation after a chat): the end gets one too
        assert_eq!(
            prompt_end_checkpoint(10000, 5000, -1, -1, -1, 6, true, 64, 0),
            9999
        );
        // a pin near the end counts like any checkpoint of the request
        assert_eq!(
            prompt_end_checkpoint(10000, -1, -1, -1, 9990, 6, true, 64, 0),
            -1
        );
        // short prompts are cheaper to read again
        assert_eq!(
            prompt_end_checkpoint(60, -1, -1, -1, -1, 6, true, 64, 0),
            -1
        );
        assert_eq!(
            prompt_end_checkpoint(66, -1, -1, -1, -1, 6, true, 64, 0),
            65
        );
        // no conversation cache, or ckpt=0: none
        assert_eq!(
            prompt_end_checkpoint(10000, -1, -1, -1, -1, 0, true, 64, 0),
            -1
        );
        assert_eq!(
            prompt_end_checkpoint(10000, -1, -1, -1, -1, 6, false, 64, 0),
            -1
        );
        assert_eq!(prompt_end_checkpoint(1, -1, -1, -1, -1, 6, true, 0, 0), -1);
    }

    #[test]
    fn prompt_end_checkpoint_counts_the_checkpoint_the_request_resumed_from() {
        // a chat prompt sent again: resumed at its turn checkpoint, no turn left to read, so turn_at is -1. Before this,
        // nearest was 0 and the end took a checkpoint, which moved where the next turn of the chat resumed
        let im_start = 248045i64;
        let mut ids = vec![42i64; 3736];
        ids[3731] = im_start;
        let plan = compute_prompt_cuts(
            &ids, 3731, 3731, false, -1, 6, im_start, -1, 0, true, false, false, -1,
        );
        assert_eq!(plan.turn_at, -1);
        assert_eq!(
            prompt_end_checkpoint(
                3736,
                plan.turn_at,
                plan.root_at,
                plan.message_at,
                -1,
                6,
                true,
                64,
                3731
            ),
            -1
        );
        // the same resume position from the live state keeps the end checkpoint: the live state is not kept
        assert_eq!(
            prompt_end_checkpoint(
                3736,
                plan.turn_at,
                plan.root_at,
                plan.message_at,
                -1,
                6,
                true,
                64,
                0
            ),
            3735
        );
        // a raw prompt extended past a checkpoint by more than --short-read still gets one at its new end
        assert_eq!(
            prompt_end_checkpoint(10000, -1, -1, -1, -1, 6, true, 64, 9000),
            9999
        );
        // and by no more than that it does not
        assert_eq!(
            prompt_end_checkpoint(10000, -1, -1, -1, -1, 6, true, 64, 9950),
            -1
        );
    }
}
