//! Mode 2 (two-box) pipeline of the deepseek41 engine (M5). Contiguous split: the head owns the embedding, layers
//! 0..split, the output head and the sampler; the worker owns split..n_layer. Every compressed layer reads its kv /
//! index source inside its own stage (`stage_split_check`), so no cache crosses the link. Per decode token the head
//! sends its residual stream [hc][n] f32 and the last FFN pre-mix [hc]; the worker runs its layers and returns the
//! same (two hops per token). A prefill chunk sends pf.a [bn][hc][n] and the mix blocks [bn][2 mx].
//!
//! Messages (talus-cluster frames):
//! - Hello (Kv: model, hp fnv, n_layer, split, max_ctx, prefill_chunk, fa_dense) / HelloAck.
//! - Step (pos0 = first position, rows = tokens, flags F_PREFILL; payload tokens u32 + state f32) / Ret (the state;
//!   `step` = the worker's compute time in us).
//! - Flush (TALUS_DS_CLUSTER_VERIFY: `verify_keep`, commit_keep rows of the open verify that ends at pos0) / Ret.
//! - Reset, Commit (snapshot into the worker's one slot), Cache (restore that slot; pos0 = its position) / Ret.
//! - Bye. Err (text) from the worker on any failure: the session ends, the worker resets and accepts the next head.
use std::time::{Duration, Instant};

use talus_cluster::{Header, Kv, Link, MsgType};
use talus_core_api::{CoreError, Result};

use super::super::ffi::{d2h, h2d, sync};
use super::super::hparams::Ds41Hparams;
use super::dspark_gpu::{cap_pf_range, CapAt, CAP_ROW};
use super::{bad, Ds41Engine, Snapshot};

/// Step flag: a prefill chunk (else one decode token).
const F_PREFILL: u32 = 1 << 8;
/// Step flag: the rows of a `verify_dec` (TALUS_DS_CLUSTER_VERIFY); payload tokens u32 + [R] x ([hc][n] + [hc]) f32.
const F_VERIFY: u32 = 1 << 9;

/// Step flag (TALUS_DS_CLUSTER_DSPARK): the Ret also carries the captured DSpark target rows ([3][5120] f32 each): one for a
/// decode step, one per verify row, or the prefill chunk's positions in the last DSP_WIN before commit_keep (the prompt end).
const F_CAP: u32 = 1 << 10;

/// `TALUS_DS_CLUSTER_DSPARK=1` (opt-in, both stages): DSpark on a Mode 2 cluster. The head holds the drafter; the worker owns
/// its target layers, captures their rows and returns them with every step. Bitwise: proposals are the single-process ones.
pub(super) fn cluster_dspark_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TALUS_DS_CLUSTER_DSPARK").is_ok_and(|v| v.trim() == "1"))
}

fn tl_text(tl: &[usize]) -> String {
    let v: Vec<String> = tl.iter().map(|x| x.to_string()).collect();
    v.join(",")
}

/// What a Step carries (index into `Head::stats`).
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Decode,
    Prefill,
    Verify,
}

/// Err when a compressed layer of the stage `lo..hi` reads its kv / index source (the last source layer at or below
/// it, as `Ds41Hparams::kv_source_of`) from below `lo`.
pub fn stage_split_check(
    ratios: &[u32],
    kv: &[usize],
    idx: &[usize],
    lo: usize,
    hi: usize,
) -> std::result::Result<(), String> {
    let src = |s: &[usize], il: usize| {
        if ratios.get(il).copied().unwrap_or(0) == 0 {
            None
        } else {
            s.iter().copied().filter(|&x| x <= il).max()
        }
    };
    for il in lo..hi {
        for (what, s) in [("kv", src(kv, il)), ("index", src(idx, il))] {
            if let Some(s) = s.filter(|&s| s < lo) {
                return Err(format!(
                    "layer {il} reads the {what} source layer {s}, outside its stage {lo}..{hi}"
                ));
            }
        }
    }
    Ok(())
}

/// The valid split nearest n_layer / 2 (ties: the higher one, so the head with the embedding gets more layers).
pub fn default_split(hp: &Ds41Hparams) -> Option<usize> {
    let n = hp.n_layer;
    (1..n)
        .filter(|&s| {
            stage_split_check(
                &hp.compress_ratios,
                &hp.kv_source_layers,
                &hp.idx_source_layers,
                s,
                n,
            )
            .is_ok()
        })
        .min_by_key(|&s| (s.abs_diff(n / 2), usize::MAX - s))
}

fn ioe(what: &'static str) -> impl Fn(std::io::Error) -> CoreError {
    move |e| CoreError::IoError {
        message: format!("cluster {what}: {e}"),
    }
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain f32 data viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: plain f32 data viewed as bytes (any bit pattern is a valid f32).
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    // SAFETY: plain u32 data viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Head side of the link, with per-kind round-trip totals: [decode, prefill, verify] (count, seconds, worker seconds).
pub(super) struct Head {
    link: Link,
    stats: [(u64, f64, f64); 3],
    /// the worker can verify (its Hello ack said so)
    pub(super) verify: bool,
    /// the worker returns the captured target rows of this head's drafter (TALUS_DS_CLUSTER_DSPARK on both)
    pub(super) dspark: bool,
    /// worker µs of every decode round trip (diagnostics: TALUS_DS_TOK_MS)
    pub(super) step_us: Vec<u64>,
}

/// Sequence control the head mirrors to the worker.
pub(super) enum Ctl {
    Reset,
    Snapshot,
    Restore(usize),
}

impl Ds41Engine {
    fn stage_kv(&self) -> Kv {
        let mut kv = Kv::new();
        let hp_fnv = format!("{:?}", self.hp)
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
                (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
            });
        kv.put("model", "deepseek41")
            .put("hp", format!("{hp_fnv:016x}"))
            .put("n_layer", self.hp.n_layer)
            .put("max_ctx", self.opts.max_ctx)
            .put("prefill_chunk", self.opts.prefill_chunk)
            .put("fa_dense", self.opts.fa_dense as u8);
        kv
    }

    /// Head: connect to the worker (it may still be loading: wait up to TALUS_CLUSTER_WAIT_S, default 3600 s) and
    /// check that it runs the same model and settings and owns exactly the layers past ours.
    pub(super) fn connect_worker(&mut self, addr: &str) -> Result<()> {
        let wait = std::env::var("TALUS_CLUSTER_WAIT_S")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(3600);
        eprintln!("ds41: connecting to the worker at {addr} (up to {wait} s)");
        let mut link = Link::connect(addr, Duration::from_secs(wait)).map_err(ioe("connect"))?;
        let mut kv = self.stage_kv();
        kv.put("split", self.layers.range().end);
        link.send_msg(MsgType::Hello, &kv.encode())
            .map_err(ioe("hello"))?;
        let (_, b) = link.expect(MsgType::HelloAck).map_err(ioe("hello"))?;
        let ack = Kv::decode(&b);
        eprintln!(
            "ds41: worker {} ({}) owns layers {}..{}",
            link.peer,
            link.kind(),
            ack.get("lo").unwrap_or("?"),
            ack.get("hi").unwrap_or("?")
        );
        link.steady();
        self.head = Some(Head {
            link,
            stats: [(0, 0.0, 0.0); 3],
            verify: ack.get("verify") == Some("1"),
            dspark: cluster_dspark_on()
                && self
                    .dsp
                    .as_ref()
                    .is_some_and(|g| ack.get("dspark") == Some(tl_text(&g.cap.tl).as_str())),
            step_us: Vec::new(),
        });
        Ok(())
    }

    /// Head: one Step round trip; `st` goes out and comes back in place.
    fn exchange(&mut self, kind: Kind, pos0: usize, toks: &[u32], st: &mut [f32]) -> Result<()> {
        let pf_end = self.dsp_pf_end;
        let (at, rows) = match kind {
            Kind::Decode => (CapAt::Dec, 1),
            Kind::Verify => (CapAt::Ver, toks.len()),
            Kind::Prefill => {
                let r = cap_pf_range(pos0, toks.len(), pf_end);
                (CapAt::Pf(r.start), r.len())
            }
        };
        let h = self.head.as_mut().unwrap();
        let mut cap = vec![0f32; if h.dspark { rows * CAP_ROW } else { 0 }];
        let t0 = Instant::now();
        let mut hd = Header::new(MsgType::Step);
        hd.flags = match kind {
            Kind::Decode => 0,
            Kind::Prefill => F_PREFILL,
            Kind::Verify => F_VERIFY,
        };
        if h.dspark {
            hd.flags |= F_CAP;
            hd.commit_keep = pf_end as u32;
        }
        hd.pos0 = pos0 as u32;
        hd.rows = toks.len() as u32;
        hd.n_tokens = toks.len() as u32;
        h.link
            .send(hd, &[u32_bytes(toks), f32_bytes(st)])
            .map_err(ioe("send step"))?;
        let rh = h.link.recv_header().map_err(ioe("receive"))?;
        match rh.msg() {
            Some(MsgType::Ret) => {}
            Some(MsgType::Err) => {
                let b = h.link.recv_vec(&rh).map_err(ioe("receive"))?;
                return Err(bad(format!("worker: {}", String::from_utf8_lossy(&b))));
            }
            m => return Err(bad(format!("cluster: expected Ret, got {m:?}"))),
        }
        let (nb, nc) = (std::mem::size_of_val(st), cap.len() * 4);
        if Link::body_len(&rh) != nb + nc {
            return Err(bad(format!(
                "cluster: Ret of {} B, expected {}",
                Link::body_len(&rh),
                nb + nc
            )));
        }
        if nc == 0 {
            h.link
                .recv_into(&rh, f32_bytes_mut(st))
                .map_err(ioe("receive"))?;
        } else {
            let b = h.link.recv_vec(&rh).map_err(ioe("receive"))?;
            f32_bytes_mut(st).copy_from_slice(&b[..nb]);
            f32_bytes_mut(&mut cap).copy_from_slice(&b[nb..]);
        }
        let s = &mut h.stats[kind as usize];
        s.0 += 1;
        s.1 += t0.elapsed().as_secs_f64();
        s.2 += rh.step as f64 * 1e-6;
        if kind == Kind::Decode {
            h.step_us.push(rh.step);
        }
        if cap.is_empty() {
            return Ok(());
        }
        self.dsp_cap_xfer(at, &mut cap, true)
    }

    /// Head, after its layers of a decode step: the worker's layers over `a` / fmix[1].
    pub(super) fn remote_decode(&mut self, tok: u32, t: usize) -> Result<()> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        let na = hc * n;
        let mut st = vec![0f32; na + hc];
        sync(self.s)?;
        d2h(st.as_mut_ptr().cast(), self.a.p, na * 4)?;
        d2h(st[na..].as_mut_ptr().cast(), self.fmix[1].p, hc * 4)?;
        self.exchange(Kind::Decode, t, &[tok], &mut st)?;
        h2d(self.a.p, st.as_ptr().cast(), na * 4)?;
        h2d(self.fmix[1].p, st[na..].as_ptr().cast(), hc * 4)
    }

    /// Head, after its layers of a prefill chunk at p0: the worker's layers over pf.a / mix.
    pub(super) fn remote_prefill(&mut self, toks: &[u32], p0: usize) -> Result<()> {
        let bn = toks.len();
        let mut st = vec![0f32; self.pf_state_len(bn)];
        self.pf_state_xfer(bn, &mut st, false)?;
        self.exchange(Kind::Prefill, p0, toks, &mut st)?;
        self.pf_state_xfer(bn, &mut st, true)
    }

    /// Head, after its layers of a verify at t0: the rows' states through the worker's layers.
    pub(super) fn remote_verify(&mut self, toks: &[u32], t0: usize, st: &mut [f32]) -> Result<()> {
        self.exchange(Kind::Verify, t0, toks, st)
    }

    /// Head: mirror `verify_keep(keep)` of the verify that ended at `end` to the worker (no-op without a link).
    pub(super) fn remote_keep(&mut self, keep: usize, end: usize) -> Result<()> {
        let Some(h) = self.head.as_mut() else {
            return Ok(());
        };
        let mut hd = Header::new(MsgType::Flush);
        hd.pos0 = end as u32;
        hd.commit_keep = keep as u32;
        h.link.send(hd, &[]).map_err(ioe("send keep"))?;
        h.link.expect(MsgType::Ret).map_err(ioe("keep"))?;
        Ok(())
    }

    /// Head: mirror a sequence control to the worker (no-op without a link).
    pub(super) fn remote_ctl(&mut self, c: Ctl) -> Result<()> {
        let Some(h) = self.head.as_mut() else {
            return Ok(());
        };
        let mut hd = Header::new(match c {
            Ctl::Reset => MsgType::Reset,
            Ctl::Snapshot => MsgType::Commit,
            Ctl::Restore(_) => MsgType::Cache,
        });
        if let Ctl::Restore(p) = c {
            hd.pos0 = p as u32;
        }
        h.link.send(hd, &[]).map_err(ioe("send"))?;
        h.link.expect(MsgType::Ret).map_err(ioe("control"))?;
        Ok(())
    }

    /// Worker: one decode token over the owned layers; `st` = [hc][n] stream + [hc] FFN pre-mix in and out.
    fn stage_decode(&mut self, tok: u32, st: &mut [f32]) -> Result<()> {
        let t = self.pos;
        if t >= self.opts.max_ctx {
            return Err(bad(format!("context full ({})", self.opts.max_ctx)));
        }
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        let na = hc * n;
        if st.len() != na + hc {
            return Err(bad(format!("decode stage: state of {} floats", st.len())));
        }
        self.set_step(t)?;
        h2d(self.a.p, st.as_ptr().cast(), na * 4)?;
        h2d(self.fmix[1].p, st[na..].as_ptr().cast(), hc * 4)?;
        self.decode_layers(tok, t, None)?;
        sync(self.s)?;
        d2h(st.as_mut_ptr().cast(), self.a.p, na * 4)?;
        d2h(st[na..].as_mut_ptr().cast(), self.fmix[1].p, hc * 4)?;
        self.hist.push(tok);
        self.pos += 1;
        Ok(())
    }

    fn worker_session(&mut self, link: &mut Link, snap: &mut Option<Snapshot>) -> Result<()> {
        let h = link.recv_header().map_err(ioe("hello"))?;
        let b = link.recv_vec(&h).map_err(ioe("hello"))?;
        if h.msg() != Some(MsgType::Hello) {
            return Err(bad(format!("expected Hello, got {:?}", h.msg())));
        }
        let hello = Kv::decode(&b);
        let me = self.stage_kv();
        for (k, v) in &me.0 {
            if hello.get(k) != Some(v.as_str()) {
                return Err(bad(format!(
                    "head {k} = {:?}, worker {k} = {v}",
                    hello.get(k)
                )));
            }
        }
        let lo = self.layers.lo;
        if hello.get_i64("split") != Some(lo as i64) {
            return Err(bad(format!(
                "head split {:?}, worker owns {lo}..",
                hello.get("split")
            )));
        }
        let mut ack = me;
        ack.put("lo", lo)
            .put("hi", self.layers.range().end)
            .put("verify", self.vd_unsupported().is_none() as u8)
            .put(
                "dspark",
                self.cap_only
                    .as_ref()
                    .map_or_else(String::new, |c| tl_text(&c.tl)),
            );
        link.send_msg(MsgType::HelloAck, &ack.encode())
            .map_err(ioe("hello"))?;
        link.steady();
        let mut buf: Vec<u8> = Vec::new();
        let ok = |link: &mut Link| -> Result<()> {
            link.send(Header::new(MsgType::Ret), &[])
                .map_err(ioe("send"))
        };
        loop {
            let h = link.recv_header().map_err(ioe("receive"))?;
            buf.resize(Link::body_len(&h), 0);
            link.recv_into(&h, &mut buf).map_err(ioe("receive"))?;
            match h.msg() {
                Some(MsgType::Step) => {
                    let t0 = Instant::now();
                    let bn = h.rows as usize;
                    if h.pos0 as usize != self.pos || bn == 0 || buf.len() < bn * 4 {
                        return Err(bad(format!(
                            "step at {} x {bn}, worker at {}",
                            h.pos0, self.pos
                        )));
                    }
                    let toks: Vec<u32> = buf[..bn * 4]
                        .chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let mut st: Vec<f32> = buf[bn * 4..]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if h.flags & F_CAP != 0 && self.cap_only.is_none() {
                        return Err(bad(
                            "capture asked of a worker without TALUS_DS_CLUSTER_DSPARK=1".into(),
                        ));
                    }
                    let (pf_p0, pf_end) = (self.pos, h.commit_keep as usize);
                    let mut at = (CapAt::Dec, 1);
                    if h.flags & F_PREFILL != 0 {
                        self.dsp_pf_end = pf_end;
                        let r = cap_pf_range(pf_p0, bn, pf_end);
                        at = (CapAt::Pf(r.start), r.len());
                        if self.pf.is_none() {
                            return Err(bad("prefill step: worker without --prefill-chunk".into()));
                        }
                        self.prefill_stage(&toks, Some(&mut st))?;
                    } else if h.flags & F_VERIFY != 0 {
                        at = (CapAt::Ver, bn);
                        self.pf_ring_drop();
                        self.verify_stage(&toks, &mut st)?;
                    } else {
                        if bn != 1 {
                            return Err(bad(format!("decode step of {bn} tokens")));
                        }
                        self.pf_ring_drop();
                        self.stage_decode(toks[0], &mut st)?;
                    }
                    let mut cap = vec![
                        0f32;
                        if h.flags & F_CAP != 0 {
                            at.1 * CAP_ROW
                        } else {
                            0
                        }
                    ];
                    if !cap.is_empty() {
                        self.dsp_cap_xfer(at.0, &mut cap, false)?;
                    }
                    let mut r = Header::new(MsgType::Ret);
                    r.step = t0.elapsed().as_micros() as u64;
                    r.pos0 = self.pos as u32;
                    link.send(r, &[f32_bytes(&st), f32_bytes(&cap)])
                        .map_err(ioe("send"))?;
                }
                Some(MsgType::Flush) => {
                    if h.pos0 as usize != self.pos {
                        return Err(bad(format!("keep at {}, worker at {}", h.pos0, self.pos)));
                    }
                    self.verify_keep(h.commit_keep as usize)?;
                    ok(link)?;
                }
                Some(MsgType::Reset) => {
                    self.pf_ring_drop();
                    self.reset()?;
                    ok(link)?;
                }
                Some(MsgType::Commit) => {
                    *snap = Some(self.snapshot()?);
                    ok(link)?;
                }
                Some(MsgType::Cache) => {
                    match snap.as_ref() {
                        Some(s) if s.pos == h.pos0 as usize => self.restore(s)?,
                        _ => {
                            return Err(bad(format!(
                                "restore at {}: no worker snapshot there",
                                h.pos0
                            )))
                        }
                    }
                    ok(link)?;
                }
                Some(MsgType::Heartbeat) => {}
                Some(MsgType::Bye) => return Ok(()),
                m => return Err(bad(format!("unexpected message {m:?}"))),
            }
        }
    }
}

/// `--cluster-role worker`: listen on the spec's address and serve heads one at a time (the weights stay loaded; each
/// session starts from a reset sequence). TALUS_DS_WORKER_ONCE=1: return after the first session (tests).
pub fn serve_worker(eng: &mut Ds41Engine) -> Result<()> {
    let Some(sp) = eng.opts.cluster.clone() else {
        return Err(bad("serve_worker: no cluster spec".into()));
    };
    let once = std::env::var("TALUS_DS_WORKER_ONCE").is_ok_and(|v| v.trim() == "1");
    let l = Link::listen(&sp.addr).map_err(ioe("listen"))?;
    let r = eng.layers.range();
    eprintln!(
        "ds41 worker: listening on {} (layers {}..{})",
        sp.addr, r.start, r.end
    );
    loop {
        let mut link = match Link::accept(&l) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("ds41 worker: accept: {e}");
                continue;
            }
        };
        eprintln!("ds41 worker: head {} connected", link.peer);
        let mut snap = None;
        let t0 = Instant::now();
        match eng.worker_session(&mut link, &mut snap) {
            Ok(()) => eprintln!(
                "ds41 worker: head said bye after {:.1} s",
                t0.elapsed().as_secs_f64()
            ),
            Err(e) => {
                eprintln!("ds41 worker: session ended: {e}");
                let _ = link.send_msg(MsgType::Err, e.to_string().as_bytes());
            }
        }
        eng.pf_ring_drop();
        eng.reset()?;
        if once {
            return Ok(());
        }
    }
}

impl Drop for Head {
    fn drop(&mut self) {
        let _ = self.link.send_msg(MsgType::Bye, &[]);
        for (k, (c, s, w)) in ["decode", "prefill", "verify"].iter().zip(self.stats) {
            if c > 0 {
                eprintln!(
                    "ds41 cluster: {c} {k} round trips, {:.3} ms mean (worker {:.3} ms, link + copies {:.3} ms)",
                    s * 1e3 / c as f64,
                    w * 1e3 / c as f64,
                    (s - w) * 1e3 / c as f64
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::stage_split_check;

    #[test]
    fn split_keeps_sources_in_stage() {
        // UD-IQ1_M: ratios 0 for 0-1, 4 for 2-19, 128 for 20-39 (values only matter for 0 / non-0)
        let mut ud = vec![0u32; 2];
        ud.extend(std::iter::repeat_n(4, 18));
        ud.extend(std::iter::repeat_n(128, 20));
        let (kv, idx) = ([2, 8, 14, 20], [2, 8, 14, 20, 24, 28, 32, 36]);
        assert!(stage_split_check(&ud, &kv, &idx, 20, 40).is_ok());
        assert!(stage_split_check(&ud, &kv, &idx, 2, 40).is_ok());
        // 10-13 read layer 8, 30-39 read layer 20 (the design's interleaved halves)
        assert!(stage_split_check(&ud, &kv, &idx, 10, 20).is_err());
        let e = stage_split_check(&ud, &kv, &idx, 30, 40).unwrap_err();
        assert!(e.contains("layer 30 reads the kv source layer 20"), "{e}");
        // mini L6: sources [2, 4], ratios 0 0 2 2 1 1
        let mini = [0, 0, 2, 2, 1, 1];
        let ok: Vec<usize> = (1..6)
            .filter(|&s| stage_split_check(&mini, &[2, 4], &[2, 4], s, 6).is_ok())
            .collect();
        assert_eq!(ok, vec![1, 2, 4]);
    }
}
