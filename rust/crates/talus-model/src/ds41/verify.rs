//! TALUS_DS_VERIFY_DEC: the decode-path batched verify. `verify_dec` runs R tokens at the next R positions through the
//! decode kernels layer-major (per layer: every row's attention in position order, then one routed-expert stage for
//! the union of the rows' picks), so each row's logits and the state it leaves are bitwise those of R `decode` calls:
//! - the weight-bound GEMVs take R columns per launch (dense_mmvq ncols R, the router T R, mmvq_ids R x k slots with
//!   x column slot / k); each column / slot runs the 1-token arithmetic;
//! - the attention core, the compressor and the HC mixes stay per row in position order, on per-row masks set
//!   exactly as `set_step` would (cell positions advanced row by row);
//! - the staging slots take the union of the rows' misses (rows grouped so a group's misses fit the k slots).
//!
//! `verify_keep(n)` then keeps the first n rows (state = n decodes): the raw cells, compressed slots and compressor
//! rings the dropped rows wrote are restored from copies taken during the verify.

use std::ffi::{c_int, c_void};

use talus_core_api::Result;

use super::super::ffi::{d2d_async, d2h, h2d, h2d_async, sync};
use super::*;

/// Array bound of the per-row-count statistics: the most rows a verify can ever take. The active cap is [`verify_rows`].
const VERIFY_STABLE_MAX_ROWS: usize = 16;
pub const VERIFY_MAX_ROWS: usize = 24;
/// Columns per dense GEMV / router launch (dense_mmvq: ncols <= 8; the router takes a tiled variant at T >= 16), so
/// wider verifies launch in column chunks; each column runs the 1-token arithmetic either way (bitwise).
const VERIFY_KERNEL_COLS: usize = 8;

/// Ids per `mmvq_ids` launch the kernel still pairs duplicate experts in (mimo_kernels.cu `n_ids <= 64`).
const IDS_PAIR_MAX: usize = 64;

/// Capture existing host-visible grouped routing and staging plans for offline replay.
/// This diagnostic adds no GPU copy or synchronization.
fn verify_res_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_TRACE_VRES"))
}

/// Keep the staging-first cache policy for narrow verification and native
/// drafting. Let wide lookup windows use the full LRU when explicitly enabled.
fn protect_verify_expert_cache(rows: usize, experts_per_row: usize) -> bool {
    static WIDE_RETENTION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let wide_retention = *WIDE_RETENTION.get_or_init(|| {
        let enabled = std::env::var("TALUS_DS_EXPERIMENT_XCACHE_WIDE").is_ok_and(|v| v == "1");
        if enabled {
            eprintln!("ds41: wide verify expert retention above {IDS_PAIR_MAX} routed slots");
        }
        enabled
    });
    !wide_retention || rows * experts_per_row <= IDS_PAIR_MAX
}

/// `TALUS_DS_VIDS_SPLIT=1` (opt-in, bitwise: a position's output depends only on its id, x row and weights): routed-expert
/// launches of more than IDS_PAIR_MAX positions (R >= 11) go in whole-row chunks, so each keeps the kernel's
/// duplicate-pair sharing. Off = one launch, which reads every position's expert separately.
fn vids_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VIDS_SPLIT"))
}

/// Split expert launches so far (TALUS_DS_VIDS_SPLIT activity check).
static VIDS_SPLIT_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whole-row position chunks (offset, count) covering 0..ns; one chunk when ns fits or `on` is false.
fn ids_chunks(ns: usize, k: usize, on: bool) -> Vec<(usize, usize)> {
    let step = IDS_PAIR_MAX / k.max(1) * k.max(1);
    if !on || ns <= IDS_PAIR_MAX || step == 0 {
        return vec![(0, ns)];
    }
    (0..ns)
        .step_by(step)
        .map(|o| (o, step.min(ns - o)))
        .collect()
}

/// `TALUS_DS_VERIFY_ROWS` text -> rows per verify: unset / empty / unparsable = 8 (the shipped cap), clamped to
/// 8..=16, or 8..=24 for the experimental single-host row split.
fn parse_rows(v: Option<&str>, experimental: bool) -> usize {
    let limit = if experimental {
        VERIFY_MAX_ROWS
    } else {
        VERIFY_STABLE_MAX_ROWS
    };
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(8)
        .clamp(8, limit)
}

/// Retain one supported u96 group at 17–20 rows and two at 22–24 when possible.
fn wide_row_split(rows: usize, k: usize) -> Option<usize> {
    if k != 6 || !(VERIFY_STABLE_MAX_ROWS + 1..=VERIFY_MAX_ROWS).contains(&rows) {
        return None;
    }
    Some((rows / 2).max(11))
}

pub fn verify_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        parse_rows(
            std::env::var("TALUS_DS_VERIFY_ROWS").ok().as_deref(),
            flag1("TALUS_DS_EXPERIMENT_R24") && wide_union_enabled(),
        )
    })
}

/// TALUS_DS_VSPLIT plan for one verify row group.
#[derive(Debug, PartialEq)]
enum VSplit {
    /// not enabled, or nothing to load
    Off,
    /// every position misses: no hit slot to stand in for them (today's path)
    AllMiss,
    /// miss positions (their expert is loaded by this group; repeats of one expert all listed) and the slot ids for the
    /// hit pass (miss positions -> the first hit position's slot)
    Split { miss: Vec<usize>, hid: Vec<i32> },
}

fn vsplit_plan(gids: &[i32], sid: &[i32], load: &[(i32, usize)]) -> VSplit {
    if load.is_empty() {
        return VSplit::Off;
    }
    let miss: Vec<usize> = (0..gids.len())
        .filter(|&j| load.iter().any(|&(e, _)| e == gids[j]))
        .collect();
    match (0..gids.len()).find(|j| !miss.contains(j)) {
        None => VSplit::AllMiss,
        Some(h) => {
            let mut hid = sid.to_vec();
            for &j in &miss {
                hid[j] = sid[h];
            }
            VSplit::Split { miss, hid }
        }
    }
}

/// TALUS_DS_VSPLIT_CHECK=1 (with TALUS_DS_VSPLIT=1; diagnostics, syncs): write a NaN sentinel over every miss position's
/// yd slice after the hit pass and check after the recompute that none survived.
fn vsplit_check() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TALUS_DS_VSPLIT_CHECK").is_ok_and(|v| v.trim() == "1"))
}

/// `TALUS_DS_VIDX` (DEFAULT ON since Talus 2.0; `=0` = the per-row path): in a verify, each layer with its own indexer scores all R rows in one batched
/// `talus_ds_lidx_b` + `talus_ds_topk_b` (one read of the index keys) instead of R single-token lidx / topk calls.
/// Bitwise: lidx_b's kernels share the single-token kernel's reduction (prefill), topk_b runs the same
/// radix body. `TALUS_DS_VIDX_DUMP=<file>`: per (verify, layer, row) hashes of the scores, the selected ids and the
/// mask row the indexer read, plus the row's mask offset in the block (the on / off dumps must be equal).
pub fn vidx_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VIDX").ok().as_deref()))
}

static VIDX_DUMP: std::sync::Mutex<Option<std::io::BufWriter<std::fs::File>>> =
    std::sync::Mutex::new(None);
/// [batched layer calls, rows scored, max n_kv, dump lines]
static VIDX_N: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn vidx_dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("TALUS_DS_VIDX_DUMP") {
        Ok(p) if !p.is_empty() => match std::fs::File::create(&p) {
            Ok(f) => {
                *VIDX_DUMP.lock().unwrap() = Some(std::io::BufWriter::new(f));
                true
            }
            Err(e) => {
                eprintln!("ds41 vidx: TALUS_DS_VIDX_DUMP {p}: {e}");
                false
            }
        },
        _ => false,
    })
}

fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x100000001b3)
    })
}

/// One stderr line: the VIDX counters (None when VIDX is off and nothing was dumped).
pub fn vidx_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let n: Vec<u64> = VIDX_N.iter().map(|a| a.load(Relaxed)).collect();
    if let Some(w) = VIDX_DUMP.lock().unwrap().as_mut() {
        use std::io::Write;
        let _ = w.flush();
    }
    (vidx_on() || n[3] > 0).then(|| {
        format!(
            "ds41 vidx: {} {} batched indexer layer calls, {} rows scored, max n_kv {}, {} dump lines",
            if vidx_on() { "on" } else { "off" },
            n[0],
            n[1],
            n[2],
            n[3]
        )
    })
}

/// Verify-row cost, stage 1 (PROPOSAL-verify-row-cost.md, opt-in, each bitwise):
/// `TALUS_DS_VOVL=1` (A2): on hybrid layers the router ids go to pinned memory behind an event and the shared expert is
/// queued before the host waits; the slot-id uploads are async from pinned memory (no blocking `hipMemcpy`).
/// `TALUS_DS_VSLOT=1` (A1, implies VOVL): the routed experts of all rows launch right after the router, on slot ids
/// looked up on the device from the layer's slot map as it stands (`talus_xs_remap2` with a no-miss site: unmapped
/// experts read slot 0); the host then plans / stages exactly as today and recomputes each position whose expert was
/// not mapped alone with its real slot (the VSPLIT argument: a position's output depends only on its id, x row and
/// weights). `TALUS_DS_VSLOT_CHECK=1` checks the device ids against the host's. `TALUS_DS_VBATCH=1` (A6): the per-row
/// RMS norms before attention and FFN run as one multi-row launch (same kernel, one block per row).
/// VENG read threads of one verify; any still running are joined on drop (early returns included), so no thread
/// writes a pinned buffer after its verify ended.
struct EngJobs(Vec<Option<std::thread::JoinHandle<std::io::Result<()>>>>);
impl Drop for EngJobs {
    fn drop(&mut self) {
        for j in self.0.iter_mut().filter_map(Option::take) {
            let _ = j.join();
        }
    }
}

fn flag1(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}
pub fn vslot_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VSLOT").ok().as_deref()))
}
pub fn vovl_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VOVL") || vslot_on())
}
pub fn vbatch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VBATCH").ok().as_deref()))
}
/// Stage 1 + 1b default ON (since 2.0, after the bitwise gates):
/// `TALUS_DS_VSLOT` (implies VOVL), `TALUS_DS_VBATCH`, `TALUS_DS_VENG`, `TALUS_DS_VMISS`; each `=0` is its kill switch,
/// all four `=0` is the pre-flip path.
/// `TALUS_DS_VENG` (A7): the Engram rows of every verify row are read at verify start into per-(layer, row) pinned
/// buffers and uploaded async into per-row device staging (same bytes, same kernels, no per-row `sync` / blocking copy).
/// `TALUS_DS_VMISS=1` (A2b): a hybrid layer's staging copies of consecutive missed experts with contiguous source and
/// destination go as one copy per tensor (same bytes to the same places).
pub fn veng_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VENG").ok().as_deref()))
}
pub fn vmiss_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VMISS").ok().as_deref()))
}
fn vslot_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VSLOT_CHECK"))
}
/// Verify stage 2 (new .so kernels, opt-in, bitwise by construction; NOTE-verify-stage2-bitwise.md):
/// `TALUS_DS_VFA=1` (A4): each verify row's attention core defers its FA (q roped into a per-row buffer, the gathered
/// K tail into per-row rows, as batched prefill does); one `talus_ds_fa_decode_b` launch (k_da_fa_tile_b +
/// k_da_fa_combine_b, the decode body; never the WMMA kernels) then runs every row with its own mask / n_kv / pb, and
/// one `rope_bp` ropes all rows back. Later rows' raw cells are in the ring by then, but each row's mask still has
/// them at their old positions (outside the window), as at plain decode.
/// `TALUS_DS_VHC=1` (A8): the mHC ops of all rows (hc_mixes, hc_pre, hc_post, hc_final) as one launch per op over
/// per-row pointers (`talus_ds_*_v`, the decode kernels' bodies); the pre-norm rms then goes multi-row as VBATCH.
/// `TALUS_DS_VK_CHECK=1`: after every batched call re-run the per-row kernels into shadow buffers and compare bytes
/// (counted as stage-2 check mismatches; slow, for the unit check on real inputs).
/// VFA / VHC default ON (since 2.0, after the bitwise gates): unset = on, `=0` =
/// off; with a .so without the stage-2 entries (`DsLib.v` None) both stay off.
pub fn vfa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VFA").ok().as_deref()))
}
/// `TALUS_DS_VFA4=1` (verify rank 0, opt-in, default off): with VFA, the batched verify FA runs `talus_ds_fa_decode_b4` (heads-per-lane tile
/// kernel: one latent K row serves 4 heads per lane from LDS, every (head, key) chain and the per-tile softmax / P.V statements as the
/// tile kernel's, so row i stays bitwise talus_ds_fa_decode). Needs the entry in the .so; otherwise stays off.
pub fn vfa4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VFA4"))
}
/// `TALUS_DS_VFA5=1` (Phase A1; on by default in the edit / chat profiles since 2.0.1, `TALUS_DS_VFA5=0` turns it off): with VFA, the batched verify FA runs `talus_ds_fa_decode_b5` (16 heads a
/// block, half the LDS, register prefetch; every statement and order as b4, so row i stays bitwise talus_ds_fa_decode;
/// a bench check). Wins over VFA4. Needs the entry in the .so; otherwise b4 / b as before.
pub fn vfa5_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VFA5"))
}
/// Phase A1: b5 FA launches (reported on the vrow line's tail as `VFA5 <launches>`).
pub static VFA5_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `TALUS_DS_VENGKV=1` (opt-in, default off; needs VENG): an Engram layer's kv projection runs once for all verify rows
/// (q8 + one multi-column talus_ds_dense_mmvq over the R rows' staged Engram rows) instead of one single-column GEMV per
/// row; each column is the per-row GEMV's arithmetic (as VBATCH's mat-vecs). Rows whose Engram plan is empty or short
/// keep the per-row path for that layer. With VK_CHECK every row is re-run through the per-row GEMV and compared.
pub fn vengkv_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VENGKV"))
}
/// `TALUS_DS_VCHAIN=1` (verify rank 1a, opt-in, default off; needs VFA): the pure per-row ops of each verify layer run once
/// for all R rows: q rope (rope_b, row i at t0 + i, into the VFA q rows), kv rms (multi-row rms_mul) and rope, the raw-ring
/// f16 write (one launch per contiguous ring run, split at the wrap), and the compressor kv / gate and indexer q_b / weight
/// BF16 mat-vecs (bf16_mm, bitwise bf16_mv per row) whose rows the per-row core then takes as `pre` (as prefill's PF_BFB).
/// Compressor pooling, its ring writes, the indexer scoring / top-k / gather and every snapshot stay per row, unchanged
/// (the raw-ring snapshot is taken before the layer loop). With VK_CHECK each op is re-run per row and compared.
pub fn vchain_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VCHAIN"))
}
/// `TALUS_DS_VPIN=1` (verify rank 3, opt-in, default off; needs VSLOT + RES_OVL): a verify group's newly loaded misses
/// are read IN PLACE from the pinned staging buffers (their device pointers; unified memory on Strix Halo) by the
/// per-position recompute, while their copies / repacks into the cache slots run on a side stream (after everything
/// already queued, so they never race a kernel reading a victim slot). The slots therefore hold the same experts as
/// today afterwards (xcache / RES_PF behaviour unchanged); the main stream waits for the copies once, at the end of the
/// verify, and the host waits before the staging buffers are refilled. Same bytes and the same kernel arithmetic per
/// position (IQ1_S down from the plain layout runs variant 4, which variant 5 on R4 is bitwise), so bitwise.
/// `TALUS_DS_VPIN_CHECK=1`: every in-place position is recomputed from its slot after the copies and byte-compared
/// (a VALUE check: it drains the side stream per group, so it gives no ordering evidence).
/// `TALUS_DS_VPIN_SLOTCHECK=1`: an ORDERING check that adds no wait inside the verify: the staged bytes of every slot
/// loaded in the verify are kept on the host (repacked on the host where the slot is R4), and after the end-of-verify
/// settle each slot is read back and compared.
/// Either check's mismatches fail the run (`vpin_fail_line`). VPIN engages only with VSLOT + RES_OVL (a one-line
/// warning otherwise); the vrow line prints the effective state.
pub fn vpin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VPIN"))
}
fn vpin_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VPIN_CHECK"))
}
fn vpin_slotcheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VPIN_SLOTCHECK"))
}
/// VPIN engaged (a VerDec built its side stream and device pointers), for the vrow line.
static VPIN_EFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One stderr line when a VUNION shadow compare found a mismatch (the CLI then exits nonzero), else None.
pub fn vunion_fail_line() -> Option<String> {
    let n = VROW_N[29].load(std::sync::atomic::Ordering::Relaxed);
    (n > 0).then(|| format!("ds41 VUNION CHECK FAIL: {n} union shadow mismatches (VK_CHECK)"))
}

/// One stderr line when a VPIN check found a mismatch (the CLI then exits nonzero), else None.
pub fn vpin_fail_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let (a, b) = (VROW_N[19].load(Relaxed), VROW_N[23].load(Relaxed));
    (a + b > 0).then(|| {
        format!("ds41 VPIN CHECK FAIL: {a} in-place position mismatches (VPIN_CHECK), {b} slot mismatches (VPIN_SLOTCHECK)")
    })
}

/// VPIN state: the copy stream, the "everything queued so far" event it waits on, its done event, the staging
/// buffers' device pointers (gate, up, down) and whether copies may still be running.
pub(super) struct VPin {
    cs: hip_sys::hipStream_t,
    pre: Event,
    done: Event,
    dptr: [*mut c_void; 3],
    pending: std::cell::Cell<bool>,
    /// VPIN_SLOTCHECK: (slot device pointer, expected bytes) of every slot loaded in this verify
    slog: std::cell::RefCell<Vec<(*mut c_void, Vec<u8>)>>,
}

impl Drop for VPin {
    fn drop(&mut self) {
        // SAFETY: own stream; drained before destroying.
        unsafe {
            let _ = hip_sys::hipStreamSynchronize(self.cs);
            let _ = hip_sys::hipStreamDestroy(self.cs);
        }
    }
}

impl Ds41Engine {
    /// VPIN state for a new VerDec, or None (with one warning when VPIN was asked but cannot engage: it needs VSLOT +
    /// RES_OVL, and device pointers for the pinned staging buffers). The stream is owned by VPin from creation on, so a
    /// failure part-way destroys it.
    fn vpin_new(&self) -> Option<VPin> {
        static WARN: std::sync::Once = std::sync::Once::new();
        let warn = |why: &str| {
            let why = why.to_string();
            WARN.call_once(|| eprintln!("ds41: warning: TALUS_DS_VPIN=1 {why}; VPIN off"));
        };
        if !vpin_on() {
            return None;
        }
        if self.ovl.is_none() || !vslot_on() {
            warn("needs VSLOT + RES_OVL (TALUS_DS_RES=expert, RES_PF <= 1)");
            return None;
        }
        let (Ok(pre), Ok(done)) = (Event::new(), Event::new()) else {
            warn("could not create its events");
            return None;
        };
        let mut cs: hip_sys::hipStream_t = std::ptr::null_mut();
        // SAFETY: out pointer valid.
        if ckh(
            unsafe { hip_sys::hipStreamCreateWithFlags(&mut cs, hip_sys::hipStreamNonBlocking) },
            "hipStreamCreateWithFlags",
        )
        .is_err()
        {
            warn("could not create its copy stream");
            return None;
        }
        let mut v = VPin {
            cs,
            pre,
            done,
            dptr: [std::ptr::null_mut(); 3],
            pending: std::cell::Cell::new(false),
            slog: std::cell::RefCell::new(Vec::new()),
        };
        for (j, h) in self.st_host.iter().enumerate() {
            // SAFETY: h is a live hipHostMalloc allocation (as ds41_pin_probe).
            let e = unsafe { hip_sys::hipHostGetDevicePointer(&mut v.dptr[j], h.p, 0) };
            if ckh(e, "hipHostGetDevicePointer").is_err() || v.dptr[j].is_null() {
                warn("has no device pointer for the pinned staging buffers");
                return None;
            }
        }
        VPIN_EFF.store(true, std::sync::atomic::Ordering::Relaxed);
        Some(v)
    }

    /// VPIN_SLOTCHECK: remember the bytes each slot of `load` must hold once its side-stream copy lands (the staging
    /// buffer as just read, repacked on the host where the slot is R4).
    fn vpin_log(&self, v: &VPin, il: usize, load: &[(i32, usize)]) {
        let Experts::Hybrid { dev, .. } = &self.layers[il].exp else {
            return;
        };
        let mut lg = v.slog.borrow_mut();
        for (m, &(_, p)) in load.iter().enumerate() {
            for (j, d) in dev.iter().enumerate() {
                let eb = d.expert_bytes;
                // SAFETY: st_host[j] holds load.len() experts of eb bytes, read by the host before this call.
                let src = unsafe {
                    std::slice::from_raw_parts(self.st_host[j].p.cast::<u8>().add(m * eb), eb)
                };
                let want = if d.layout == ExpLayout::R4 {
                    super::super::upload::repack_r4_host(src, eb, 1, d.n_out, d.n_in)
                } else {
                    src.to_vec()
                };
                lg.push((unsafe { d.ptr.cast::<u8>().add(p * eb) }.cast(), want));
            }
        }
    }
}

fn stream_wait(s: hip_sys::hipStream_t, e: &Event) -> Result<()> {
    // SAFETY: live stream and event.
    ckh(
        unsafe { hip_sys::hipStreamWaitEvent(s, e.0, 0) },
        "hipStreamWaitEvent",
    )
}

/// `TALUS_DS_VUNION=1` (verify rank 2, opt-in, default off; needs the .so entry): a verify call's routed experts over
/// more than one position (the VSLOT device pass, the VSPLIT / plain group calls) run `talus_ds_mmvq_ids_u`: grouped by
/// distinct slot on the device, each expert's rows read once for up to 8 positions, the per-position arithmetic of the
/// shipped variants 0 / 4 (bench: 0 mismatches). Down on the R4 layout (IQ1_S, variant 5) and single-position
/// recomputes keep the shipped call; so do types the union kernel lacks (it takes IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S) and
/// calls over 64 positions, counted as unsupported fallbacks. With VK_CHECK every union call is re-run with the shipped
/// kernel into a shadow and byte-compared on its own counters; a mismatch fails the run (`vunion_fail_line`).
/// EXACTNESS depends on the compiler's FP contraction choice for mimo_kernels.cu (left to the backend, as for the
/// shipped kernels): it holds in .so aa642cce by ISA (the union kernel's dot sequence equals variants 0 / 4), so every
/// rebuild of the .so needs the VK_CHECK arm (or an ISA FP-sequence check) as a gate.
fn wide_union_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(crate::ds41::ffi::wide_union_requested)
}

static CHECK_BEFORE_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CHECK_AFTER_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MASKED_VSLOT_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MERGED_R24_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WIDE_UNION_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn wide_union_reuse_on() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| flag1("TALUS_DS_VUNION96_REUSE"))
}

fn wide_union_check() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| flag1("TALUS_DS_VUNION96_CHECK"))
}

pub fn vunion_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VUNION"))
}
pub fn vhc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_default_on(std::env::var("TALUS_DS_VHC").ok().as_deref()))
}
fn vk_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_VK_CHECK"))
}
/// [hybrid layer calls with VOVL, with VSLOT, VSLOT positions recomputed, check mismatches, VBATCH rms launches,
/// VENG verifies, VMISS copies merged, VFA batched FA launches, VHC batched mHC launches, VK_CHECK calls compared,
/// VK_CHECK mismatches]
/// [11] talus_ds_fa_decode_b4 launches, [12] VFA4 requested but the .so lacks the entry (fell back to talus_ds_fa_decode_b)
/// [13] VENGKV batched Engram kv launches, [14] VCHAIN batched layer chains, [15] VCHAIN ring-write launches,
/// [16] VPIN groups staged with side-stream copies, [17] VPIN positions read in place, [18] VPIN_CHECK positions
/// compared, [19] VPIN_CHECK mismatches, [20] / [21] of [17] / [18] the IQ1_S down on R4 slots (in place: plain
/// variant 4 vs the slot's variant 5), [22] VPIN_SLOTCHECK slots compared, [23] VPIN_SLOTCHECK mismatches,
/// [24] VUNION union launches, [25] VUNION down calls kept shipped (R4 layout), [26] VUNION requested but the .so lacks it,
/// [27] VUNION calls kept shipped (type not in the union kernel, over 64 positions, or the entry refused), [28] VUNION
/// shadow compares (VK_CHECK), [29] VUNION shadow mismatches, [30] VUNION down launches (of [24])
pub(super) static VROW_N: [std::sync::atomic::AtomicU64; 31] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 31];
/// One stderr line: the stage-1 counters (None when all flags are off).
pub fn vrow_line() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let n: Vec<u64> = VROW_N.iter().map(|a| a.load(Relaxed)).collect();
    let reused = WIDE_UNION_REUSED.load(Relaxed);
    let table_reuse = if wide_union_reuse_on() {
        format!(", {reused} u96 tables reused")
    } else {
        String::new()
    };
    let slot_check_note = if vslot_check() {
        format!(
            ", {} VSLOT initial map mismatches, {} VSLOT after staging mismatches",
            CHECK_BEFORE_STAGE.load(Relaxed),
            CHECK_AFTER_STAGE.load(Relaxed)
        )
    } else {
        String::new()
    };
    let masked = MASKED_VSLOT_LAYERS.load(Relaxed);
    let masked_note = if masked > 0 {
        format!(", {masked} masked VSLOT layers")
    } else {
        String::new()
    };
    let merged = MERGED_R24_CALLS.load(Relaxed);
    let merged_note = if merged > 0 {
        format!(", {merged} u144 gate/up launches")
    } else {
        String::new()
    };
    let split = if vids_split_on() {
        format!(", {} split expert launches", VIDS_SPLIT_N.load(Relaxed))
    } else {
        String::new()
    };
    (vids_split_on() || vovl_on() || vbatch_on() || veng_on() || vmiss_on() || vfa_on() || vhc_on()).then(|| {
        format!(
            "ds41 vrow: VOVL {} VSLOT {} VBATCH {} VENG {} VMISS {} VFA {} VFA4 {} VHC {} | {} hybrid-layer calls overlapped, {} slot-mapped on the device, {} positions recomputed, {} check mismatches, {} multi-row rms launches, {} verifies with Engram prefetch, {} staging copies merged away, {} batched FA launches, {} batched mHC launches, {} stage-2 calls checked, {} stage-2 check mismatches, {} b4 FA launches, {} b4 fallbacks (entry missing), VENGKV {} {} batched Engram kv launches, VCHAIN {} {} batched layer chains {} ring-write launches, VPIN {} {} side-stream groups {} in-place positions, {} vpin checked {} vpin mismatches, {} iq1s-down in-place {} iq1s-down checked, {} vpin slots checked {} vpin slot mismatches, VUNION {} {} union launches {} r4 down shipped {} union fallbacks (entry missing) {} unsupported kept shipped {} down launches, {} union checked {} union mismatches{split}{table_reuse}{merged_note}{masked_note}{slot_check_note} | VFA5 {} {} b5 FA launches",
            u8::from(vovl_on()), u8::from(vslot_on()), u8::from(vbatch_on()), u8::from(veng_on()), u8::from(vmiss_on()), u8::from(vfa_on()), u8::from(vfa4_on() && vfa_on()), u8::from(vhc_on()), n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], n[10], n[11], n[12], u8::from(vengkv_on()), n[13], u8::from(vchain_on() && vfa_on()), n[14], n[15], u8::from(VPIN_EFF.load(std::sync::atomic::Ordering::Relaxed)), n[16], n[17], n[18], n[19], n[20], n[21], n[22], n[23], u8::from(vunion_on() || wide_union_enabled()), n[24], n[25], n[26], n[27], n[30], n[28], n[29], u8::from(vfa5_on() && vfa_on()), VFA5_N.load(std::sync::atomic::Ordering::Relaxed)
        )
    })
}

/// `TALUS_DS_VERIFY_DEC` (default on, `=0` kill switch): PLD drafts verified through `verify_dec` (no prefill chunk
/// needed). Bitwise with plain decode.
pub fn verify_dec_on() -> bool {
    std::env::var("TALUS_DS_VERIFY_DEC").map_or(true, |v| v.trim() != "0")
}

/// `TALUS_DS_CLUSTER_VERIFY=1` (opt-in, both stages): `verify_dec` / `verify_keep` on a Mode 2 cluster. The head runs its
/// layers over the rows, the worker the rest (each keeps its own rollback copies), the head the output rows. Bitwise with the
/// cluster's plain decode. DSpark there needs `TALUS_DS_CLUSTER_DSPARK=1` too.
pub fn cluster_verify_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| flag1("TALUS_DS_CLUSTER_VERIFY"))
}

/// `TALUS_DS_VERIFY_DEC=1` set explicitly (unsupported engines then fail instead of falling back).
pub fn verify_dec_asked() -> bool {
    std::env::var("TALUS_DS_VERIFY_DEC").is_ok_and(|v| v.trim() == "1")
}

/// Per-layer rollback copies.
struct VLayer {
    /// the R raw cells the verify writes, as they were before it
    kc: Dev,
    /// comp layers: the compressed slots the verify may write (before it), and the rings before row 0 and after each
    /// row but the last ([R][ring_k | ring_g])
    c: Option<(Dev, Dev)>,
}

pub(super) struct VerDec {
    rmax: usize,
    a: Vec<Dev>,
    b: Vec<Dev>,
    amix: Vec<[Dev; 4]>,
    fmix: Vec<[Dev; 4]>,
    hpre: Dev,
    xn: Dev,
    qa: Dev,
    qr: Dev,
    kvr: Dev,
    qb: Dev,
    der: Dev,
    wo: Dev,
    ao: Dev,
    xq: Dev,
    /// per-row raw + gathered masks [R][mrow] f16 (contiguous for VFA)
    mask: Dev,
    mrow: usize,
    /// VFA: roped q [R][nh lat], gathered K tails [R][topk][lat] f16, FA out [R][nh lat], FA scratch [R][scr]
    vfa_q: Dev,
    vfa_k: Dev,
    vfa_o: Dev,
    vfa_s: Dev,
    /// VHC: the mix rms scratch [R][hc n]; VK_CHECK: shadow outputs
    vhc_xn: Dev,
    vk_sh: Dev,
    /// VENGKV: [rmax][Engram rows x head_dim] staged rows, [rmax][(hc + 1) n] kv
    erb: Dev,
    ekvb: Dev,
    /// VCHAIN: kv rms rows [R][lat], kv roped rows [R][lat], compressor kv / gate rows [R][lat], indexer q_b rows
    /// [R][idx_heads idx_dim] and weights [R][idx_heads]
    ch_kvn: Dev,
    ch_kvo: Dev,
    ch_ck: Dev,
    ch_cg: Dev,
    ch_iqr: Dev,
    ch_iw: Dev,
    /// VUNION: device scratch (64 + 64 x 8 i32) and, with VK_CHECK, shadow outputs [R k][max(ff, n)] x 2
    uscr: Dev,
    ush: Dev,
    /// VPIN: copy stream + events (None when off or without RES_OVL), per-position staging indices [R][k] and their
    /// pinned upload copy
    vpin: Option<VPin>,
    pids: Dev,
    pin_pid: Pinned,
    /// compressed-row masks, one block per compress ratio: (ratio, [R][row] f16, row halfs); row i at i * row
    /// (contiguous so the batched indexer (VIDX) can address every row from one base + per-row offsets)
    cblk: Vec<(usize, Dev, usize)>,
    /// TALUS_DS_VIDX: the rows' roped indexer q [R][idx_heads idx_dim], weights [R][idx_heads], scores [R][row]
    iq: Dev,
    iw: Dev,
    isc: Dev,
    /// VOVL / VSLOT: pinned router ids and slot ids [R][k], the router-done event, a per-row hc_pre buffer (VBATCH),
    /// and (VSLOT) per hybrid layer the device slot map + its pinned upload copy, a zeroed no-miss site block
    pin_ids: Pinned,
    pin_sid: Pinned,
    pin_hid: Pinned,
    vev: Event,
    hpre_r: Dev,
    vtab: Vec<Option<(Dev, Pinned)>>,
    vsite: Option<(Dev, crate::xsgpu::XsLib)>,
    /// VENG: per (Engram layer, row) a pinned host copy of the row's Engram rows and its device staging
    veng: Vec<(Pinned, Dev)>,
    lg: Dev,
    ids: Dev,
    wt: Dev,
    hids: Dev,
    yg: Dev,
    yu: Dev,
    hh: Dev,
    hq: Dev,
    yd: Dev,
    shg: Dev,
    shu: Dev,
    shh: Dev,
    shq: Dev,
    sho: Dev,
    mo: Dev,
    fo: Dev,
    hco: Dev,
    rn: Dev,
    logits: Dev,
    lay: Vec<VLayer>,
    /// the open verify: (first position, rows, cell_pos before it of each row's cell)
    open: Option<(usize, usize, Vec<i64>)>,
    /// R -> (calls, wall s)
    pub(super) t: [(u64, f64); VERIFY_MAX_ROWS + 1],
}

fn q8b(n_in: usize, ncols: usize) -> usize {
    n_in / 32 * 36 * ncols
}

/// The raw-ring rows of positions t0..t0 + r as contiguous (first row, count, index of the first in 0..r) runs.
fn ring_runs(t0: usize, r: usize) -> Vec<(usize, usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < r {
        let c0 = (t0 + i) % NRAW;
        let n = (NRAW - c0).min(r - i);
        v.push((c0, n, i));
        i += n;
    }
    v
}

impl Ds41Engine {
    fn vd_alloc(&mut self) -> Result<()> {
        if self.vd.is_some() {
            return Ok(());
        }
        let hp = &self.hp;
        let r = verify_rows();
        let (n, hc, k, ff) = (hp.n_embd, hp.hc_mult, hp.n_expert_used, hp.n_ff_exp);
        let (lat, nh) = (hp.head_dim, hp.n_head);
        let qb = nh * lat;
        let n_sh = hp.n_expert_shared.max(1) * ff;
        let mixes = || -> Result<[Dev; 4]> {
            Ok([
                Dev::new(hp.hc_mix() * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * hc * 4)?,
            ])
        };
        let mut lay = Vec::new();
        for (_, l) in self.layers.iter() {
            lay.push(VLayer {
                kc: Dev::new(r * lat * 2)?,
                c: match &l.comp {
                    Some(c) => Some((
                        Dev::new((r + 1) * (lat + hp.idx_dim) * 2)?,
                        Dev::new(r * (c.ring_k.bytes + c.ring_g.bytes))?,
                    )),
                    None => None,
                },
            });
        }
        let topk = hp.idx_topk;
        let mut v = VerDec {
            rmax: r,
            a: (0..r)
                .map(|_| Dev::new(hc * n * 4))
                .collect::<Result<_>>()?,
            b: (0..r)
                .map(|_| Dev::new(hc * n * 4))
                .collect::<Result<_>>()?,
            amix: (0..r).map(|_| mixes()).collect::<Result<_>>()?,
            fmix: (0..r).map(|_| mixes()).collect::<Result<_>>()?,
            hpre: Dev::new(n * 4)?,
            xn: Dev::new(r * n * 4)?,
            qa: Dev::new(r * hp.q_lora * 4)?,
            qr: Dev::new(r * hp.q_lora * 4)?,
            kvr: Dev::new(r * lat * 4)?,
            qb: Dev::new(r * qb * 4)?,
            der: Dev::new(r * qb * 4)?,
            wo: Dev::new(r * hp.o_groups * hp.o_lora * 4)?,
            ao: Dev::new(r * n * 4)?,
            xq: Dev::new(q8b(qb.max(n).max(hp.o_groups * hp.o_lora), r))?,
            mask: Dev::new(r * self.mask.bytes)?,
            mrow: self.mask.bytes,
            vfa_q: Dev::new(if vfa_on() { r * qb * 4 } else { 0 })?,
            vfa_k: Dev::new(if vfa_on() {
                r * hp.idx_topk * lat * 2
            } else {
                0
            })?,
            vfa_o: Dev::new(if vfa_on() { r * qb * 4 } else { 0 })?,
            vfa_s: Dev::new(if vfa_on() { r * self.scr.bytes } else { 0 })?,
            vhc_xn: Dev::new(if vhc_on() { r * hc * n * 4 } else { 0 })?,
            erb: Dev::new(if vengkv_on() { r * self.erows.bytes } else { 0 })?,
            ekvb: Dev::new(if vengkv_on() { r * (hc + 1) * n * 4 } else { 0 })?,
            ch_kvn: Dev::new(if vchain_on() { r * lat * 4 } else { 0 })?,
            ch_kvo: Dev::new(if vchain_on() { r * lat * 4 } else { 0 })?,
            ch_ck: Dev::new(if vchain_on() { r * lat * 4 } else { 0 })?,
            ch_cg: Dev::new(if vchain_on() { r * lat * 4 } else { 0 })?,
            ch_iqr: Dev::new(if vchain_on() {
                r * hp.idx_heads * hp.idx_dim * 4
            } else {
                0
            })?,
            ch_iw: Dev::new(if vchain_on() { r * hp.idx_heads * 4 } else { 0 })?,
            uscr: Dev::new(if self.lib.mmvq_ids_u144.is_some() {
                144 * 9 * 4
            } else if wide_union_enabled() {
                96 * 9 * 4
            } else if vunion_on() {
                64 * 9 * 4
            } else {
                0
            })?,
            ush: Dev::new(
                if (wide_union_enabled() && wide_union_check()) || (vunion_on() && vk_check()) {
                    2 * r * k * ff.max(n) * 4
                } else {
                    0
                },
            )?,
            vpin: self.vpin_new(),
            pids: Dev::new(if vpin_on() { r * k * 4 } else { 0 })?,
            pin_pid: Pinned::new(if vpin_on() { r * k * 4 } else { 0 })?,
            vk_sh: Dev::new(if vk_check() {
                2 * (qb
                    .max(hc * n)
                    .max(hp.hc_mix() + 2 * hc + hc * hc)
                    .max(hp.idx_heads * hp.idx_dim))
                    * 4
            } else {
                0
            })?,
            cblk: self
                .cmask
                .iter()
                .map(|(q, d)| Ok((*q, Dev::new(r * d.bytes)?, d.bytes / 2)))
                .collect::<Result<_>>()?,
            iq: Dev::new(r * hp.idx_heads * hp.idx_dim * 4)?,
            iw: Dev::new(r * hp.idx_heads * 4)?,
            isc: Dev::new(
                r * self
                    .cmask
                    .iter()
                    .map(|(_, d)| d.bytes / 2)
                    .max()
                    .unwrap_or(1)
                    * 4,
            )?,
            pin_ids: Pinned::new(r * k * 4)?,
            pin_sid: Pinned::new(r * k * 4)?,
            pin_hid: Pinned::new(r * k * 4)?,
            vev: Event::new()?,
            hpre_r: Dev::new(r * n * 4)?,
            vtab: (0..self.layers.v.len()).map(|_| None).collect(),
            vsite: None,
            veng: Vec::new(),
            lg: Dev::new(r * hp.n_expert * 4)?,
            ids: Dev::new(r * k * 4)?,
            wt: Dev::new(r * k * 4)?,
            hids: Dev::new(r * k * 4)?,
            yg: Dev::new(r * k * ff * 4)?,
            yu: Dev::new(r * k * ff * 4)?,
            hh: Dev::new(r * k * ff * 4)?,
            hq: Dev::new(q8b(ff, r * k))?,
            yd: Dev::new(r * k * n * 4)?,
            shg: Dev::new(r * n_sh * 4)?,
            shu: Dev::new(r * n_sh * 4)?,
            shh: Dev::new(r * n_sh * 4)?,
            shq: Dev::new(q8b(n_sh, r))?,
            sho: Dev::new(r * n * 4)?,
            mo: Dev::new(r * n * 4)?,
            fo: Dev::new(r * n * 4)?,
            hco: Dev::new(r * n * 4)?,
            rn: Dev::new(r * n * 4)?,
            logits: Dev::new(r * self.output.n_out * 4)?,
            lay,
            open: None,
            t: [(0, 0.0); VERIFY_MAX_ROWS + 1],
        };
        v.rmax = r;
        if vslot_on() {
            // VSLOT: per hybrid layer a device slot map + pinned upload copy; a zeroed no-miss xstore site for remap2
            let ne = hp.n_expert;
            for (li, (_, l)) in self.layers.iter().enumerate() {
                if matches!(l.exp, Experts::Hybrid { .. }) {
                    v.vtab[li] = Some((Dev::new(ne * 4)?, Pinned::new(ne * 4)?));
                }
            }
            let xl = crate::xsgpu::XsLib::load(self.opts.kernels.as_deref())
                .map_err(|e| bad(format!("VSLOT: {e}")))?;
            let mut lay = [0i64; 4];
            // SAFETY: out4 = 4 i64.
            if unsafe { (xl.layout)(lay.as_mut_ptr()) } != 0 {
                return Err(bad("VSLOT: talus_xs_layout failed".into()));
            }
            let bytes = (lay[1] + lay[2]) as usize;
            let blk = Dev::new(bytes)?;
            let z = vec![0u8; bytes];
            h2d(blk.p, z.as_ptr().cast(), bytes)?;
            v.vsite = Some((blk, xl));
        }
        if veng_on() {
            let ne = self
                .layers
                .iter()
                .filter(|(_, l)| l.engram.is_some())
                .count();
            for _ in 0..ne * r {
                v.veng
                    .push((Pinned::new(self.erow.bytes)?, Dev::new(self.erow.bytes)?));
            }
        }
        // one indexer selection per row (the decode buffers hold one per prefill-chunk token)
        for l in self.layers.v.iter_mut() {
            if let Some(x) = l.idx.as_mut() {
                if x.sel.bytes < topk * 4 * r {
                    x.sel = Dev::new(topk * 4 * r)?;
                }
            }
        }
        self.vd = Some(Box::new(v));
        Ok(())
    }

    fn vd_check(&self, r: usize) -> Result<()> {
        let why = if r == 0 || r > verify_rows() {
            Some(format!("{r} rows (1..={})", verify_rows()))
        } else if r > VERIFY_STABLE_MAX_ROWS
            && (self.opts.cluster.is_some() || self.lib.mmvq_ids_u96.is_none())
        {
            Some("the wide verifier without the u96 union kernel".into())
        } else if self.pos + r > self.opts.max_ctx {
            Some(format!("context full ({})", self.opts.max_ctx))
        } else {
            self.vd_unsupported()
        };
        match why {
            Some(w) => Err(bad(format!("verify_dec: not with {w}"))),
            None => Ok(()),
        }
    }

    /// Why this engine cannot run `verify_dec` at all (None: it can).
    pub fn vd_unsupported(&self) -> Option<String> {
        if self.opts.fa_dense {
            Some("the dense raw layout".into())
        } else if let Some(w) = self.vd_cluster_why() {
            Some(w.into())
        } else if self.store.is_some() {
            Some("the expert store".into())
        } else if self.res_pred.is_some() {
            Some("TALUS_DS_RES_PF=2".into())
        } else if self.picks.is_some() || self.ids_trace.is_some() || self.mtp_trace.is_some() {
            Some("TALUS_DS_PICKS / IDS_TRACE / MTP_TRACE".into())
        } else if self
            .layers
            .iter()
            .any(|(_, l)| matches!(l.exp, Experts::Staged { .. }))
        {
            Some("streamed expert layers (use TALUS_DS_RES=expert)".into())
        } else if self.swa_guard() {
            Some("a window wider than the raw ring".into())
        } else {
            None
        }
    }

    /// Why this cluster stage cannot take part in `verify_dec` (None: it can, or it is no cluster stage).
    fn vd_cluster_why(&self) -> Option<&'static str> {
        if self.opts.cluster.is_none() {
            None
        } else if !cluster_verify_on() {
            Some("a cluster")
        } else if self.dsp.is_some() && !self.head.as_ref().is_some_and(|h| h.dspark) {
            Some("DSpark on a cluster without TALUS_DS_CLUSTER_DSPARK=1 on both stages")
        } else if self.head.as_ref().is_some_and(|h| !h.verify) {
            Some("a worker without TALUS_DS_CLUSTER_VERIFY=1")
        } else {
            None
        }
    }

    /// The rows' raw cells stay distinct and outside each other's window wrap (NRAW >= swa + rows).
    fn swa_guard(&self) -> bool {
        self.hp.swa + verify_rows() > NRAW
    }

    fn mvn(&self, d: &Dense, xq: *const c_void, y: *mut f32, r: usize) -> Result<()> {
        // q8_1 column = n_in / 32 blocks of 36 bytes; launches of at most VERIFY_KERNEL_COLS columns
        let xcol = d.n_in / 32 * 36;
        let mut c0 = 0;
        while c0 < r {
            let nc = (r - c0).min(VERIFY_KERNEL_COLS);
            // SAFETY: weight [n_out] rows, x r q8_1 columns, y [r][n_out]; columns c0..c0 + nc.
            ck(
                unsafe {
                    (self.lib.ds.dense_mmvq)(
                        d.ty,
                        d.w.p,
                        xq.cast::<u8>().add(c0 * xcol).cast(),
                        y.add(c0 * d.n_out),
                        d.n_in as c_int,
                        d.n_out as c_int,
                        nc as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_dense_mmvq",
            )?;
            c0 += nc;
        }
        Ok(())
    }

    fn rmsn(&self, x: *const f32, w: &Dev, y: *mut f32, n: usize, rows: usize) -> Result<()> {
        // SAFETY: [rows][n] floats each.
        ck(
            unsafe {
                (self.lib.ds.rms_mul)(
                    x,
                    w.f(),
                    y,
                    rows as c_int,
                    n as c_int,
                    self.hp.rms_eps,
                    self.s as _,
                )
            },
            "talus_ds_rms_mul",
        )
    }

    /// Runs `toks` at positions pos..pos + R through the decode path; returns each row's logits. The engine is left as
    /// after R `decode` calls; `verify_keep` drops trailing rows.
    pub fn verify_dec(&mut self, toks: &[u32]) -> Result<Vec<Vec<f32>>> {
        let r = toks.len();
        self.vd_check(r)?;
        self.vd_alloc()?;
        let tw = Instant::now();
        let t0 = self.pos;
        let hp = &self.hp;
        let (n, hc, k) = (hp.n_embd, hp.hc_mult, hp.n_expert_used);
        let (lat, nh, ql) = (hp.head_dim, hp.n_head, hp.q_lora);
        let cs = lat + hp.idx_dim;
        let topk = hp.idx_topk;
        let vd = self.vd.take().unwrap();
        self.in_verify = true;
        if verify_res_trace_on() {
            eprintln!("ds41 vres: begin {t0} {r}");
        }
        let res = self.verify_rows(&vd, toks, t0, n, hc, k, lat, nh, ql, cs, topk, None);
        let st = self.vpin_settle(&vd, res.is_err());
        let res = res.and_then(|x| st.map(|_| x));
        self.in_verify = false;
        self.vd = Some(vd);
        let (logits, old) = res?;
        let v = self.vd.as_mut().unwrap();
        v.open = Some((t0, r, old));
        v.t[r].0 += 1;
        v.t[r].1 += tw.elapsed().as_secs_f64();
        Ok(logits)
    }

    /// Worker stage of a cluster verify: the rows' states `st` ([R] x ([hc][n] stream + [hc] FFN pre-mix), as the head
    /// left them) through the owned layers, in place. Leaves the verify open for `verify_keep`.
    pub(super) fn verify_stage(&mut self, toks: &[u32], st: &mut [f32]) -> Result<()> {
        let r = toks.len();
        self.vd_check(r)?;
        let (n, hc, k) = (self.hp.n_embd, self.hp.hc_mult, self.hp.n_expert_used);
        if st.len() != r * (hc * n + hc) {
            return Err(bad(format!(
                "verify stage: state of {} floats for {r} rows",
                st.len()
            )));
        }
        self.vd_alloc()?;
        let t0 = self.pos;
        let hp = &self.hp;
        let (lat, nh, ql) = (hp.head_dim, hp.n_head, hp.q_lora);
        let (cs, topk) = (lat + hp.idx_dim, hp.idx_topk);
        let vd = self.vd.take().unwrap();
        self.in_verify = true;
        let res = self.verify_rows(&vd, toks, t0, n, hc, k, lat, nh, ql, cs, topk, Some(st));
        let sv = self.vpin_settle(&vd, res.is_err());
        let res = res.and_then(|x| sv.map(|_| x));
        self.in_verify = false;
        self.vd = Some(vd);
        let (_, old) = res?;
        self.vd.as_mut().unwrap().open = Some((t0, r, old));
        Ok(())
    }

    /// The rows' boundary state to (`up` false) or from (`up` true) the device: [hc][n] stream + [hc] FFN pre-mix per row.
    fn vd_state_xfer(&self, vd: &VerDec, r: usize, st: &mut [f32], up: bool) -> Result<()> {
        let (na, hc) = (self.hp.hc_mult * self.hp.n_embd, self.hp.hc_mult);
        sync(self.s)?;
        for (i, c) in st.chunks_exact_mut(na + hc).take(r).enumerate() {
            let (a, m) = c.split_at_mut(na);
            if up {
                h2d(vd.a[i].p, a.as_ptr().cast(), na * 4)?;
                h2d(vd.fmix[i][1].p, m.as_ptr().cast(), hc * 4)?;
            } else {
                d2h(a.as_mut_ptr().cast(), vd.a[i].p, na * 4)?;
                d2h(m.as_mut_ptr().cast(), vd.fmix[i][1].p, hc * 4)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// VK_CHECK: compare `bytes` at two device pointers (after a sync); count and report mismatches.
    fn vk_cmp(&self, a: *const c_void, b: *const c_void, bytes: usize, what: &str) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        sync(self.s)?;
        let mut x = vec![0u8; bytes];
        let mut y = vec![0u8; bytes];
        d2h(x.as_mut_ptr().cast(), a, bytes)?;
        d2h(y.as_mut_ptr().cast(), b, bytes)?;
        VROW_N[9].fetch_add(1, Relaxed);
        if x != y {
            let c = VROW_N[10].fetch_add(1, Relaxed);
            if c < 20 {
                let d = x.iter().zip(&y).position(|(p, q)| p != q).unwrap_or(0);
                eprintln!("ds41 VK_CHECK mismatch: {what} ({bytes} B, first at byte {d})");
            }
        }
        Ok(())
    }

    fn vlib(&self) -> Result<&crate::ds41::ffi::TdsV> {
        self.lib
            .v
            .as_ref()
            .ok_or_else(|| bad("VFA / VHC: libtalus_kernels.so without the stage-2 kernels".into()))
    }

    /// VHC: hc_mixes of every row in one launch (row t: x[t] -> m[t] = mix / pre / post / comb)
    fn hcv_mixes(
        &self,
        vd: &VerDec,
        x: &[*const f32],
        w: &[Dev; 3],
        m: &[[*mut f32; 4]],
    ) -> Result<()> {
        // The library's pointer-list mHC API accepts a maximum of sixteen rows per call.
        if x.len() > VERIFY_STABLE_MAX_ROWS {
            for (chunk, rows) in x.chunks(VERIFY_STABLE_MAX_ROWS).enumerate() {
                let start = chunk * VERIFY_STABLE_MAX_ROWS;
                let end = start + rows.len();
                self.hcv_mixes(vd, &x[start..end], w, &m[start..end])?;
            }
            return Ok(());
        }
        let hp = &self.hp;
        let t = x.len();
        let col = |j: usize| -> Vec<*mut f32> { m.iter().map(|q| q[j]).collect() };
        let (m0, m1, m2, m3) = (col(0), col(1), col(2), col(3));
        // SAFETY: t row pointers per array (t <= 16), the rows' [hc][n] inputs and mix outputs sized at alloc;
        // xn [t][hc n].
        ck(
            unsafe {
                (self.vlib()?.hc_mixes_v)(
                    x.as_ptr(),
                    w[0].f(),
                    w[2].f(),
                    w[1].f(),
                    hp.hc_mult as c_int,
                    hp.n_embd as c_int,
                    hp.rms_eps,
                    hp.hc_eps,
                    hp.hc_iters as c_int,
                    vd.vhc_xn.f(),
                    m0.as_ptr(),
                    m1.as_ptr(),
                    m2.as_ptr(),
                    m3.as_ptr(),
                    t as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_mixes_v",
        )?;
        VROW_N[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if vk_check() {
            let (hc, nm) = (hp.hc_mult, hp.hc_mix());
            let sh = vd.vk_sh.f();
            let o = [
                sh,
                sh.wrapping_add(nm),
                sh.wrapping_add(nm + hc),
                sh.wrapping_add(nm + 2 * hc),
            ];
            for (i, &xi) in x.iter().enumerate() {
                self.hc_mixes_p(xi, w, o)?;
                for (j, &b) in [nm, hc, hc, hc * hc].iter().enumerate() {
                    self.vk_cmp(o[j].cast(), m[i][j].cast(), b * 4, "hc_mixes_v")?;
                }
            }
        }
        Ok(())
    }

    /// VHC: hc_pre of every row in one launch (y[t] [n] = hc_pre(x[t], w[t]))
    fn hcv_pre(
        &self,
        vd: &VerDec,
        x: &[*const f32],
        w: &[*const f32],
        y: &[*mut f32],
    ) -> Result<()> {
        // The library's pointer-list mHC API accepts a maximum of sixteen rows per call.
        if x.len() > VERIFY_STABLE_MAX_ROWS {
            for (chunk, rows) in x.chunks(VERIFY_STABLE_MAX_ROWS).enumerate() {
                let start = chunk * VERIFY_STABLE_MAX_ROWS;
                let end = start + rows.len();
                self.hcv_pre(vd, &x[start..end], &w[start..end], &y[start..end])?;
            }
            return Ok(());
        }
        let hp = &self.hp;
        // SAFETY: t row pointers per array, [hc][n] inputs, [hc] weights, [n] outputs.
        ck(
            unsafe {
                (self.vlib()?.hc_pre_v)(
                    x.as_ptr(),
                    w.as_ptr(),
                    y.as_ptr(),
                    hp.hc_mult as c_int,
                    hp.n_embd as c_int,
                    x.len() as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_pre_v",
        )?;
        VROW_N[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if vk_check() {
            for i in 0..x.len() {
                self.hc_pre(x[i], w[i], vd.vk_sh.f())?;
                self.vk_cmp(vd.vk_sh.p, y[i].cast(), hp.n_embd * 4, "hc_pre_v")?;
            }
        }
        Ok(())
    }

    /// VHC: hc_post of every row in one launch (y[t] [hc][n]; y[t] never aliases res[t])
    fn hcv_post(
        &self,
        vd: &VerDec,
        x: &[*const f32],
        res: &[*const f32],
        post: &[*const f32],
        comb: &[*const f32],
        y: &[*mut f32],
    ) -> Result<()> {
        // The library's pointer-list mHC API accepts a maximum of sixteen rows per call.
        if x.len() > VERIFY_STABLE_MAX_ROWS {
            for (chunk, rows) in x.chunks(VERIFY_STABLE_MAX_ROWS).enumerate() {
                let start = chunk * VERIFY_STABLE_MAX_ROWS;
                let end = start + rows.len();
                self.hcv_post(
                    vd,
                    &x[start..end],
                    &res[start..end],
                    &post[start..end],
                    &comb[start..end],
                    &y[start..end],
                )?;
            }
            return Ok(());
        }
        let hp = &self.hp;
        // SAFETY: t row pointers per array; y[t] and res[t] are different row buffers (ping-pong a / b).
        ck(
            unsafe {
                (self.vlib()?.hc_post_v)(
                    x.as_ptr(),
                    res.as_ptr(),
                    post.as_ptr(),
                    comb.as_ptr(),
                    y.as_ptr(),
                    hp.hc_mult as c_int,
                    hp.n_embd as c_int,
                    x.len() as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_post_v",
        )?;
        VROW_N[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if vk_check() {
            for i in 0..x.len() {
                self.hc_post_p(x[i], res[i], post[i], comb[i], vd.vk_sh.f())?;
                self.vk_cmp(
                    vd.vk_sh.p,
                    y[i].cast(),
                    hp.hc_mult * hp.n_embd * 4,
                    "hc_post_v",
                )?;
            }
        }
        Ok(())
    }

    /// VHC: the final hc collapse of every row in one launch (y[t] [n])
    fn hcv_final(
        &self,
        vd: &VerDec,
        x: &[*const f32],
        w: &[*const f32],
        y: &[*mut f32],
    ) -> Result<()> {
        // The library's pointer-list mHC API accepts a maximum of sixteen rows per call.
        if x.len() > VERIFY_STABLE_MAX_ROWS {
            for (chunk, rows) in x.chunks(VERIFY_STABLE_MAX_ROWS).enumerate() {
                let start = chunk * VERIFY_STABLE_MAX_ROWS;
                let end = start + rows.len();
                self.hcv_final(vd, &x[start..end], &w[start..end], &y[start..end])?;
            }
            return Ok(());
        }
        let hp = &self.hp;
        let (hc, n) = (hp.hc_mult as c_int, hp.n_embd as c_int);
        // SAFETY: t row pointers per array, [hc][n] inputs, [hc] weights, [n] outputs.
        ck(
            unsafe {
                (self.vlib()?.hc_final_v)(
                    x.as_ptr(),
                    w.as_ptr(),
                    y.as_ptr(),
                    hc,
                    n,
                    x.len() as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_final_v",
        )?;
        VROW_N[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if vk_check() {
            for i in 0..x.len() {
                // SAFETY: as above, one row.
                ck(
                    unsafe { (self.lib.ds.hc_final)(x[i], w[i], vd.vk_sh.f(), hc, n, self.s as _) },
                    "talus_ds_hc_final",
                )?;
                self.vk_cmp(vd.vk_sh.p, y[i].cast(), hp.n_embd * 4, "hc_final_v")?;
            }
        }
        Ok(())
    }

    /// VFA: the deferred FA of every verify row of layer `il` in one launch, then every row's inverse rope into
    /// `der` (row i at position t0 + i). nkv[i]: row i's raw cells + gathered rows (from attn_core).
    /// VENGKV: Engram layer il (index e among the Engram layers) for all r rows. Returns false (nothing done) unless every
    /// row has the full row count, so the caller keeps the per-row path.
    fn vengkv_layer(
        &self,
        vd: &VerDec,
        il: usize,
        e: usize,
        r: usize,
        eng_nr: &[usize],
        jobs: &mut EngJobs,
    ) -> Result<bool> {
        let hp = &self.hp;
        let Some(ew) = &self.layers[il].engram else {
            return Ok(false);
        };
        let Some(rd) = self.engram_reader.as_ref() else {
            return Ok(false);
        };
        let (hc, n, hd) = (hp.hc_mult, hp.n_embd, hp.engram.head_dim);
        let full = self.erows.bytes / 4 / hd;
        if ew.kv.n_in != full * hd || (0..r).any(|i| eng_nr[e * r + i] != full) {
            return Ok(false);
        }
        let rb = rd.map.row_bytes as usize;
        let (er, kw) = (full * hd, (hc + 1) * n);
        for i in 0..r {
            if let Some(j) = jobs.0[e * r + i].take() {
                j.join()
                    .map_err(|_| bad("VENG: Engram read thread panicked".into()))?
                    .map_err(|e| CoreError::IoError {
                        message: format!("engram rows: {e}"),
                    })?;
            }
            let (h, d) = &vd.veng[e * vd.rmax + i];
            h2d_async(d.p, h.p, full * rb, self.s)?;
            // SAFETY: table = the staged rows (ids 0..full), out row i of erb [r][er].
            ck(
                unsafe {
                    (self.lib.ds.engram_rows)(
                        d.p,
                        self.iota.i(),
                        full as c_int,
                        hd as c_int,
                        vd.erb.f().add(i * er),
                        self.s as _,
                    )
                },
                "talus_ds_engram_rows",
            )?;
        }
        self.q8(vd.erb.f(), vd.xq.p, er, r)?;
        self.mvn(&ew.kv, vd.xq.p, vd.ekvb.f(), r)?;
        VROW_N[13].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for i in 0..r {
            if vk_check() {
                let sh = vd.vk_sh.f();
                self.gemv(&ew.kv, vd.erb.f().wrapping_add(i * er), sh)?;
                self.vk_cmp(
                    sh.cast(),
                    vd.ekvb.f().wrapping_add(i * kw).cast(),
                    kw * 4,
                    "engram kv",
                )?;
            }
            // SAFETY: x [hc][n] in place, kv row i [(hc+1) n], gate [n][hc] (as engram_rows_from).
            ck(
                unsafe {
                    (self.lib.ds.engram_gate)(
                        vd.a[i].f(),
                        vd.ekvb.f().add(i * kw),
                        kw as c_int,
                        ew.gate.f(),
                        1,
                        hc as c_int,
                        n as c_int,
                        hp.rms_eps,
                        self.escr.f(),
                        self.egate.f(),
                        self.s as _,
                    )
                },
                "talus_ds_engram_gate",
            )?;
        }
        Ok(true)
    }

    /// VCHAIN: layer `il`'s pure per-row core ops for verify rows 0..r (positions t0 + i), one launch each (see
    /// `vchain_on`); every output is what the per-row core writes, at the same place (VFA q rows, raw-ring cells) or in
    /// `pre` rows the core then copies.
    fn vchain_layer(&self, vd: &VerDec, il: usize, t0: usize, r: usize) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (n, lat, nh, nrot) = (hp.n_embd, hp.head_dim, hp.n_head, hp.rope.n_rot);
        let (nope, ql, ih, id) = (lat - nrot, hp.q_lora, hp.idx_heads, hp.idx_dim);
        let qn = nh * lat;
        self.rope_b(
            l.ratio,
            vd.qb.f(),
            vd.vfa_q.f(),
            lat,
            r * nh,
            nope,
            t0,
            nh,
            true,
        )?;
        self.rmsn(vd.kvr.f(), &l.kv_norm, vd.ch_kvn.f(), lat, r)?;
        self.rope_b(
            l.ratio,
            vd.ch_kvn.f(),
            vd.ch_kvo.f(),
            lat,
            r,
            nope,
            t0,
            1,
            true,
        )?;
        for (c0, cnt, i) in ring_runs(t0, r) {
            self.f16(
                vd.ch_kvo.f().wrapping_add(i * lat),
                l.kc.at(c0 * lat * 2),
                cnt * lat,
            )?;
            VROW_N[15].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let mm = |w: &Dev, x: *const f32, nin: usize, y: *mut f32, nout: usize| {
            // SAFETY: w [nout][nin] bf16, x r rows of nin, y r rows of nout (VerDec rows sized for rmax >= r).
            ck(
                unsafe {
                    (self.lib.ds.bf16_mm)(
                        w.p,
                        x,
                        nin as i64,
                        y,
                        nout as i64,
                        nin as c_int,
                        nout as c_int,
                        r as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_bf16_mm",
            )
        };
        if let Some(c) = &l.comp {
            mm(&c.kv, vd.xn.f(), n, vd.ch_ck.f(), lat)?;
            if let Some(g) = &c.gate {
                mm(g, vd.xn.f(), n, vd.ch_cg.f(), lat)?;
            }
        }
        if let Some(x) = &l.idx {
            mm(&x.q_b, vd.qr.f(), ql, vd.ch_iqr.f(), ih * id)?;
            mm(&x.proj, vd.xn.f(), n, vd.ch_iw.f(), ih)?;
        }
        VROW_N[14].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if vk_check() {
            let sh = vd.vk_sh.f();
            let row = |d: &Dev, i: usize, w: usize| d.f().wrapping_add(i * w);
            for i in 0..r {
                let t = t0 + i;
                self.rope(l.ratio, row(&vd.qb, i, qn), sh, lat, nh, nope, t, true)?;
                self.vk_cmp(
                    sh.cast(),
                    row(&vd.vfa_q, i, qn).cast(),
                    qn * 4,
                    "vchain q rope",
                )?;
                self.rms(row(&vd.kvr, i, lat), &l.kv_norm, sh, lat)?;
                self.vk_cmp(
                    sh.cast(),
                    row(&vd.ch_kvn, i, lat).cast(),
                    lat * 4,
                    "vchain kv rms",
                )?;
                self.rope(l.ratio, row(&vd.ch_kvn, i, lat), sh, lat, 1, nope, t, true)?;
                self.vk_cmp(
                    sh.cast(),
                    row(&vd.ch_kvo, i, lat).cast(),
                    lat * 4,
                    "vchain kv rope",
                )?;
                self.f16(row(&vd.ch_kvo, i, lat), sh.cast(), lat)?;
                self.vk_cmp(
                    sh.cast(),
                    l.kc.at((t % NRAW) * lat * 2),
                    lat * 2,
                    "vchain raw-ring f16",
                )?;
                if let Some(c) = &l.comp {
                    self.bf(&c.kv, row(&vd.xn, i, n), sh, n, lat)?;
                    self.vk_cmp(
                        sh.cast(),
                        row(&vd.ch_ck, i, lat).cast(),
                        lat * 4,
                        "vchain comp kv",
                    )?;
                    if let Some(g) = &c.gate {
                        self.bf(g, row(&vd.xn, i, n), sh, n, lat)?;
                        self.vk_cmp(
                            sh.cast(),
                            row(&vd.ch_cg, i, lat).cast(),
                            lat * 4,
                            "vchain comp gate",
                        )?;
                    }
                }
                if let Some(x) = &l.idx {
                    self.bf(&x.q_b, row(&vd.qr, i, ql), sh, ql, ih * id)?;
                    self.vk_cmp(
                        sh.cast(),
                        row(&vd.ch_iqr, i, ih * id).cast(),
                        ih * id * 4,
                        "vchain idx q_b",
                    )?;
                    self.bf(&x.proj, row(&vd.xn, i, n), sh, n, ih)?;
                    self.vk_cmp(
                        sh.cast(),
                        row(&vd.ch_iw, i, ih).cast(),
                        ih * 4,
                        "vchain idx weights",
                    )?;
                }
            }
        }
        Ok(())
    }

    fn vfa_run(&self, vd: &VerDec, il: usize, t0: usize, nkv: &[usize]) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (lat, nh, nrot, topk) = (hp.head_dim, hp.n_head, hp.rope.n_rot, hp.idx_topk);
        let nope = lat - nrot;
        let r = nkv.len();
        let nraw = self.n_raw(t0);
        let nk: Vec<c_int> = nkv.iter().map(|&k| k as c_int).collect();
        let pb: Vec<c_int> = nkv.iter().map(|&k| self.fa_pb(k) as c_int).collect();
        let scale = 1.0 / (lat as f32).sqrt();
        let scr_f = self.scr.bytes / 4;
        // SAFETY: q / out [r][nh lat], raw cells kc [nraw][lat] f16, tails [r][topk][lat] f16, masks [r][mrow] f16,
        // scratch [r][scr]; nkv / pb host arrays of r.
        let b5 = if vfa5_on() {
            self.lib.fa_decode_b5
        } else {
            None
        };
        let fab = if let Some(f) = b5 {
            VFA5_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            f
        } else {
            match (vfa4_on(), self.lib.fa_decode_b4) {
                (true, Some(f)) => {
                    VROW_N[11].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    f
                }
                (true, None) => {
                    VROW_N[12].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.vlib()?.fa_decode_b
                }
                _ => self.vlib()?.fa_decode_b,
            }
        };
        ck(
            unsafe {
                fab(
                    vd.vfa_q.f(),
                    vd.vfa_o.f(),
                    (nh * lat) as i64,
                    l.kc.p,
                    nraw as c_int,
                    vd.vfa_k.p,
                    (topk * lat) as i64,
                    vd.mask.p,
                    (vd.mrow / 2) as i64,
                    l.sinks.f(),
                    nh as c_int,
                    scale,
                    nk.as_ptr(),
                    pb.as_ptr(),
                    r as c_int,
                    vd.vfa_s.f(),
                    scr_f as i64,
                    self.s as _,
                )
            },
            "talus_ds_fa_decode_b",
        )?;
        VROW_N[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.rope_bp(
            l.ratio,
            vd.vfa_o.f(),
            vd.der.f(),
            lat,
            r * nh,
            nope,
            t0,
            nh,
            1,
            false,
        )?;
        if vk_check() {
            let w = nh * lat;
            let sh = vd.vk_sh.f();
            let sh2 = sh.wrapping_add(w);
            for (i, &k) in nkv.iter().enumerate() {
                if k > nraw {
                    d2d_async(
                        l.kc.at(nraw * lat * 2),
                        vd.vfa_k.at(i * topk * lat * 2),
                        (k - nraw) * lat * 2,
                        self.s,
                    )?;
                }
                // SAFETY: as talus_ds_fa_decode in attn_core, K = [raw | row i's tail] in kc.
                ck(
                    unsafe {
                        (self.lib.ds.fa_decode)(
                            vd.vfa_q.f().add(i * w),
                            l.kc.p,
                            vd.mask.at(i * vd.mrow),
                            l.sinks.f(),
                            sh,
                            nh as c_int,
                            k as c_int,
                            scale,
                            pb[i],
                            self.scr.f(),
                            self.s as _,
                        )
                    },
                    "talus_ds_fa_decode",
                )?;
                self.vk_cmp(
                    sh.cast(),
                    vd.vfa_o.f().wrapping_add(i * w).cast(),
                    w * 4,
                    "fa_decode_b",
                )?;
                self.rope(l.ratio, sh, sh2, lat, nh, nope, t0 + i, false)?;
                self.vk_cmp(
                    sh2.cast(),
                    vd.der.f().wrapping_add(i * w).cast(),
                    w * 4,
                    "fa rope_bp",
                )?;
            }
        }
        Ok(())
    }

    fn verify_rows(
        &mut self,
        vd: &VerDec,
        toks: &[u32],
        t0: usize,
        n: usize,
        hc: usize,
        k: usize,
        lat: usize,
        nh: usize,
        ql: usize,
        cs: usize,
        topk: usize,
        mut stage: Option<&mut [f32]>,
    ) -> Result<(Vec<Vec<f32>>, Vec<i64>)> {
        let r = toks.len();
        debug_assert!(r <= vd.rmax);
        sync(self.s)?;
        // rollback copies taken before any row writes: raw cells, compressed slots, rings
        let runs = ring_runs(t0, r);
        for ((_, l), vl) in self.layers.iter().zip(&vd.lay) {
            for &(c0, cnt, i) in &runs {
                d2d_async(
                    vl.kc.at(i * lat * 2),
                    l.kc.at(c0 * lat * 2),
                    cnt * lat * 2,
                    self.s,
                )?;
            }
            if let (Some(c), Some((cslot, ring))) = (&l.comp, &vl.c) {
                let (j0, j1) = (t0 / c.ratio, ((t0 + r - 1) / c.ratio).min(c.c_rows - 1));
                if j1 >= j0 {
                    d2d_async(cslot.p, c.c.at(j0 * cs * 2), (j1 - j0 + 1) * cs * 2, self.s)?;
                }
                d2d_async(ring.p, c.ring_k.p, c.ring_k.bytes, self.s)?;
                d2d_async(ring.at(c.ring_k.bytes), c.ring_g.p, c.ring_g.bytes, self.s)?;
            }
        }
        // per-row masks exactly as set_step at each position
        let old: Vec<i64> = (0..r).map(|i| self.cell_pos[(t0 + i) % NRAW]).collect();
        let win = self.hp.swa as i64;
        let mut host: Vec<Vec<u16>> = Vec::new();
        for i in 0..r {
            let t = t0 + i;
            self.cell_pos[t % NRAW] = t as i64;
            let m: Vec<u16> = self
                .cell_pos
                .iter()
                .map(|&p| {
                    if p >= 0 && p <= t as i64 && (t as i64) - p < win {
                        0x0000
                    } else {
                        0xFC00
                    }
                })
                .collect();
            h2d_async(vd.mask.at(i * vd.mrow), m.as_ptr().cast(), NRAW * 2, self.s)?;
            host.push(m);
            for (q, d, rh) in &vd.cblk {
                let v = self.vis(*q, t);
                if v.nc > 0 {
                    let cm: Vec<u16> = (0..v.nc)
                        .map(|j| if j < v.nv { 0x0000 } else { 0xFC00 })
                        .collect();
                    h2d_async(d.at(i * rh * 2), cm.as_ptr().cast(), v.nc * 2, self.s)?;
                    host.push(cm);
                }
            }
        }
        // embeddings, repeated hc times (a worker stage starts from the head's rows instead)
        let te = self.tok_embd.clone();
        let rb = te.row_bytes() as usize;
        let mut row = vec![0u8; rb];
        if let Some(st) = stage.as_deref_mut() {
            self.vd_state_xfer(vd, r, st, true)?;
        }
        for (i, &tok) in toks.iter().enumerate() {
            if stage.is_some() {
                break;
            }
            read_loc(
                &self.files,
                &self.cat,
                &te,
                tok as u64 * rb as u64,
                &mut row,
            )?;
            let e = deq::dequant(te.ty, &row, n);
            let x: Vec<f32> = (0..hc).flat_map(|_| e.iter().copied()).collect();
            h2d_async(vd.a[i].p, x.as_ptr().cast(), x.len() * 4, self.s)?;
            host.push(Vec::new());
            sync(self.s)?;
        }
        sync(self.s)?;
        drop(host);
        let ng = self.hp.engram.ngram_size.saturating_sub(1);
        let tail0 = self.hist[self.hist.len().saturating_sub(ng)..].to_vec();
        let xrow = |d: &Dev, i: usize, w: usize| -> *mut f32 { d.f().wrapping_add(i * w) };
        // VENG: every row's Engram rows, read now (the tokens are known), uploaded per row later without a sync
        let eng_il: Vec<usize> = self
            .layers
            .iter()
            .filter(|(_, l)| l.engram.is_some())
            .map(|(il, _)| il)
            .collect();
        // A7b: every (Engram layer, row) read runs on its own thread from here (the Engram file is O_DIRECT, i.e. NVMe
        // per row), overlapping the GPU's first layers; each is joined only where its layer applies it
        let mut eng_nr: Vec<usize> = Vec::new();
        let mut eng_jobs = EngJobs(Vec::new());
        if veng_on() && !vd.veng.is_empty() {
            for (e, &il) in eng_il.iter().enumerate() {
                for (i, &tok) in toks.iter().enumerate() {
                    let mut prev = tail0.clone();
                    prev.extend_from_slice(&toks[..i]);
                    let (h, _) = &vd.veng[e * vd.rmax + i];
                    let Some((rows, pr)) = self.engram_plan(il, tok, &prev, t0 + i) else {
                        eng_nr.push(0);
                        eng_jobs.0.push(None);
                        continue;
                    };
                    let n = rows.len() * pr.map.row_bytes as usize;
                    if n > h.bytes {
                        return Err(bad(format!(
                            "VENG: {n} B of Engram rows > staging {}",
                            h.bytes
                        )));
                    }
                    eng_nr.push(rows.len());
                    let ptr = h.p as usize;
                    eng_jobs.0.push(Some(std::thread::spawn(move || {
                        // SAFETY: n <= h.bytes of pinned host memory owned by the VerDec, which outlives this verify;
                        // the thread is joined before the row is uploaded (and by EngJobs' drop on every exit path)
                        let out = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, n) };
                        pr.read_rows(&rows, out, 1)
                    })));
                }
            }
            VROW_N[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let vfa = vfa_on() && self.lib.v.is_some();
        let vhc = vhc_on() && self.lib.v.is_some();
        let rows =
            |d: &[Dev]| -> Vec<*const f32> { d[..r].iter().map(|x| x.f() as *const f32).collect() };
        let rows_m = |d: &[Dev]| -> Vec<*mut f32> { d[..r].iter().map(|x| x.f()).collect() };
        let mixp = |m: &[[Dev; 4]], j: usize| -> Vec<*const f32> {
            m[..r].iter().map(|x| x[j].f() as *const f32).collect()
        };
        let mixo = |m: &[[Dev; 4]]| -> Vec<[*mut f32; 4]> {
            m[..r]
                .iter()
                .map(|x| [x[0].f(), x[1].f(), x[2].f(), x[3].f()])
                .collect()
        };
        let strided =
            |d: &Dev, w: usize| -> Vec<*mut f32> { (0..r).map(|i| xrow(d, i, w)).collect() };
        let cst = |v: Vec<*mut f32>| -> Vec<*const f32> {
            v.into_iter().map(|p| p as *const f32).collect()
        };
        for il in self.layers.range() {
            let li = il - self.layers.lo;
            let eng_e = eng_il.iter().position(|&x| x == il);
            let mut eng_done = false;
            if let (true, Some(e)) = (vengkv_on() && !eng_nr.is_empty(), eng_e) {
                eng_done = self.vengkv_layer(vd, il, e, r, &eng_nr, &mut eng_jobs)?;
            }
            for (i, &tok) in toks.iter().enumerate() {
                let mut prev = tail0.clone();
                prev.extend_from_slice(&toks[..i]);
                if eng_nr.is_empty() {
                    self.engram_at(il, tok, &prev, t0 + i, vd.a[i].f())?;
                } else if eng_done {
                    // VENGKV: this layer's Engram already applied to every row
                } else if let Some(e) = eng_e {
                    if let Some(j) = eng_jobs.0[e * r + i].take() {
                        j.join()
                            .map_err(|_| bad("VENG: Engram read thread panicked".into()))?
                            .map_err(|e| CoreError::IoError {
                                message: format!("engram rows: {e}"),
                            })?;
                    }
                    let (h, d) = &vd.veng[e * vd.rmax + i];
                    self.engram_rows_apply_async(il, h, d, eng_nr[e * r + i], vd.a[i].f())?;
                }
                // DSpark P1b: row i's hc-mean input residual at a target layer (reads a[i] only)
                if let Some(g) = self.dsp_cap() {
                    if let Some(j) = g.tl.iter().position(|&x| x == il) {
                        self.dspark_capture(g, vd.a[i].f(), Self::dsp_cap_ver(g, i, j))?;
                    }
                }
                if vhc {
                    // VHC: the rows' mHC ops below, one launch each
                    continue;
                }
                let l = &self.layers[il];
                self.hc_mixes(vd.a[i].f(), &l.hc_attn, &vd.amix[i])?;
                let cur = if il == 0 {
                    vd.a[i].f()
                } else if vbatch_on() {
                    // VBATCH: hc_pre rows side by side, one multi-row rms below
                    self.hc_pre(vd.a[i].f(), vd.fmix[i][1].f(), xrow(&vd.hpre_r, i, n))?;
                    continue;
                } else {
                    self.hc_pre(vd.a[i].f(), vd.fmix[i][1].f(), vd.hpre.f())?;
                    vd.hpre.f()
                };
                self.rms(cur, &l.attn_norm, xrow(&vd.xn, i, n), n)?;
            }
            if vhc {
                let l = &self.layers[il];
                self.hcv_mixes(vd, &rows(&vd.a), &l.hc_attn, &mixo(&vd.amix))?;
                if il == 0 {
                    for i in 0..r {
                        self.rms(vd.a[i].f(), &l.attn_norm, xrow(&vd.xn, i, n), n)?;
                    }
                } else {
                    self.hcv_pre(
                        vd,
                        &rows(&vd.a),
                        &mixp(&vd.fmix, 1),
                        &strided(&vd.hpre_r, n),
                    )?;
                }
            }
            if il > 0 && (vbatch_on() || vhc) {
                let l = &self.layers[il];
                self.rmsn(vd.hpre_r.f(), &l.attn_norm, vd.xn.f(), n, r)?;
                VROW_N[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let l = &self.layers[il];
            self.q8(vd.xn.f(), vd.xq.p, n, r)?;
            self.mvn(&l.q_a, vd.xq.p, vd.qa.f(), r)?;
            self.mvn(&l.kv, vd.xq.p, vd.kvr.f(), r)?;
            self.rmsn(vd.qa.f(), &l.q_a_norm, vd.qr.f(), ql, r)?;
            self.q8(vd.qr.f(), vd.xq.p, ql, r)?;
            self.mvn(&l.q_b, vd.xq.p, vd.qb.f(), r)?;
            let (ih, id) = (self.hp.idx_heads, self.hp.idx_dim);
            let ch = vchain_on() && vfa;
            if ch {
                self.vchain_layer(vd, il, t0, r)?;
            }
            let cm = |i: usize| {
                vd.cblk
                    .iter()
                    .find(|(q, _, _)| *q == l.ratio)
                    .map(|(_, d, rh)| d.at(i * rh * 2))
            };
            let core_p = |i: usize, phase: CorePhase, df: bool| CoreP {
                xn: xrow(&vd.xn, i, n),
                qr: xrow(&vd.qr, i, ql),
                qb: xrow(&vd.qb, i, nh * lat),
                kvr: xrow(&vd.kvr, i, lat),
                mask: vd.mask.at(i * vd.mrow),
                sel_off: i * topk,
                cmask: cm(i),
                der: xrow(&vd.der, i, nh * lat),
                // VFA: q and the gathered K tail into the row's buffers; the FA runs for all rows below
                defer: df.then(|| {
                    (
                        xrow(&vd.vfa_q, i, nh * lat),
                        vd.vfa_k.at(i * topk * lat * 2),
                    )
                }),
                pre: ch.then(|| PreRows {
                    ck: xrow(&vd.ch_ck, i, lat),
                    cg: xrow(&vd.ch_cg, i, lat),
                    iqr: xrow(&vd.ch_iqr, i, ih * id),
                    // IdxPre (VIDX) computes the weights itself into vd.iw and refuses precomputed ones
                    iw: if matches!(phase, CorePhase::IdxPre { .. }) {
                        std::ptr::null()
                    } else {
                        xrow(&vd.ch_iw, i, ih)
                    },
                }),
                phase,
                // IdxPre skips the chained ops anyway (and has no defer buffers)
                chain: ch && df,
            };
            // TALUS_DS_VIDX: layers with their own indexer run it once over the r rows (one key read)
            let vx = vidx_on() && l.idx.is_some() && l.ratio > 0;
            let mut nkv: Vec<usize> = Vec::new();
            for i in 0..r {
                let phase = if vx {
                    CorePhase::IdxPre {
                        iq: xrow(&vd.iq, i, ih * id),
                        iw: xrow(&vd.iw, i, ih),
                    }
                } else {
                    CorePhase::Full
                };
                let nk = self.attn_core(il, t0 + i, None, &core_p(i, phase, vfa && !vx))?;
                if vfa && !vx {
                    nkv.push(nk);
                }
                if !vx && vidx_dump_on() {
                    self.vidx_dump(vd, il, t0, r, i, false)?;
                }
                if i + 1 < r {
                    if let (Some(c), Some((_, ring))) = (&l.comp, &vd.lay[li].c) {
                        let o = (i + 1) * (c.ring_k.bytes + c.ring_g.bytes);
                        d2d_async(ring.at(o), c.ring_k.p, c.ring_k.bytes, self.s)?;
                        d2d_async(
                            ring.at(o + c.ring_k.bytes),
                            c.ring_g.p,
                            c.ring_g.bytes,
                            self.s,
                        )?;
                    }
                }
            }
            if vx {
                self.vidx_batch(vd, il, t0, r, topk)?;
                for i in 0..r {
                    if vidx_dump_on() {
                        self.vidx_dump(vd, il, t0, r, i, true)?;
                    }
                    let nk = self.attn_core(il, t0 + i, None, &core_p(i, CorePhase::Post, vfa))?;
                    if vfa {
                        nkv.push(nk);
                    }
                }
            }
            if vfa {
                self.vfa_run(vd, il, t0, &nkv)?;
            }
            // grouped output LoRA over the r rows, then out_b
            let hp = &self.hp;
            let (g_n, gin) = (hp.o_groups, nh * lat / hp.o_groups);
            self.q8(vd.der.f(), vd.xq.p, nh * lat, r)?;
            for g in 0..g_n {
                let d = &l.out_a;
                let (ldx, ldy) = (nh * lat / 32, g_n * hp.o_lora);
                let mut c0 = 0;
                while c0 < r {
                    let nc = (r - c0).min(VERIFY_KERNEL_COLS);
                    // SAFETY: group g's weight rows; x column c at c * ldx blocks; y [r][ldy]; columns c0..c0 + nc.
                    ck(
                        unsafe {
                            (self.lib.ds.dense_mmvq_ld)(
                                d.ty,
                                d.w.at(g * hp.o_lora * d.row_bytes),
                                vd.xq.at((c0 * ldx + g * (gin / 32)) * 36),
                                ldx as c_int,
                                vd.wo.f().add(c0 * ldy + g * hp.o_lora),
                                ldy as c_int,
                                gin as c_int,
                                hp.o_lora as c_int,
                                nc as c_int,
                                self.s as _,
                            )
                        },
                        "talus_ds_dense_mmvq_ld",
                    )?;
                    c0 += nc;
                }
            }
            self.q8(vd.wo.f(), vd.xq.p, g_n * hp.o_lora, r)?;
            self.mvn(&l.out_b, vd.xq.p, vd.ao.f(), r)?;
            if vhc {
                let ao = cst(strided(&vd.ao, n));
                self.hcv_post(
                    vd,
                    &ao,
                    &rows(&vd.a),
                    &mixp(&vd.amix, 2),
                    &mixp(&vd.amix, 3),
                    &rows_m(&vd.b),
                )?;
                self.hcv_mixes(vd, &rows(&vd.b), &l.hc_ffn, &mixo(&vd.fmix))?;
                self.hcv_pre(
                    vd,
                    &rows(&vd.b),
                    &mixp(&vd.amix, 1),
                    &strided(&vd.hpre_r, n),
                )?;
            }
            for i in 0..r {
                if vhc {
                    break;
                }
                self.hc_post(xrow(&vd.ao, i, n), vd.a[i].f(), &vd.amix[i], vd.b[i].f())?;
                self.hc_mixes(vd.b[i].f(), &l.hc_ffn, &vd.fmix[i])?;
                if vbatch_on() {
                    self.hc_pre(vd.b[i].f(), vd.amix[i][1].f(), xrow(&vd.hpre_r, i, n))?;
                } else {
                    self.hc_pre(vd.b[i].f(), vd.amix[i][1].f(), vd.hpre.f())?;
                    self.rms(vd.hpre.f(), &l.ffn_norm, xrow(&vd.xn, i, n), n)?;
                }
            }
            if vbatch_on() || vhc {
                self.rmsn(vd.hpre_r.f(), &l.ffn_norm, vd.xn.f(), n, r)?;
                VROW_N[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.verify_ffn(vd, il, r, n, k)?;
            if vhc {
                let fo = cst(strided(&vd.fo, n));
                self.hcv_post(
                    vd,
                    &fo,
                    &rows(&vd.b),
                    &mixp(&vd.fmix, 2),
                    &mixp(&vd.fmix, 3),
                    &rows_m(&vd.a),
                )?;
            } else {
                for i in 0..r {
                    self.hc_post(xrow(&vd.fo, i, n), vd.b[i].f(), &vd.fmix[i], vd.a[i].f())?;
                }
            }
        }
        // a worker stage returns its rows; a head sends its rows through the worker and gets them back
        if let Some(st) = stage {
            self.vd_state_xfer(vd, r, st, false)?;
            self.hist.extend_from_slice(toks);
            self.pos = t0 + r;
            return Ok((Vec::new(), old));
        }
        if self.head.is_some() {
            let mut st = vec![0f32; r * (hc * n + hc)];
            self.vd_state_xfer(vd, r, &mut st, false)?;
            self.remote_verify(toks, t0, &mut st)?;
            self.vd_state_xfer(vd, r, &mut st, true)?;
        }
        if vhc {
            self.hcv_final(vd, &rows(&vd.a), &mixp(&vd.fmix, 1), &strided(&vd.hco, n))?;
        }
        for i in 0..r {
            if vhc {
                break;
            }
            // SAFETY: [hc][n] -> [n] with the last FFN pre-mix.
            ck(
                unsafe {
                    (self.lib.ds.hc_final)(
                        vd.a[i].f(),
                        vd.fmix[i][1].f(),
                        xrow(&vd.hco, i, n),
                        hc as c_int,
                        n as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_hc_final",
            )?;
        }
        self.rmsn(vd.hco.f(), &self.output_norm, vd.rn.f(), n, r)?;
        self.q8(vd.rn.f(), vd.xq.p, n, r)?;
        self.mvn(&self.output, vd.xq.p, vd.logits.f(), r)?;
        let nv = self.output.n_out;
        if super::super::pld::GREEDY_IDS.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(f) = super::super::pld::argmax_rows() {
                let mut out = vec![0i32; 2 * r];
                // SAFETY: vd.logits holds [r][nv] f32 on the device, written on self.s; out holds 2r ints.
                let rc = unsafe {
                    f(
                        vd.logits.f().cast_const(),
                        r as i32,
                        nv as i32,
                        out.as_mut_ptr(),
                        self.s as _,
                    )
                };
                if rc == 0 && out.chunks(2).all(|c| c[1] == 1 && (c[0] as usize) < nv) {
                    self.hist.extend_from_slice(toks);
                    self.pos = t0 + r;
                    return Ok((
                        out.chunks(2)
                            .map(|c| vec![f32::from_bits(c[0] as u32)])
                            .collect(),
                        old,
                    ));
                }
            }
        }
        let mut all = vec![0f32; r * nv];
        sync(self.s)?;
        d2h(all.as_mut_ptr().cast(), vd.logits.p, r * nv * 4)?;
        self.hist.extend_from_slice(toks);
        self.pos = t0 + r;
        Ok((all.chunks(nv).map(|c| c.to_vec()).collect(), old))
    }

    /// The routed + shared experts of the r rows' FFN inputs (vd.xn) -> vd.fo.
    fn verify_ffn(&mut self, vd: &VerDec, il: usize, r: usize, n: usize, k: usize) -> Result<()> {
        let (ff, n_exp, w_scale) = (self.hp.n_ff_exp, self.hp.n_expert, self.hp.w_scale);
        let s = self.s as S;
        {
            let l = &self.layers[il];
            let mut c0 = 0;
            while c0 < r {
                let nc = (r - c0).min(VERIFY_KERNEL_COLS);
                // SAFETY: router F32 [n_exp][n]; x [r][n]; outputs [r][n_exp] / [r][k]; rows c0..c0 + nc.
                ck(
                    unsafe {
                        (self.lib.ds.router)(
                            l.router.f(),
                            l.router_bias.f(),
                            vd.xn.f().add(c0 * n),
                            n as c_int,
                            n_exp as c_int,
                            nc as c_int,
                            n as c_int,
                            k as c_int,
                            w_scale,
                            vd.lg.f().add(c0 * n_exp),
                            vd.ids.i().add(c0 * k),
                            vd.wt.f().add(c0 * k),
                            s,
                        )
                    },
                    "talus_ds_router",
                )?;
                c0 += nc;
            }
        }
        let hybrid = matches!(self.layers[il].exp, Experts::Hybrid { .. });
        // stage 1 (opt-in): VOVL queues the ids copy + event and the shared expert before the host waits; VSLOT also
        // launches every row's routed experts on device-mapped slot ids first
        let vovl = hybrid && vovl_on() && self.ovl.is_some();
        let vslot = vovl && vslot_on() && vd.vsite.is_some();
        if vovl {
            self.vrow_pre(vd, il, r, k, vslot)?;
        }
        self.q8(vd.xn.f(), vd.xq.p, n, r)?;
        if vslot {
            self.verify_experts(vd, il, 0, r, n, k, ff, true)?;
        }
        if vovl {
            self.verify_shared(vd, il, r)?;
        }
        if vslot {
            let ids = self.vrow_ids(vd, r * k)?;
            self.vslot_finish(vd, il, r, n, k, ff, &ids)?;
        } else {
            // row groups whose distinct non-resident experts fit the k staging slots, formed one at a time against the
            // slot map as it stands after the previous group's staging (TALUS_DS_XCACHE moves experts in and out of the
            // slots; with the static map this gives exactly the groups formed up front before)
            if hybrid {
                let mut ids = vec![0i32; r * k];
                let vt0 = std::time::Instant::now();
                if vovl {
                    ids = self.vrow_ids(vd, r * k)?;
                } else {
                    sync(self.s)?;
                }
                let vt1 = std::time::Instant::now();
                if !vovl {
                    d2h(ids.as_mut_ptr().cast(), vd.ids.p, r * k * 4)?;
                }
                if let Some(v) = self.vstage.as_mut() {
                    v[0] += 1.0;
                    v[3] += (vt1 - vt0).as_secs_f64();
                    v[4] += vt1.elapsed().as_secs_f64();
                }
                let mut g0 = 0;
                while g0 < r {
                    let g1 = {
                        let Experts::Hybrid { slot, .. } = &self.layers[il].exp else {
                            unreachable!()
                        };
                        let mut miss: Vec<i32> = Vec::new();
                        let mut g1 = g0;
                        while g1 < r {
                            let mut m2 = miss.clone();
                            for &e in &ids[g1 * k..(g1 + 1) * k] {
                                if e >= 0
                                    && (e as usize) < slot.len()
                                    && slot[e as usize] < 0
                                    && !m2.contains(&e)
                                {
                                    m2.push(e);
                                }
                            }
                            if m2.len() > k && g1 > g0 {
                                break;
                            }
                            miss = m2;
                            g1 += 1;
                        }
                        g1
                    };
                    let vg = std::time::Instant::now();
                    if g0 > 0 {
                        // the previous group's kernels read the staging slots
                        sync(self.s)?;
                    }
                    let (rt1, rt2, rc0) = (self.res_t[1], self.res_t[2], self.res_cnt[0]);
                    if let Some(v) = self.vstage.as_mut() {
                        v[1] += 1.0;
                        v[5] += vg.elapsed().as_secs_f64();
                    }
                    self.xc_verify = protect_verify_expert_cache(r, k);
                    let plan = self.stage_plan(il, &ids[g0 * k..g1 * k]);
                    self.xc_verify = false;
                    let (sid, load) = plan?;
                    // TALUS_DS_VSPLIT: positions whose expert is loaded by this group (misses) and a hit slot for the dummy
                    let gids = &ids[g0 * k..g1 * k];
                    // (xcache only: its victims never include a slot this call reads, so the copies can't race the hit kernels)
                    let sp = if self.vsplit.is_some() && self.xc.is_some() {
                        vsplit_plan(gids, &sid, &load)
                    } else {
                        VSplit::Off
                    };
                    if let VSplit::Split { miss, hid } = sp {
                        // 1) every position with today's kernels; misses read the dummy (hit) slot, their outputs are rewritten
                        self.hids_up(vd, vovl, &vd.pin_hid, g0 * k, &hid)?;
                        self.verify_experts(vd, il, g0, g1, n, k, ff, true)?;
                        let check = vsplit_check();
                        if check {
                            // sentinel (all-ones = NaN) over the miss positions' yd once the throw-away values are written
                            sync(self.s)?;
                            let ones = vec![u32::MAX; n];
                            for &j in &miss {
                                h2d(vd.yd.at((g0 * k + j) * n * 4), ones.as_ptr().cast(), n * 4)?;
                            }
                        }
                        // 2) read the misses on the host while those kernels run, then copy / repack into their slots
                        self.stage_load(il, &load)?;
                        if let Some(v) = self.vstage.as_mut() {
                            v[2] += (self.res_cnt[0] - rc0) as f64;
                            v[6] += self.res_t[1] - rt1;
                            v[7] += self.res_t[2] - rt2;
                        }
                        // 3) the real slot ids, then each miss position alone (same kernels, same row, its own weights)
                        self.hids_up(vd, vovl, &vd.pin_sid, g0 * k, &sid)?;
                        for &j in &miss {
                            self.verify_experts_at(vd, il, g0 * k + j, 1, n, k, ff, true)?;
                        }
                        let shared = miss
                            .iter()
                            .filter(|&&j| miss.iter().any(|&m| m != j && gids[m] == gids[j]))
                            .count();
                        if check {
                            sync(self.s)?;
                            let mut back = vec![0u32; n];
                            for &j in &miss {
                                d2h(
                                    back.as_mut_ptr().cast(),
                                    vd.yd.at((g0 * k + j) * n * 4),
                                    n * 4,
                                )?;
                                let ok = !back.contains(&u32::MAX);
                                let v = self.vsplit.as_mut().unwrap();
                                v[if ok { 4 } else { 5 }] += 1;
                                if !ok && v[5] == 1 {
                                    eprintln!("ds41: TALUS_DS_VSPLIT_CHECK: layer {il} position {} kept the sentinel", g0 * k + j);
                                }
                            }
                        }
                        let v = self.vsplit.as_mut().unwrap();
                        v[0] += 1;
                        v[2] += miss.len() as u64;
                        v[3] += shared as u64;
                    } else {
                        if let (Some(v), VSplit::AllMiss) = (self.vsplit.as_mut(), &sp) {
                            v[1] += 1; // every position misses: no hit slot to stand in, today's path
                        }
                        self.stage_load(il, &load)?;
                        if let Some(v) = self.vstage.as_mut() {
                            v[2] += (self.res_cnt[0] - rc0) as f64;
                            v[6] += self.res_t[1] - rt1;
                            v[7] += self.res_t[2] - rt2;
                        }
                        self.hids_up(vd, vovl, &vd.pin_sid, g0 * k, &sid)?;
                        self.verify_experts(vd, il, g0, g1, n, k, ff, true)?;
                    }
                    g0 = g1;
                }
            } else {
                self.verify_experts(vd, il, 0, r, n, k, ff, false)?;
            }
        }
        if !vovl {
            self.verify_shared(vd, il, r)?;
        }
        // SAFETY: y [r][k][n], w [r][k], sh [r][n] -> moe / out [r][n].
        ck(
            unsafe {
                (self.lib.ds.moe_combine)(
                    vd.yd.f(),
                    vd.wt.f(),
                    vd.sho.f(),
                    vd.mo.f(),
                    vd.fo.f(),
                    r as c_int,
                    n as c_int,
                    k as c_int,
                    s,
                )
            },
            "talus_ds_moe_combine",
        )
    }

    /// VOVL: router ids -> pinned memory + the router-done event (after, with VSLOT, the device lookup of every
    /// position's slot from the layer's slot map as the host holds it now; unmapped experts -> slot 0).
    fn vrow_pre(&mut self, vd: &VerDec, il: usize, r: usize, k: usize, vslot: bool) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let s = self.s;
        if vslot {
            let li = il - self.layers.lo;
            let (tab, pin) = vd.vtab[li]
                .as_ref()
                .ok_or_else(|| bad("VSLOT: no slot table".into()))?;
            let Experts::Hybrid { slot, .. } = &self.layers[il].exp else {
                unreachable!()
            };
            let ne = slot.len();
            // SAFETY: pin holds ne i32 (allocated for this layer); its previous async upload finished (the last verify
            // ended in a sync).
            unsafe { std::ptr::copy_nonoverlapping(slot.as_ptr(), pin.p.cast::<i32>(), ne) };
            h2d_async(tab.p, pin.p, ne * 4, s)?;
            if let Some(mask) = self.lib.vslot_mask {
                // SAFETY: the same stream owns ids, slot table and destination. Later VSLOT
                // correction fills every missing output using the original stock path.
                ck(
                    unsafe {
                        mask(
                            vd.ids.i(),
                            (r * k) as c_int,
                            tab.i(),
                            ne as c_int,
                            vd.hids.i(),
                            s as _,
                        )
                    },
                    "talus_ds_vslot_mask",
                )?;
                MASKED_VSLOT_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                let (blk, xl) = vd.vsite.as_ref().unwrap();
                // SAFETY: ids [r k] (router output, this stream), table [ne], the zeroed site block (miss = 0), hids [r k].
                ck(
                    unsafe {
                        (xl.remap2)(
                            vd.ids.i(),
                            (r * k) as c_int,
                            tab.i(),
                            ne as c_int,
                            blk.p,
                            0,
                            vd.hids.i(),
                            s as _,
                        )
                    },
                    "talus_xs_remap2",
                )?;
            }
        }
        // SAFETY: pinned [R k] i32 destination; ids on the device, written by the router on this stream.
        ckh(
            unsafe {
                hip_sys::hipMemcpyAsync(
                    vd.pin_ids.p,
                    vd.ids.p,
                    r * k * 4,
                    hip_sys::hipMemcpyDeviceToHost,
                    s,
                )
            },
            "hipMemcpyAsync D2H",
        )?;
        vd.vev.record(s)?;
        VROW_N[0].fetch_add(1, Relaxed);
        Ok(())
    }

    /// VOVL: wait for the router-done event and read the ids it guarded.
    fn vrow_ids(&self, vd: &VerDec, n: usize) -> Result<Vec<i32>> {
        vd.vev.wait()?;
        let mut ids = vec![0i32; n];
        // SAFETY: n i32 written by the d2h before the waited event.
        unsafe { std::ptr::copy_nonoverlapping(vd.pin_ids.p.cast::<i32>(), ids.as_mut_ptr(), n) };
        Ok(ids)
    }

    /// Slot ids of positions off.. -> vd.hids: async from pinned memory with VOVL (same bytes), else a blocking copy.
    fn hids_up(&self, vd: &VerDec, vovl: bool, pin: &Pinned, off: usize, v: &[i32]) -> Result<()> {
        if vovl {
            // SAFETY: pin holds R k i32; the region's previous async copy finished before this layer's event.
            unsafe {
                std::ptr::copy_nonoverlapping(v.as_ptr(), pin.p.cast::<i32>().add(off), v.len())
            };
            h2d_async(
                vd.hids.at(off * 4),
                pin.p.cast::<u8>().wrapping_add(off * 4).cast(),
                v.len() * 4,
                self.s,
            )
        } else {
            h2d(vd.hids.at(off * 4), v.as_ptr().cast(), v.len() * 4)
        }
    }

    /// VSLOT, after the device-mapped pass over every row: the host plans / stages the row groups exactly as the
    /// default path does (same groups against the slot map as it evolves, same stage_plan / stage_load calls), then
    /// gives each position whose expert was unmapped at lookup time its real slot and recomputes it alone.
    #[allow(clippy::too_many_arguments)]
    fn vslot_finish(
        &mut self,
        vd: &VerDec,
        il: usize,
        r: usize,
        n: usize,
        k: usize,
        ff: usize,
        ids: &[i32],
    ) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let pre: Vec<i32> = {
            let Experts::Hybrid { slot, .. } = &self.layers[il].exp else {
                unreachable!()
            };
            ids.iter()
                .map(|&e| {
                    if e >= 0 && (e as usize) < slot.len() {
                        slot[e as usize]
                    } else {
                        -1
                    }
                })
                .collect()
        };
        if verify_res_trace_on() {
            eprintln!("ds41 vres: layer {} {il} {r} {k} {ids:?} {pre:?}", self.pos);
        }
        if vslot_check() {
            sync(self.s)?;
            let mut dev = vec![0i32; r * k];
            d2h(dev.as_mut_ptr().cast(), vd.hids.p, r * k * 4)?;
            let bad_n = dev
                .iter()
                .zip(&pre)
                .filter(|(d, p)| {
                    let expected = if self.lib.vslot_mask.is_some() && **p < 0 {
                        -1
                    } else {
                        (**p).max(0)
                    };
                    **d != expected
                })
                .count();
            VROW_N[3].fetch_add(bad_n as u64, Relaxed);
            CHECK_BEFORE_STAGE.fetch_add(bad_n as u64, Relaxed);
        }
        let mut g0 = 0;
        while g0 < r {
            let g1 = {
                let Experts::Hybrid { slot, .. } = &self.layers[il].exp else {
                    unreachable!()
                };
                let mut miss: Vec<i32> = Vec::new();
                let mut g1 = g0;
                while g1 < r {
                    let mut m2 = miss.clone();
                    for &e in &ids[g1 * k..(g1 + 1) * k] {
                        if e >= 0
                            && (e as usize) < slot.len()
                            && slot[e as usize] < 0
                            && !m2.contains(&e)
                        {
                            m2.push(e);
                        }
                    }
                    if m2.len() > k && g1 > g0 {
                        break;
                    }
                    miss = m2;
                    g1 += 1;
                }
                g1
            };
            if g0 > 0 {
                // the previous group's kernels read the staging slots
                sync(self.s)?;
            }
            if let Some(v) = vd.vpin.as_ref().filter(|v| v.pending.get()) {
                // VPIN: an earlier group's side-stream copies may still be filling slots this group reads as hits
                stream_wait(self.s, &v.done)?;
            }
            self.xc_verify = protect_verify_expert_cache(r, k);
            let plan = self.stage_plan(il, &ids[g0 * k..g1 * k]);
            self.xc_verify = false;
            let (sid, load) = plan?;
            if verify_res_trace_on() {
                let experts: Vec<_> = load.iter().map(|entry| entry.0).collect();
                eprintln!("ds41 vres: stage {} {il} {g0} {g1} {experts:?}", self.pos);
            }
            if let Some(v) = vd
                .vpin
                .as_ref()
                .filter(|v| !load.is_empty() && v.pending.get())
            {
                // the previous side-stream copies read st_host / st_dev (whichever branch refills them below)
                v.done.wait()?;
            }
            let vp = vd
                .vpin
                .as_ref()
                .filter(|_| !load.is_empty() && self.res_batch.is_none());
            if let Some(v) = vp {
                v.pre.record(self.s)?;
                stream_wait(v.cs, &v.pre)?;
                let st = self.stage_load_on(il, &load, Some(v.cs));
                // recorded even when staging failed part-way: every copy it queued is then covered by `done`
                v.done.record(v.cs)?;
                v.pending.set(true);
                st?;
                if vpin_slotcheck() {
                    self.vpin_log(v, il, &load);
                }
                VROW_N[16].fetch_add(1, Relaxed);
            } else {
                self.stage_load(il, &load)?;
            }
            let miss: Vec<usize> = (0..(g1 - g0) * k)
                .filter(|&j| pre[g0 * k + j] < 0)
                .collect();
            if vslot_check() {
                let bad_n = (0..(g1 - g0) * k)
                    .filter(|&j| pre[g0 * k + j] >= 0 && sid[j] != pre[g0 * k + j])
                    .count();
                VROW_N[3].fetch_add(bad_n as u64, Relaxed);
                CHECK_AFTER_STAGE.fetch_add(bad_n as u64, Relaxed);
            }
            if !miss.is_empty() {
                self.hids_up(vd, true, &vd.pin_sid, g0 * k, &sid)?;
                // VPIN: staging index of each position whose expert this group loaded (-1: from its slot)
                let pid: Vec<i32> = match vp {
                    Some(_) => ids[g0 * k..g1 * k]
                        .iter()
                        .map(|e| load.iter().position(|x| x.0 == *e).map_or(-1, |m| m as i32))
                        .collect(),
                    None => Vec::new(),
                };
                if vp.is_some() {
                    // SAFETY: pin_pid holds R k i32; its previous async copy finished before this layer's event.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            pid.as_ptr(),
                            vd.pin_pid.p.cast::<i32>().add(g0 * k),
                            pid.len(),
                        )
                    };
                    h2d_async(
                        vd.pids.at(g0 * k * 4),
                        vd.pin_pid.p.cast::<u8>().wrapping_add(g0 * k * 4).cast(),
                        pid.len() * 4,
                        self.s,
                    )?;
                }
                let iq1r4 = self.layers[il].ty_d == 19
                    && matches!(&self.layers[il].exp, Experts::Hybrid { dev, .. } if dev[2].layout == ExpLayout::R4);
                let mut inplace = Vec::new();
                for &j in &miss {
                    match vp {
                        Some(v) if pid[j] >= 0 => {
                            self.verify_experts_pin(vd, il, g0 * k + j, n, k, ff, v)?;
                            inplace.push(j);
                        }
                        _ => self.verify_experts_at(vd, il, g0 * k + j, 1, n, k, ff, true)?,
                    }
                }
                VROW_N[17].fetch_add(inplace.len() as u64, Relaxed);
                if iq1r4 {
                    VROW_N[20].fetch_add(inplace.len() as u64, Relaxed);
                }
                if let (Some(v), true) = (vp, vpin_check() && !inplace.is_empty()) {
                    // recompute every in-place position from its slot once the copies landed; compare yd bytes
                    stream_wait(self.s, &v.done)?;
                    sync(self.s)?;
                    let mut a = vec![0u8; n * 4];
                    let mut b = vec![0u8; n * 4];
                    for &j in &inplace {
                        let o = g0 * k + j;
                        d2h(a.as_mut_ptr().cast(), vd.yd.at(o * n * 4), n * 4)?;
                        self.verify_experts_at(vd, il, o, 1, n, k, ff, true)?;
                        sync(self.s)?;
                        d2h(b.as_mut_ptr().cast(), vd.yd.at(o * n * 4), n * 4)?;
                        VROW_N[18].fetch_add(1, Relaxed);
                        if iq1r4 {
                            VROW_N[21].fetch_add(1, Relaxed);
                        }
                        if a != b {
                            let c = VROW_N[19].fetch_add(1, Relaxed);
                            if c == 0 {
                                eprintln!("ds41: TALUS_DS_VPIN_CHECK: layer {il} position {o}: in-place output differs");
                            }
                        }
                    }
                }
                VROW_N[2].fetch_add(miss.len() as u64, Relaxed);
            }
            g0 = g1;
        }
        VROW_N[1].fetch_add(1, Relaxed);
        Ok(())
    }

    /// The shared expert of the r rows (x = vd.xq, the q8 of vd.xn) -> vd.sho.
    fn verify_shared(&self, vd: &VerDec, il: usize, r: usize) -> Result<()> {
        let s = self.s as S;
        let l = &self.layers[il];
        let nsh = l.sh_gate.n_out;
        self.mvn(&l.sh_gate, vd.xq.p, vd.shg.f(), r)?;
        self.mvn(&l.sh_up, vd.xq.p, vd.shu.f(), r)?;
        // SAFETY: [r][nsh] each.
        ck(
            unsafe {
                (self.lib.ds.swiglu_clamp)(
                    vd.shg.f(),
                    vd.shu.f(),
                    vd.shh.f(),
                    (r * nsh) as c_int,
                    l.clamp_sh,
                    s,
                )
            },
            "talus_ds_swiglu_clamp",
        )?;
        self.q8(vd.shh.f(), vd.shq.p, nsh, r)?;
        self.mvn(&l.sh_down, vd.shq.p, vd.sho.f(), r)?;
        Ok(())
    }

    /// VPIN: position o's routed expert read in place from the pinned staging buffers (id = its staging index in
    /// vd.pids; plain layout, so the kernels' default variant) -> vd.yd; otherwise exactly `verify_experts_at(o, 1)`.
    #[allow(clippy::too_many_arguments)]
    fn verify_experts_pin(
        &self,
        vd: &VerDec,
        il: usize,
        o: usize,
        n: usize,
        k: usize,
        ff: usize,
        v: &VPin,
    ) -> Result<()> {
        let g0 = o / k;
        let l = &self.layers[il];
        let s = self.s as S;
        let ids = &vd.pids;
        // SAFETY: slot o of ids / y / hh / hq; x row g0; each staging projection has its own expert stride.
        unsafe {
            for product in l.gate_up_products(
                v.dptr[0],
                v.dptr[1],
                vd.yg.f().add(o * ff),
                vd.yu.f().add(o * ff),
            ) {
                ck(
                    (self.lib.ds.mmvq_ids_g)(
                        product.ty,
                        product.weight,
                        product.expert_bytes,
                        ids.i().add(o),
                        1,
                        vd.xq.at(q8b(n, g0)),
                        k as c_int,
                        product.output,
                        n as c_int,
                        ff as c_int,
                        s,
                        product.peer,
                        product.peer_output,
                        -1,
                    ),
                    "talus_ds_mmvq_ids_g gate/up (VPIN)",
                )?;
            }
            ck(
                (self.lib.ds.swiglu_clamp)(
                    vd.yg.f().add(o * ff),
                    vd.yu.f().add(o * ff),
                    vd.hh.f().add(o * ff),
                    ff as c_int,
                    l.clamp,
                    s,
                ),
                "talus_ds_swiglu_clamp",
            )?;
        }
        self.q8(vd.hh.f().wrapping_add(o * ff), vd.hq.at(q8b(ff, o)), ff, 1)?;
        // SAFETY: as above, x per slot.
        unsafe {
            ck(
                (self.lib.ds.mmvq_ids)(
                    l.ty_d,
                    v.dptr[2],
                    l.eb_d,
                    ids.i().add(o),
                    1,
                    vd.hq.at(q8b(ff, o)),
                    true,
                    vd.yd.f().add(o * n),
                    ff as c_int,
                    n as c_int,
                    s,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    -1,
                ),
                "talus_ds_mmvq_ids down (VPIN)",
            )
        }
    }

    /// VPIN, end of a verify (Ok or Err): the main stream waits for the last side-stream copies (later steps read
    /// those slots); after an error the host also drains the side stream before returning. VPIN_SLOTCHECK then reads
    /// back every slot loaded in this verify and compares it with the staged bytes.
    fn vpin_settle(&self, vd: &VerDec, failed: bool) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(v) = &vd.vpin else {
            return Ok(());
        };
        if v.pending.get() {
            stream_wait(self.s, &v.done)?;
            if failed {
                // SAFETY: own live stream.
                ckh(
                    unsafe { hip_sys::hipStreamSynchronize(v.cs) },
                    "hipStreamSynchronize",
                )?;
            }
        }
        let lg = std::mem::take(&mut *v.slog.borrow_mut());
        if lg.is_empty() || failed {
            return Ok(());
        }
        sync(self.s)?;
        let mut seen: Vec<*mut c_void> = Vec::new();
        let mut back = Vec::new();
        // the last load of a slot in this verify is what it must hold now
        for (p, want) in lg.iter().rev() {
            if seen.contains(p) {
                continue;
            }
            seen.push(*p);
            back.resize(want.len(), 0u8);
            d2h(back.as_mut_ptr().cast(), *p, want.len())?;
            VROW_N[22].fetch_add(1, Relaxed);
            if back != *want {
                let c = VROW_N[23].fetch_add(1, Relaxed);
                if c == 0 {
                    eprintln!("ds41: TALUS_DS_VPIN_SLOTCHECK: a slot loaded in this verify does not hold its staged bytes");
                }
            }
        }
        Ok(())
    }

    /// Rows g0..g1's routed experts (slot ids in vd.hids for hybrid layers, else the router ids) -> vd.yd.
    #[allow(clippy::too_many_arguments)]
    fn verify_experts(
        &self,
        vd: &VerDec,
        il: usize,
        g0: usize,
        g1: usize,
        n: usize,
        k: usize,
        ff: usize,
        hybrid: bool,
    ) -> Result<()> {
        let layer = &self.layers[il];
        if hybrid && layer.ty_gu == layer.ty_up && matches!(layer.ty_gu, 19 | 16 | 17 | 22) {
            if let Some(first) = wide_row_split(g1 - g0, k) {
                if self.lib.mmvq_ids_u144.is_some() {
                    return self.verify_experts_at(vd, il, g0 * k, (g1 - g0) * k, n, k, ff, hybrid);
                }
                self.verify_experts_at(vd, il, g0 * k, first * k, n, k, ff, hybrid)?;
                return self.verify_experts_at(
                    vd,
                    il,
                    (g0 + first) * k,
                    (g1 - g0 - first) * k,
                    n,
                    k,
                    ff,
                    hybrid,
                );
            }
        }
        self.verify_experts_at(vd, il, g0 * k, (g1 - g0) * k, n, k, ff, hybrid)
    }

    /// Routed-expert positions o..o + ns (position s = row s / k, routed slot s % k; o and o + ns on any boundary when
    /// ns <= the rest of o's row, else whole rows) -> vd.yd. Each position's output depends only on its own id, its x row
    /// and the weights (TALUS_DS_VSPLIT recomputes single positions with this).
    #[allow(clippy::too_many_arguments)]
    fn verify_experts_at(
        &self,
        vd: &VerDec,
        il: usize,
        o: usize,
        ns: usize,
        n: usize,
        k: usize,
        ff: usize,
        hybrid: bool,
    ) -> Result<()> {
        let g0 = o / k;
        let l = &self.layers[il];
        let s = self.s as S;
        let (wg, wu, wd, ver) = match &l.exp {
            Experts::Resident { gate, up, down } => (gate.ptr, up.ptr, down.ptr, down.ids_ver()),
            Experts::Hybrid { dev, .. } => (dev[0].ptr, dev[1].ptr, dev[2].ptr, dev[2].ids_ver()),
            _ => return Err(bad("verify_dec: streamed expert layer".into())),
        };
        let ids = if hybrid { &vd.hids } else { &vd.ids };
        // x row of local position i is g0 + i / k: a range that starts mid-row must stay inside that row
        debug_assert!(o % k == 0 || o % k + ns <= k);
        use std::sync::atomic::Ordering::Relaxed;
        // the union kernel's types and position limit (ds_mmvq_ids_union); anything else keeps the shipped call
        let uty = |t: c_int| matches!(t, 19 | 16 | 17 | 22);
        let wide_shape = hybrid && o % k == 0 && l.ty_gu == l.ty_up && uty(l.ty_gu);
        let merged =
            wide_shape && k == 6 && (97..=144).contains(&ns) && self.lib.mmvq_ids_u144.is_some();
        let narrow = wide_shape && (65..=96).contains(&ns) && self.lib.mmvq_ids_u96.is_some();
        let wide = merged || narrow;
        let un = if merged {
            self.lib.mmvq_ids_u144
        } else if narrow {
            self.lib.mmvq_ids_u96
        } else if vunion_on() && ns > 1 && l.ty_gu == l.ty_up {
            if self.lib.mmvq_ids_u.is_none() {
                VROW_N[26].fetch_add(1, Relaxed);
                None
            } else if ns > 64 || !uty(l.ty_gu) {
                VROW_N[27].fetch_add(1, Relaxed);
                None
            } else {
                self.lib.mmvq_ids_u
            }
        } else {
            None
        };
        let chunks = ids_chunks(ns, k, vids_split_on());
        let shadow_chunks: &[(usize, usize)] = if wide { &chunks } else { &[(0, ns)] };
        let shadow_enabled = if wide { wide_union_check() } else { vk_check() };
        // VUNION shadow compare on its own counters ([28] / [29]; vk_cmp's [9] / [10] are shared with every stage-2 check)
        let ucmp = |a: *const f32, b: *const f32, bytes: usize, what: &str| -> Result<()> {
            sync(self.s)?;
            let mut x = vec![0u8; bytes];
            let mut y = vec![0u8; bytes];
            d2h(x.as_mut_ptr().cast(), a.cast(), bytes)?;
            d2h(y.as_mut_ptr().cast(), b.cast(), bytes)?;
            VROW_N[28].fetch_add(1, Relaxed);
            let differs = if wide {
                // Both paths skip negative IDs. Their output storage for those slots may hold earlier values.
                let mut active_ids = vec![0_i32; ns];
                d2h(active_ids.as_mut_ptr().cast(), ids.at(o * 4).cast(), ns * 4)?;
                let bytes_per_slot = bytes / ns;
                x.chunks_exact(bytes_per_slot)
                    .zip(y.chunks_exact(bytes_per_slot))
                    .zip(active_ids)
                    .any(|((stock, candidate), id)| id >= 0 && stock != candidate)
            } else {
                x != y
            };
            if differs {
                let c = VROW_N[29].fetch_add(1, Relaxed);
                if c < 20 {
                    eprintln!(
                        "ds41 VUNION CHECK mismatch: {what} layer {il} positions {o}..{}",
                        o + ns
                    );
                }
                if wide {
                    return Err(bad(format!(
                        "wide union shadow mismatch on {what} at layer {il}"
                    )));
                }
            }
            Ok(())
        };
        let mut un_gu = false;
        let uscr = vd.uscr.i();
        if let Some(u) = un {
            // SAFETY: as the shipped call below; uscr holds one count and eight positions per slot at the selected capacity.
            let rc = unsafe {
                u(
                    l.ty_gu,
                    wg,
                    l.eb_gu,
                    ids.i().add(o),
                    ns as c_int,
                    vd.xq.at(q8b(n, g0)),
                    true,
                    k as c_int,
                    vd.yg.f().add(o * ff),
                    n as c_int,
                    ff as c_int,
                    s,
                    wu,
                    vd.yu.f().add(o * ff),
                    uscr,
                )
            };
            if rc != 0 {
                // the entry refused the call: run the shipped one below
                VROW_N[27].fetch_add(1, Relaxed);
            } else {
                un_gu = true;
                if merged {
                    MERGED_R24_CALLS.fetch_add(1, Relaxed);
                }
                VROW_N[24].fetch_add(1, Relaxed);
                if shadow_enabled {
                    let (sg, su) = (vd.ush.f(), vd.ush.f().wrapping_add(ns * ff));
                    // SAFETY: the shipped call into the shadow, same inputs.
                    for &(c, m) in shadow_chunks {
                        ck(
                            unsafe {
                                (self.lib.ds.mmvq_ids_g)(
                                    l.ty_gu,
                                    wg,
                                    l.eb_gu,
                                    ids.i().add(o + c),
                                    m as c_int,
                                    vd.xq.at(q8b(n, g0 + c / k)),
                                    k as c_int,
                                    sg.add(c * ff),
                                    n as c_int,
                                    ff as c_int,
                                    s,
                                    wu,
                                    su.add(c * ff),
                                    -1,
                                )
                            },
                            "talus_ds_mmvq_ids_g gate/up (VUNION shadow)",
                        )?;
                    }
                    ucmp(sg, vd.yg.f().wrapping_add(o * ff), ns * ff * 4, "gate")?;
                    ucmp(su, vd.yu.f().wrapping_add(o * ff), ns * ff * 4, "up")?;
                }
            }
        }
        if chunks.len() > 1 {
            VIDS_SPLIT_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for &(c, m) in chunks.iter().filter(|_| !un_gu) {
            let p = o + c;
            // SAFETY: slots p..p + m of ids / y; x rows from p / k (a later chunk starts on a row boundary).
            unsafe {
                for product in
                    l.gate_up_products(wg, wu, vd.yg.f().add(p * ff), vd.yu.f().add(p * ff))
                {
                    ck(
                        (self.lib.ds.mmvq_ids_g)(
                            product.ty,
                            product.weight,
                            product.expert_bytes,
                            ids.i().add(p),
                            m as c_int,
                            vd.xq.at(q8b(n, g0 + c / k)),
                            k as c_int,
                            product.output,
                            n as c_int,
                            ff as c_int,
                            s,
                            product.peer,
                            product.peer_output,
                            -1,
                        ),
                        "talus_ds_mmvq_ids_g gate/up",
                    )?;
                }
            }
        }
        // SAFETY: slots o..o + ns of yg / yu / hh.
        unsafe {
            ck(
                (self.lib.ds.swiglu_clamp)(
                    vd.yg.f().add(o * ff),
                    vd.yu.f().add(o * ff),
                    vd.hh.f().add(o * ff),
                    (ns * ff) as c_int,
                    l.clamp,
                    s,
                ),
                "talus_ds_swiglu_clamp",
            )?;
        }
        self.q8(vd.hh.f().wrapping_add(o * ff), vd.hq.at(q8b(ff, o)), ff, ns)?;
        // VUNION down: plain layout only (the R4 layout runs the shipped variant 5)
        let und = un.filter(|_| ver == -1 && uty(l.ty_d));
        if un.is_some() && und.is_none() {
            VROW_N[if ver == -1 { 27 } else { 25 }].fetch_add(1, Relaxed);
        }
        let mut un_d = false;
        if let Some(u) = und {
            let reuse = if wide && un_gu && wide_union_reuse_on() {
                if merged {
                    self.lib.mmvq_ids_u144_reuse
                } else {
                    self.lib.mmvq_ids_u96_reuse
                }
            } else {
                None
            };
            let u = reuse.unwrap_or(u);
            // SAFETY: as the shipped call below; x per slot (x_group 1).
            // The successful wide gate/up call built this table from the same IDs on this stream.
            // The intervening kernels operate on activations and leave uscr untouched.
            let rc = unsafe {
                u(
                    l.ty_d,
                    wd,
                    l.eb_d,
                    ids.i().add(o),
                    ns as c_int,
                    vd.hq.at(q8b(ff, o)),
                    true,
                    1,
                    vd.yd.f().add(o * n),
                    ff as c_int,
                    n as c_int,
                    s,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    uscr,
                )
            };
            if rc != 0 {
                VROW_N[27].fetch_add(1, Relaxed);
            } else {
                un_d = true;
                if reuse.is_some() {
                    WIDE_UNION_REUSED.fetch_add(1, Relaxed);
                }
                VROW_N[24].fetch_add(1, Relaxed);
                VROW_N[30].fetch_add(1, Relaxed);
                if shadow_enabled {
                    let sd = vd.ush.f();
                    // SAFETY: the shipped call into the shadow, same inputs.
                    for &(c, m) in shadow_chunks {
                        ck(
                            unsafe {
                                (self.lib.ds.mmvq_ids)(
                                    l.ty_d,
                                    wd,
                                    l.eb_d,
                                    ids.i().add(o + c),
                                    m as c_int,
                                    vd.hq.at(q8b(ff, o + c)),
                                    true,
                                    sd.add(c * n),
                                    ff as c_int,
                                    n as c_int,
                                    s,
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    ver,
                                )
                            },
                            "talus_ds_mmvq_ids down (VUNION shadow)",
                        )?;
                    }
                    ucmp(sd, vd.yd.f().wrapping_add(o * n), ns * n * 4, "down")?;
                }
            }
        }
        if un_d {
            return Ok(());
        }
        for &(c, m) in &chunks {
            let p = o + c;
            // SAFETY: as above, x per slot.
            ck(
                unsafe {
                    (self.lib.ds.mmvq_ids)(
                        l.ty_d,
                        wd,
                        l.eb_d,
                        ids.i().add(p),
                        m as c_int,
                        vd.hq.at(q8b(ff, p)),
                        true,
                        vd.yd.f().add(p * n),
                        ff as c_int,
                        n as c_int,
                        s,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        ver,
                    )
                },
                "talus_ds_mmvq_ids down",
            )?;
        }
        Ok(())
    }

    /// Keep the first `keep` rows of the last `verify_dec` (0 = back to before it): the state is then `keep` decodes.
    pub fn verify_keep(&mut self, keep: usize) -> Result<()> {
        let Some(vd) = self.vd.as_mut() else {
            return Err(bad("verify_keep: no verify".into()));
        };
        let Some((t0, r, old)) = vd.open.take() else {
            return Err(bad("verify_keep: no open verify".into()));
        };
        if keep > r || self.pos != t0 + r {
            return Err(bad(format!(
                "verify_keep: keep {keep} of {r} rows at position {} (verify at {t0})",
                self.pos
            )));
        }
        self.remote_keep(keep, t0 + r)?;
        if verify_res_trace_on() {
            eprintln!("ds41 vres: keep {t0} {r} {keep}");
        }
        if keep < r {
            let vd = self.vd.take().unwrap();
            let res = self.vd_rollback(&vd, t0, r, keep, &old);
            self.vd = Some(vd);
            res?;
        }
        // DSpark P2: only the kept rows enter the drafter ring (nothing to roll back)
        if let Some(g) = &self.dsp {
            for i in 0..keep {
                self.dsp_push_ver(g, i, t0 + i)?;
            }
        }
        Ok(())
    }

    fn vd_rollback(
        &mut self,
        vd: &VerDec,
        t0: usize,
        r: usize,
        keep: usize,
        old: &[i64],
    ) -> Result<()> {
        let hp = &self.hp;
        let (lat, cs) = (hp.head_dim, hp.head_dim + hp.idx_dim);
        sync(self.s)?;
        for ((_, l), vl) in self.layers.iter().zip(&vd.lay) {
            for i in keep..r {
                let c0 = (t0 + i) % NRAW;
                d2d_async(
                    l.kc.at(c0 * lat * 2),
                    vl.kc.at(i * lat * 2),
                    lat * 2,
                    self.s,
                )?;
            }
            if let (Some(c), Some((cslot, ring))) = (&l.comp, &vl.c) {
                let j0 = t0 / c.ratio;
                for i in keep..r {
                    let t = t0 + i;
                    if (t + 1) % c.ratio == 0 && t / c.ratio < c.c_rows {
                        let j = t / c.ratio;
                        d2d_async(
                            c.c.at(j * cs * 2),
                            cslot.at((j - j0) * cs * 2),
                            cs * 2,
                            self.s,
                        )?;
                    }
                }
                let o = keep * (c.ring_k.bytes + c.ring_g.bytes);
                d2d_async(c.ring_k.p, ring.at(o), c.ring_k.bytes, self.s)?;
                d2d_async(
                    c.ring_g.p,
                    ring.at(o + c.ring_k.bytes),
                    c.ring_g.bytes,
                    self.s,
                )?;
            }
        }
        sync(self.s)?;
        for i in keep..r {
            self.cell_pos[(t0 + i) % NRAW] = old[i];
        }
        self.hist.truncate(self.hist.len() - (r - keep));
        self.pos = t0 + keep;
        Ok(())
    }

    /// TALUS_DS_VERIFY_DEC: per row count R, (verify calls, mean wall ms).
    pub fn verify_dec_stats(&self) -> Vec<(usize, u64, f64)> {
        self.vd.as_ref().map_or_else(Vec::new, |v| {
            v.t.iter()
                .enumerate()
                .filter(|(_, x)| x.0 > 0)
                .map(|(r, x)| (r, x.0, x.1 * 1e3 / x.0 as f64))
                .collect()
        })
    }
}

impl Ds41Engine {
    /// TALUS_DS_VIDX: layer il's indexer over the r verify rows (after `CorePhase::IdxPre` for each): one lidx_b over
    /// the rows' q / w (keys read once, each row its own n_kv and its mask row at i * row in the ratio's block), then
    /// one topk_b into each row's selection (sel + i topk).
    fn vidx_batch(&self, vd: &VerDec, il: usize, t0: usize, r: usize, topk: usize) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let hp = &self.hp;
        let l = &self.layers[il];
        let x = l.idx.as_ref().unwrap();
        let (lat, ih, id) = (hp.head_dim, hp.idx_heads, hp.idx_dim);
        let cs = lat + id;
        let vis: Vec<Vis> = (0..r).map(|i| self.vis(l.ratio, t0 + i)).collect();
        if vis.iter().all(|v| v.nc == 0) {
            return Ok(());
        }
        let csrc = self.layers[hp.kv_source_of(il).unwrap()]
            .comp
            .as_ref()
            .unwrap();
        let (blk, rh) = vd
            .cblk
            .iter()
            .find(|(q, _, _)| *q == l.ratio)
            .map(|(_, d, rh)| (d.p, *rh))
            .unwrap();
        let nc: Vec<c_int> = vis.iter().map(|v| v.nc as c_int).collect();
        let ks: Vec<c_int> = vis.iter().map(|v| v.ks as c_int).collect();
        let moff: Vec<c_int> = (0..r).map(|i| (i * rh) as c_int).collect();
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        // SAFETY: r rows: q [ih id], w [ih], C rows [nc][cs] f16 (keys at +lat), mask block rows [rh] at moff,
        // scores [r][rh]; nc / moff are copied into the kernel arguments.
        ck(
            unsafe {
                (self.lib.ds.lidx_b)(
                    vd.iq.f(),
                    (ih * id) as i64,
                    csrc.c.at(lat * 2),
                    cs as c_int,
                    vd.iw.f(),
                    ih as i64,
                    wscale,
                    blk,
                    moff.as_ptr(),
                    vd.isc.f(),
                    rh as i64,
                    ih as c_int,
                    nc.as_ptr(),
                    r as c_int,
                    self.s as _,
                )
            },
            "talus_ds_lidx_b",
        )?;
        // SAFETY: scores [r][rh] -> ids at sel + i topk (the selection holds R rows, vd_alloc).
        ck(
            unsafe {
                (self.lib.ds.topk_b)(
                    vd.isc.f(),
                    rh as i64,
                    x.sel.i(),
                    topk as i64,
                    nc.as_ptr(),
                    ks.as_ptr(),
                    r as c_int,
                    self.s as _,
                )
            },
            "talus_ds_topk_b",
        )?;
        VIDX_N[0].fetch_add(1, Relaxed);
        VIDX_N[1].fetch_add(r as u64, Relaxed);
        VIDX_N[2].fetch_max(vis.iter().map(|v| v.nc as u64).max().unwrap_or(0), Relaxed);
        Ok(())
    }

    /// TALUS_DS_VIDX_DUMP: row i's indexer scores, selected ids and mask row (as the indexer read them) as hashes.
    /// `batched`: the scores are in the VIDX rows (else the layer's single-token buffer, right after row i's core).
    fn vidx_dump(
        &self,
        vd: &VerDec,
        il: usize,
        t0: usize,
        r: usize,
        i: usize,
        batched: bool,
    ) -> Result<()> {
        use std::io::Write;
        use std::sync::atomic::Ordering::Relaxed;
        let l = &self.layers[il];
        let Some(x) = l.idx.as_ref() else {
            return Ok(());
        };
        let v = self.vis(l.ratio, t0 + i);
        if v.nc == 0 {
            return Ok(());
        }
        let (blk, rh) = vd
            .cblk
            .iter()
            .find(|(q, _, _)| *q == l.ratio)
            .map(|(_, d, rh)| (d, *rh))
            .unwrap();
        let topk = self.hp.idx_topk;
        sync(self.s)?;
        let mut sc = vec![0u8; v.nc * 4];
        let src = if batched {
            vd.isc.at(i * rh * 4)
        } else {
            x.sc.p
        };
        d2h(sc.as_mut_ptr().cast(), src, v.nc * 4)?;
        let mut ids = vec![0u8; v.ks * 4];
        d2h(ids.as_mut_ptr().cast(), x.sel.at(i * topk * 4), v.ks * 4)?;
        let mut m = vec![0u8; v.nc * 2];
        d2h(m.as_mut_ptr().cast(), blk.at(i * rh * 2), v.nc * 2)?;
        let zeros = m.chunks(2).filter(|h| h[0] == 0 && h[1] == 0).count();
        let line = format!(
            "t0 {t0} R {r} layer {il} row {i} nc {} ks {} nv {} moff {} mask_zeros {zeros} sc {:016x} ids {:016x} mask {:016x}\n",
            v.nc,
            v.ks,
            v.nv,
            i * rh,
            fnv64(&sc),
            fnv64(&ids),
            fnv64(&m)
        );
        if let Some(w) = VIDX_DUMP.lock().unwrap().as_mut() {
            w.write_all(line.as_bytes())
                .map_err(|e| bad(format!("vidx dump: {e}")))?;
        }
        VIDX_N[3].fetch_add(1, Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ids_chunks, parse_rows, vsplit_plan, VSplit, VERIFY_KERNEL_COLS, VERIFY_MAX_ROWS};

    #[test]
    fn experimental_wide_split_keeps_whole_rows() {
        assert_eq!(parse_rows(Some("24"), false), 16);
        assert_eq!(parse_rows(Some("24"), true), 24);
        assert_eq!(parse_rows(None, true), 8);
        assert_eq!(super::wide_row_split(16, 6), None);
        assert_eq!(super::wide_row_split(24, 4), None);
        assert_eq!(super::wide_row_split(25, 6), None);
        for rows in 17..=24 {
            let first = super::wide_row_split(rows, 6).unwrap();
            assert!((11..=16).contains(&first));
            let second = rows - first;
            assert!((1..=16).contains(&second));
            if rows >= 22 {
                assert!((11..=16).contains(&second));
            }
            let offsets: Vec<_> = (0..first * 6).chain(first * 6..rows * 6).collect();
            assert_eq!(offsets, (0..rows * 6).collect::<Vec<_>>());
        }
    }
    #[test]
    fn verify_rows_env_rule() {
        // unset / empty / junk = the shipped 8-row cap; opt-in 9..=16; never below 8 or above the array bound
        for v in [None, Some(""), Some("x"), Some("8"), Some("0"), Some("3")] {
            assert_eq!(parse_rows(v, false), 8, "{v:?}");
        }
        assert_eq!(parse_rows(Some("12"), false), 12);
        assert_eq!(parse_rows(Some(" 16 "), false), 16);
        assert_eq!(parse_rows(Some("64"), false), 16);
    }

    #[test]
    fn ids_chunks_whole_rows_within_pair_limit() {
        for k in [1usize, 5, 6, 8] {
            for r in 1..=VERIFY_MAX_ROWS {
                let ns = r * k;
                assert_eq!(ids_chunks(ns, k, false), vec![(0, ns)]);
                let c = ids_chunks(ns, k, true);
                let mut at = 0;
                for &(o, m) in &c {
                    assert!(o == at && m > 0 && m <= 64 && o % k == 0);
                    at += m;
                }
                assert_eq!(at, ns);
                assert_eq!(c.len() == 1, ns <= 64);
            }
        }
        assert_eq!(ids_chunks(96, 6, true), vec![(0, 60), (60, 36)]);
    }

    #[test]
    fn column_chunks_cover_every_row_once() {
        // the launch loop of mvn / out_a / router: columns c0..c0 + nc, nc <= 8, together exactly 0..r
        for r in 1..=VERIFY_MAX_ROWS {
            let (mut c0, mut seen) = (0, vec![0u8; r]);
            while c0 < r {
                let nc = (r - c0).min(VERIFY_KERNEL_COLS);
                (c0..c0 + nc).for_each(|c| seen[c] += 1);
                c0 += nc;
            }
            assert!(seen.iter().all(|&n| n == 1), "r {r}");
        }
    }

    #[test]
    fn vsplit_plan_cases() {
        // 2 rows x k=3: experts 5 and 9 are loaded (misses); 9 appears twice (two positions share the miss)
        let gids = [1, 5, 9, 2, 9, 3];
        let sid = [10, 40, 41, 11, 41, 12];
        let load = [(5, 40), (9, 41)];
        let VSplit::Split { miss, hid } = vsplit_plan(&gids, &sid, &load) else {
            panic!()
        };
        assert_eq!(miss, vec![1, 2, 4]);
        assert_eq!(
            hid,
            vec![10, 10, 10, 11, 10, 12],
            "misses point at the first hit slot, hits keep theirs"
        );
        // nothing loaded: today's path
        assert_eq!(vsplit_plan(&gids, &sid, &[]), VSplit::Off);
        // every position misses
        assert_eq!(
            vsplit_plan(&[5, 9, 5], &[40, 41, 40], &load),
            VSplit::AllMiss
        );
    }

    use super::ring_runs;

    #[test]
    fn ring_runs_wrap() {
        assert_eq!(ring_runs(10, 4), vec![(10, 4, 0)]);
        assert_eq!(ring_runs(254, 4), vec![(254, 2, 0), (0, 2, 2)]);
        assert_eq!(ring_runs(256, 1), vec![(0, 1, 0)]);
    }

    /// VCHAIN's batched raw-ring write: every start offset and R 1..=8, including every forced wrap
    /// (t0 % 256 > 256 - R): the runs write each row's cell (t0 + i) % NRAW exactly once, each run contiguous
    /// inside the ring, split exactly at the wrap (at most two runs).
    #[test]
    fn ring_runs_forced_wrap_every_offset() {
        use super::NRAW;
        let mut wraps = 0;
        for t0 in 0..3 * NRAW {
            for r in 1..=8usize {
                let runs = ring_runs(t0, r);
                let wrap = t0 % NRAW > NRAW - r;
                assert_eq!(runs.len(), if wrap { 2 } else { 1 }, "t0 {t0} r {r}");
                wraps += usize::from(wrap);
                let mut cell = vec![usize::MAX; r];
                for &(c0, n, i) in &runs {
                    assert!(
                        n > 0 && c0 + n <= NRAW,
                        "t0 {t0} r {r}: run ({c0}, {n}) leaves the ring"
                    );
                    for k in 0..n {
                        assert_eq!(cell[i + k], usize::MAX, "row written twice");
                        cell[i + k] = c0 + k;
                    }
                }
                for (i, &c) in cell.iter().enumerate() {
                    assert_eq!(c, (t0 + i) % NRAW, "t0 {t0} r {r} row {i}");
                }
            }
        }
        assert_eq!(wraps, 3 * (1..=8).map(|r| r - 1).sum::<usize>());
    }
}
