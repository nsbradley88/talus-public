//! DS41 M3 decode engine: one token at a time through the M2/M3 kernels (each checked bitwise against llama.cpp b11972
//! one-token dumps by its tp_bench port: dsattn, dsidx, dsmoe, dsengram, dsdense). The per-token order is the
//! llama.cpp deepseek41 graph (mHC single-pass mixes, Engram before the mixes, compressed KV + lightning-indexer top-k
//! gather, routed + shared experts, final unfused collapse).
//!
//! Memory: every non-expert tensor is device-resident; routed experts of layers < `cut` too (`upload_experts`, IQ1_S
//! down in the R4 layout). Layers >= `cut` stage their k routed experts per token (pread of the selected slices into
//! k-slot device buffers, ids 0..k, plain layout) - an M3 stand-in for the design's Mode 0 (CPU experts) until the M4
//! expert store. The cut is picked from MemAvailable minus a reserve unless given.
//! TALUS_DS_STREAM_STRIDE=s (M3 staging only) streams the same number of layers spread every s-th layer down from the
//! last instead of the top suffix, so prefill's read-ahead (TALUS_DS_PF_OVL) refills between them. Unset, it and the
//! read-ahead depth come from `pf_auto` on the M3 staging path (0 = off; TALUS_DS_PF_AUTO=0 turns the auto pick off).
#![allow(clippy::too_many_arguments)]

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use talus_core_api::{CoreError, QuantType, Result};

use super::deq;
use super::engram;
use super::ffi::*;
use super::hparams::Ds41Hparams;
use super::upload::{upload_experts, DevExperts, ExpLayout};
use super::weights::{Ds41Catalog, Role, TensorLoc};

#[path = "dspark_gpu.rs"]
mod dspark_gpu;
#[path = "prefill.rs"]
mod prefill;
#[path = "state.rs"]
mod state;
#[path = "verify.rs"]
mod verify;
pub use prefill::{PF_AC_NAMES, PF_FFN0, PF_FFN_N, PF_PROF_NAMES};
pub use state::{LightSnap, Snapshot};
pub use verify::{
    verify_dec_asked, verify_dec_on, verify_rows, vidx_line, vpin_fail_line, vrow_line,
    vunion_fail_line, VERIFY_MAX_ROWS,
};
#[path = "cluster.rs"]
mod cluster;
pub use cluster::{default_split, serve_worker, stage_split_check};

/// Inputs / outputs of one token's attention core (see `attn_core`).
struct CoreP {
    xn: *const f32,
    qr: *const f32,
    qb: *const f32,
    kvr: *const f32,
    /// raw-cell mask [NRAW] f16, followed by room for the gathered rows' mask
    mask: *mut c_void,
    /// element offset of this token's selection in the indexer `sel` buffers
    sel_off: usize,
    /// compressed-row mask (None: the decode cmask of the layer's ratio)
    cmask: Option<*mut c_void>,
    der: *mut f32,
    /// batched prefill FA (`defer`): rope q into `q` and gather the selected rows into `ksel` (instead of the shared
    /// `self.q` and the layer's kc tail), then stop before the FA; the caller runs FA + rope back for the group
    defer: Option<(*mut f32, *mut c_void)>,
    /// prefill TALUS_DS_PF_BFB: this token's BF16 projections already computed for the chunk (instead of the
    /// per-token bf16_mv): compressor kv / gate rows [head_dim], indexer q_b row [idx_heads idx_dim], weights [idx_heads]
    pre: Option<PreRows>,
    /// TALUS_DS_VIDX (verify rows share one indexer key read): which part of the core runs
    phase: CorePhase,
    /// TALUS_DS_VCHAIN (verify rank 1a): q rope (into `defer.0`), kv rms / rope and the raw-ring f16 write already
    /// ran for all verify rows in one launch each; the core skips them
    chain: bool,
}

/// `attn_core` phases. `Full`: everything (decode, prefill, the VIDX=0 verify). With VIDX the verify runs `IdxPre`
/// for every row (the compressor step, then the indexer q (roped) and weights into the given rows), one batched
/// lidx_b / topk_b over the rows, then `Post` per row (q / raw-KV, gather, FA: everything but the compressor step and
/// the indexer). The compressor step only writes the rings / compressed cache, which q rope and the raw-KV write
/// don't touch, so moving it first changes no value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CorePhase {
    Full,
    IdxPre { iq: *mut f32, iw: *mut f32 },
    Post,
}

#[derive(Clone, Copy)]
struct PreRows {
    ck: *const f32,
    cg: *const f32,
    iqr: *const f32,
    iw: *const f32,
}
use talus_xstore::ring::PHASE_DECODE;

/// Raw (uncompressed) KV ring cells per layer (llama.cpp's SWA cache size for window 128 at ubatch 1).
pub const NRAW: usize = 256;

fn bad(reason: String) -> CoreError {
    CoreError::InvalidArgument { reason }
}

/// Owned device buffer.
struct Dev {
    p: *mut c_void,
    bytes: usize,
}

impl Dev {
    fn new(bytes: usize) -> Result<Dev> {
        let p = dev_alloc(bytes.max(64))?;
        memset(p, 0, bytes.max(64))?;
        Ok(Dev { p, bytes })
    }
    fn f(&self) -> *mut f32 {
        self.p.cast()
    }
    fn i(&self) -> *mut i32 {
        self.p.cast()
    }
    fn at(&self, off_bytes: usize) -> *mut c_void {
        debug_assert!(off_bytes <= self.bytes);
        // SAFETY: inside the allocation (checked in debug).
        unsafe { self.p.cast::<u8>().add(off_bytes).cast() }
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        dev_free(self.p);
    }
}

/// Pinned host buffer.
struct Pinned {
    p: *mut c_void,
    bytes: usize,
}

impl Pinned {
    fn new(bytes: usize) -> Result<Pinned> {
        Ok(Pinned {
            p: host_alloc_pinned(bytes.max(64))?,
            bytes,
        })
    }
    fn slice(&mut self) -> &mut [u8] {
        // SAFETY: owned pinned allocation of `bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.p.cast(), self.bytes) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        host_free(self.p);
    }
}

/// TALUS_DS_RES_PF (default 1; `0` is the kill switch): 1 = a partly resident layer's staging slots keep the experts they last held (a miss that repeats
/// on the next token is not read again); 2 = also prefetch layer L+1's predicted misses (its router on layer L's FFN
/// input) on a read pool while layer L's MoE and layer L+1's attention run. Bitwise: only where the bytes come from.
/// Decode only: prefill streams non-resident experts through its own `pp.stg` and never reads `res_pf` / `res_held` or
/// writes the hybrid staging slots, so held slots stay valid across a prefill and prefill runs the same code at any level.
fn res_pf_level() -> u8 {
    std::env::var("TALUS_DS_RES_PF")
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok())
        .unwrap_or(1)
        .min(2)
}

/// Completion of one batch of pool reads.
struct ReadBatch {
    left: std::sync::Mutex<(usize, Option<String>)>,
    cv: std::sync::Condvar,
}

impl ReadBatch {
    fn wait(&self) -> Result<()> {
        let mut g = self.left.lock().unwrap();
        while g.0 > 0 {
            g = self.cv.wait(g).unwrap();
        }
        match g.1.take() {
            Some(e) => Err(bad(e)),
            None => Ok(()),
        }
    }
}

struct ReadJob {
    shard: usize,
    off: u64,
    /// pinned host destination (address; outlives the job: the batch is waited for before the buffer is reused/freed)
    dst: usize,
    len: usize,
    batch: std::sync::Arc<ReadBatch>,
}

/// A few threads reading GGUF ranges into pinned memory in the background (own file handles).
struct ReadPool {
    tx: Option<std::sync::mpsc::Sender<ReadJob>>,
    th: Vec<std::thread::JoinHandle<()>>,
}

impl ReadPool {
    fn new(files: &[File], n: usize) -> Result<ReadPool> {
        let fs = std::sync::Arc::new(
            files
                .iter()
                .map(|f| f.try_clone())
                .collect::<std::io::Result<Vec<File>>>()
                .map_err(|e| bad(format!("read pool: {e}")))?,
        );
        let (tx, rx) = std::sync::mpsc::channel::<ReadJob>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let th = (0..n)
            .map(|_| {
                let (fs, rx) = (fs.clone(), rx.clone());
                std::thread::spawn(move || loop {
                    let job = match rx.lock().unwrap().recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    };
                    // SAFETY: dst is a live pinned buffer of >= len bytes, written only by this job until it completes.
                    let out =
                        unsafe { std::slice::from_raw_parts_mut(job.dst as *mut u8, job.len) };
                    let r = fs[job.shard].read_exact_at(out, job.off);
                    let mut g = job.batch.left.lock().unwrap();
                    if let Err(e) = r {
                        g.1.get_or_insert(format!("prefetch read: {e}"));
                    }
                    g.0 -= 1;
                    if g.0 == 0 {
                        job.batch.cv.notify_all();
                    }
                })
            })
            .collect();
        Ok(ReadPool { tx: Some(tx), th })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        self.tx = None;
        for h in self.th.drain(..) {
            let _ = h.join();
        }
    }
}

/// The staging slot of each miss: an expert still held from the previous token keeps its slot (`keep`); the rest take
/// the free slots in order. Returns (slot per miss, whether it must be loaded).
fn res_slots(miss: &[i32], held: &[i32], keep: bool) -> Vec<(usize, bool)> {
    let mut used = vec![false; held.len()];
    let mut out = vec![(usize::MAX, true); miss.len()];
    if keep {
        for (m, &e) in miss.iter().enumerate() {
            if let Some(p) = held.iter().position(|&h| h == e) {
                used[p] = true;
                out[m] = (p, false);
            }
        }
    }
    for o in out.iter_mut().filter(|o| o.1) {
        let p = (0..held.len()).find(|&p| !used[p]).unwrap();
        used[p] = true;
        o.0 = p;
    }
    out
}

/// Default-on switch: unset or anything but `0` = on, `0` = off (the kill switch).
pub(super) fn env_default_on(v: Option<&str>) -> bool {
    v.is_none_or(|s| s.trim() != "0")
}

/// TALUS_DS_XCACHE (DEFAULT ON since Talus 2.0; `=0` = static ring, the earlier behaviour;
/// built after a cache simulation: per-layer LRU over
/// today's slots gives more hits than the static ring): a hybrid layer's whole device buffer (the n_res resident
/// slots + the k staging slots) becomes one LRU cache of experts. A decode miss loads into the layer's least recently used
/// slot (never one this call already uses) and the slot map follows; hits refresh their slot. Bytes in a slot are exactly
/// an upload's (same staging copy + R4 repack), so output is unchanged. Prefill only reads the map (it never loads into
/// slots, so it can't evict decode's experts); RES_PF=2 keeps the static ring (xcache off there).
fn xcache_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_default_on(std::env::var("TALUS_DS_XCACHE").ok().as_deref()))
}

/// TALUS_DS_XCACHE_WARM (with the cache; default 0, opt-in diagnostics: no level helped): demote on evict. An expert evicted from a slot is handed to
/// the kernel page cache (posix_fadvise WILLNEED on its three tensor ranges, from a background thread) so a later miss on
/// it reads from memory, not the drive. 1 = evicted startup picks only (their pages left the page cache long ago;
/// xcache misses came 79 % from disk vs 25 % static), 2 = every evicted expert. 3 = the opposite (exclusive caching): once
/// a miss is read into its slot, POSIX_FADV_DONTNEED drops its pages so a VRAM-held expert does not also push other hot
/// file pages (Engram, the non-resident tail) out of the page cache (WARM 1/2 raised disk reads). Hints only.
fn xcache_warm() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TALUS_DS_XCACHE_WARM")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
            .min(3)
    })
}

/// TALUS_DS_XCACHE_VPROT (with the cache; DEFAULT ON since the 2026-11-19 ship, `=0` = full LRU on verify calls too):
/// option (b), gate the cache by step type. A PLD verify
/// call (many rows, high acceptance = most of an edit-like decode) may only replace the k staging-region slots (static-
/// ring behaviour: its misses stay the page-cache-warm non-resident tail), plain decode steps keep the full per-layer LRU.
/// When acceptance is low PLD cools off into plain steps, so the cache adapts there (chat-like). The cache costs
/// edit some speed (cold long-reuse misses on the verify path) while chat gains more. Placement only: bitwise.
fn xcache_vprot() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_default_on(std::env::var("TALUS_DS_XCACHE_VPROT").ok().as_deref()))
}

extern "C" {
    fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
}
const POSIX_FADV_WILLNEED: c_int = 3;
const POSIX_FADV_DONTNEED: c_int = 4;

/// Per hybrid layer: the expert in each slot (-1 empty), the slot's last use (0 = never) and which experts were the
/// startup picks.
struct XcLayer {
    owner: Vec<i32>,
    stamp: Vec<u64>,
    seed: Vec<bool>,
}

/// LRU slot choice for one call: (slot per routed id, loads as (expert, slot)). `slot` is the layer's expert -> slot map
/// (updated), `xl` its owners / stamps, `now` this call's stamp (> every earlier one). Hits are stamped first, so a victim is
/// never a slot this call reads; misses beyond the free (unstamped-this-call) slots are an error (callers keep <= k).
fn xc_pick(
    slot: &mut [i32],
    xl: &mut XcLayer,
    ids: &[i32],
    now: u64,
    evicted: &mut Vec<i32>,
    lo: usize,
) -> std::result::Result<(Vec<i32>, Vec<(i32, usize)>), String> {
    for &e in ids {
        if e < 0 || e as usize >= slot.len() {
            return Err(format!("router id {e}"));
        }
        let s = slot[e as usize];
        if s >= 0 {
            xl.stamp[s as usize] = now;
        }
    }
    let mut load = Vec::new();
    for &e in ids {
        if slot[e as usize] >= 0 {
            continue;
        }
        // least recently used slot not used by this call (empty slots have stamp 0 and go first); slots >= `lo` first
        // (TALUS_DS_XCACHE_VPROT verify calls: the staging region), then any slot if that region is all in use
        let lru = |a: usize| {
            (a..xl.stamp.len())
                .filter(|&s| xl.stamp[s] < now)
                .min_by_key(|&s| (xl.stamp[s], s))
        };
        let v = lru(lo)
            .or_else(|| lru(0))
            .ok_or_else(|| "no free slot for a miss".to_string())?;
        let old = xl.owner[v];
        if old >= 0 {
            slot[old as usize] = -1;
            evicted.push(old);
        }
        xl.owner[v] = e;
        xl.stamp[v] = now;
        slot[e as usize] = v as i32;
        load.push((e, v));
    }
    Ok((ids.iter().map(|&e| slot[e as usize]).collect(), load))
}

/// A dense GEMV weight (`talus_ds_dense_mmvq` types 8 / 13 / 14).
struct Dense {
    w: Dev,
    ty: c_int,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
    /// prefill: llama.cpp MMQ tiles take this matrix (else the per-token GEMV)
    mmq: bool,
}

struct Comp {
    ratio: usize,
    kv: Dev,
    gate: Option<Dev>,
    norm: Dev,
    idx_k: Dev,
    idx_k_norm: Dev,
    /// staged rows of the current block: [ratio][head_dim] (wkv / wgate of xn)
    ring_k: Dev,
    ring_g: Dev,
    /// compressed rows [slot][head_dim + idx_dim] f16: rope(comp) | rope(rms(W_ik comp))
    c: Dev,
    c_rows: usize,
}

struct Idx {
    q_b: Dev,
    proj: Dev,
    sel: Dev,
    sc: Dev,
}

struct EngramW {
    kv: Dense,
    gate: Dev,
    e: usize,
}

enum Experts {
    Resident {
        gate: DevExperts,
        up: DevExperts,
        down: DevExperts,
    },
    Staged {
        gate: TensorLoc,
        up: TensorLoc,
        down: TensorLoc,
    },
    /// TALUS_DS_RES=expert: the layer's `n_res` calibration-ranked experts resident (ascending expert id in slots
    /// 0..n_res, so runs of consecutive resident experts are contiguous) + `k` staging slots after them; `slot[e]` is
    /// the resident slot of expert e or -1 (decode stages misses into the staging slots, prefill streams them)
    Hybrid {
        dev: [DevExperts; 3],
        slot: Vec<i32>,
        n_res: usize,
    },
}

/// The shipped calibration picks (docs/ds41/README.md, "Expert residency"): router pick counts of DeepSeek V4.1 Flash
/// 1017 over the 16.9K-token calibration set, keyed by `router_fnv` of the model's routers.
const RES_PICKS_DEFAULT: &str = include_str!("res/ds41-flash-1017.picks.json");
/// Whether unset TALUS_DS_RES means the shipped calibration ranking (else the layer cut).
const RES_DEFAULT_ON: bool = true;

/// The Talus 2.0 profile maps (P*): `expert:builtin-edit` = the code / edit map (W, C28 sealed 07f222df),
/// `expert:builtin-chat` = the chat map (C30, 463b4fa1). Read like a picks file (same router check).
const RES_PICKS_EDIT: &str = include_str!("res/ds41-flash-edit.picks.json");
const RES_PICKS_CHAT: &str = include_str!("res/ds41-flash-chat.picks.json");

/// Where the expert-residency ranking comes from.
#[derive(Debug, PartialEq)]
enum ResSrc {
    Shipped,
    File(PathBuf),
    /// an embedded profile map: (name, json)
    Builtin(&'static str, &'static str),
}

/// TALUS_DS_RES (token-identical either way): `layer` = whole layers by the cut; `expert` = the shipped calibration
/// ranking; `expert:<picks.json>` = a TALUS_DS_PICKS file; unset = the default. Anything else warns and uses `layer`.
fn res_mode(v: Option<&str>) -> Option<ResSrc> {
    let v = v.map(str::trim).unwrap_or("");
    match v {
        "" => RES_DEFAULT_ON.then_some(ResSrc::Shipped),
        "layer" | "0" => None,
        "expert" => Some(ResSrc::Shipped),
        "expert:builtin-edit" => Some(ResSrc::Builtin("builtin-edit", RES_PICKS_EDIT)),
        "expert:builtin-chat" => Some(ResSrc::Builtin("builtin-chat", RES_PICKS_CHAT)),
        _ => match v.strip_prefix("expert:") {
            Some(p) if !p.is_empty() => Some(ResSrc::File(p.into())),
            _ => {
                eprintln!("ds41: warning: TALUS_DS_RES={v}: expected layer, expert or expert:<picks.json>; using layer");
                None
            }
        },
    }
}

fn fnv64(h: u64, b: &[u8]) -> u64 {
    b.iter().fold(h, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Identity of a model's routing for the residency picks: FNV-1a 64 over the first 64 KiB of every layer's router
/// (`blk.<l>.ffn_gate_inp.weight`, F32), layers in order (0 if a router is missing).
fn router_fnv(files: &[File], cat: &Ds41Catalog, nl: usize) -> Result<u64> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for il in 0..nl {
        let Some(t) = cat.tensor(&format!("blk.{il}.ffn_gate_inp.weight")) else {
            return Ok(0);
        };
        let mut b = vec![0u8; t.bytes.min(1 << 16) as usize];
        read_loc(files, cat, t, 0, &mut b)?;
        h = fnv64(h, &b);
    }
    Ok(h)
}

/// Rank (layer, expert) by `counts` (descending; ties by layer, then expert) and fill `budget` bytes greedily: an
/// expert costs `per_exp[l]`, a layer's first resident expert also its `k` staging slots, refunded when the layer
/// becomes complete. Layers with `per_exp` 0 (not owned) get nothing. Returns each layer's resident experts, ascending.
fn res_rank(counts: &[Vec<u64>], per_exp: &[u64], budget: u64, k: usize) -> Vec<Vec<u16>> {
    let nl = counts.len();
    let ne = counts.first().map_or(0, |c| c.len());
    let mut r: Vec<(u64, usize, usize)> = (0..nl)
        .filter(|&l| per_exp[l] > 0)
        .flat_map(|l| (0..ne).map(move |e| (l, e)))
        .map(|(l, e)| (counts[l][e], l, e))
        .collect();
    r.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut sets: Vec<Vec<u16>> = vec![Vec::new(); nl];
    let mut used = 0u64;
    for (_, l, e) in r {
        let n = sets[l].len();
        let pe = per_exp[l];
        let st = k as u64 * pe;
        let cost = pe + if n == 0 { st } else { 0 };
        let refund = if n + 1 == ne { st } else { 0 };
        if used + cost <= budget + refund {
            used = used + cost - refund;
            sets[l].push(e as u16);
        }
    }
    for s in &mut sets {
        s.sort_unstable();
    }
    sets
}

/// Layers whose decode reads experts into the k-expert staging buffers (st_host / st_dev): the streamed layers and,
/// with TALUS_DS_RES=expert, the partly resident ones (their misses pass through st_host, and down through st_dev).
fn staging_layers(staged: &[bool], res: Option<&[Vec<u16>]>, ne: usize) -> Vec<bool> {
    (0..staged.len())
        .map(|il| staged[il] || res.is_some_and(|r| !r[il].is_empty() && r[il].len() < ne))
        .collect()
}

/// Parse picks JSON (`TALUS_DS_PICKS` output or the shipped file): per layer, prefill + decode picks per expert,
/// summed. Rejects a file for another model: n_layer / n_expert / k when present, `router_fnv` when present (required
/// with `need_fnv`).
fn res_counts(
    txt: &str,
    nl: usize,
    ne: usize,
    k: usize,
    rfnv: u64,
    need_fnv: bool,
) -> std::result::Result<Vec<Vec<u64>>, String> {
    let j: serde_json::Value = serde_json::from_str(txt).map_err(|e| e.to_string())?;
    for (key, want) in [("n_layer", nl), ("n_expert", ne), ("k", k)] {
        if let Some(v) = j[key].as_u64() {
            if v != want as u64 {
                return Err(format!("{key} {v}, model has {want}"));
            }
        }
    }
    match j["router_fnv"].as_str() {
        Some(f) if f != format!("{rfnv:016x}") => {
            return Err(format!(
                "router_fnv {f}, model has {rfnv:016x} (picks for another model)"
            ))
        }
        None if need_fnv => return Err("no router_fnv".into()),
        _ => {}
    }
    let mut c = vec![vec![0u64; ne]; nl];
    for ph in ["prefill", "decode"] {
        let t = j[ph]
            .as_array()
            .filter(|t| t.len() == nl)
            .ok_or_else(|| format!("{ph}: need {nl} layers"))?;
        for (l, row) in t.iter().enumerate() {
            let row = row
                .as_array()
                .filter(|r| r.len() == ne)
                .ok_or_else(|| format!("{ph}[{l}]: need {ne} experts"))?;
            for (e, v) in row.iter().enumerate() {
                c[l][e] += v.as_u64().unwrap_or(0);
            }
        }
    }
    Ok(c)
}

/// The decoder layers this engine owns (`lo..lo + v.len()`; a Mode 2 cluster stage owns a contiguous slice),
/// indexed by model layer.
struct Layers {
    lo: usize,
    v: Vec<Layer>,
}

impl std::ops::Index<usize> for Layers {
    type Output = Layer;
    fn index(&self, il: usize) -> &Layer {
        &self.v[il - self.lo]
    }
}

impl std::ops::IndexMut<usize> for Layers {
    fn index_mut(&mut self, il: usize) -> &mut Layer {
        &mut self.v[il - self.lo]
    }
}

impl Layers {
    fn range(&self) -> std::ops::Range<usize> {
        self.lo..self.lo + self.v.len()
    }
    /// (model layer, layer)
    fn iter(&self) -> impl Iterator<Item = (usize, &Layer)> {
        self.v.iter().enumerate().map(|(i, l)| (self.lo + i, l))
    }
}

struct Layer {
    ratio: usize,
    attn_norm: Dev,
    ffn_norm: Dev,
    hc_attn: [Dev; 3],
    hc_ffn: [Dev; 3],
    q_a: Dense,
    decode_q_a: Option<Dense>,
    q_a_norm: Dev,
    q_b: Dense,
    kv: Dense,
    kv_norm: Dev,
    out_a: Dense,
    out_b: Dense,
    sinks: Dev,
    comp: Option<Comp>,
    idx: Option<Idx>,
    engram: Option<EngramW>,
    router: Dev,
    router_bias: Dev,
    exp: Experts,
    ty_gu: c_int,
    ty_up: c_int,
    ty_d: c_int,
    eb_gu: usize,
    eb_up: usize,
    eb_d: usize,
    sh_gate: Dense,
    sh_up: Dense,
    sh_down: Dense,
    clamp: f32,
    clamp_sh: f32,
    /// [NRAW + topk][head_dim] f16: the raw ring, then the gathered compressed rows
    kc: Dev,
    /// routed expert tensors in the GGUF (prefill streams the non-resident / non-plain ones)
    locs: [TensorLoc; 3],
}

struct GateUpProduct {
    ty: c_int,
    weight: *const c_void,
    expert_bytes: usize,
    output: *mut f32,
    peer: *const c_void,
    peer_output: *mut f32,
}

impl Layer {
    fn gate_up_products(
        &self,
        gate: *const c_void,
        up: *const c_void,
        gate_out: *mut f32,
        up_out: *mut f32,
    ) -> impl Iterator<Item = GateUpProduct> {
        let paired = self.ty_gu == self.ty_up;
        let gate = GateUpProduct {
            ty: self.ty_gu,
            weight: gate,
            expert_bytes: self.eb_gu,
            output: gate_out,
            peer: if paired { up } else { std::ptr::null() },
            peer_output: if paired { up_out } else { std::ptr::null_mut() },
        };
        let up = GateUpProduct {
            ty: self.ty_up,
            weight: up,
            expert_bytes: self.eb_up,
            output: up_out,
            peer: std::ptr::null(),
            peer_output: std::ptr::null_mut(),
        };
        [gate, up].into_iter().take(if paired { 1 } else { 2 })
    }
}

/// Per-ratio visibility of the compressed rows at the current step.
#[derive(Clone, Copy, Default)]
struct Vis {
    nv: usize,
    nc: usize,
    ks: usize,
}

/// Engine options.
#[derive(Debug, Clone)]
pub struct EngineOpts {
    /// Layers below `cut` keep their routed experts on the device (None: the cut rule, see `cut_rule`).
    pub cut: Option<usize>,
    /// Some(G): the pre-rule cut (whole layers fitting MemAvailable - (G + 2 GiB) - backbone; shipped G was 16).
    /// None (default): `cut_rule`, the largest cut whose predicted decode low stays >= floor + margin.
    pub reserve_gib: Option<f64>,
    /// FA parallel blocks at n_kv 768 (the llama.cpp choice the M3 dsidx check matched).
    pub pb768: usize,
    pub max_ctx: usize,
    pub kernels: Option<PathBuf>,
    /// llama.cpp's HIP layout for bitwise parity: raw cells linear up to pad256(t+1), then all n_comp compressed rows
    /// under the window + top-k mask, dense FA (O(t) per step; the default ring + gather layout is O(1)).
    pub fa_dense: bool,
    /// llama_fa_pb parameters (blocks per wave, starting PB) for the dense layout. 140/7 (20 CUs x 7 blocks) is the
    /// only setting bitwise with llama on gfx1151 over 1536 steps (80 diverges at n_kv 768, 160/320 at 1088).
    pub fa_bpw: usize,
    pub fa_pb0: usize,
    /// Routed experts of the layers >= cut through the expert store with this pool budget (GiB); None: the M3
    /// per-layer pread staging.
    pub xstore_gib: Option<f64>,
    /// spare slots per store class (in-flight misses of one record)
    pub xstore_spares: u32,
    /// Plan cut and pool with `talus_xstore::plan_memory` under `floor_gib` free (overrides cut / xstore_gib).
    pub xstore_auto: bool,
    pub floor_gib: f64,
    /// planner guard above `floor_gib` (default 1.5 GiB)
    pub margin_gib: f64,
    /// warm-start file of the store (restored at open, saved at shutdown)
    pub xstore_warm: Option<PathBuf>,
    /// batched prompt prefill in chunks of this many tokens (0: one-token decode for the prompt)
    pub prefill_chunk: usize,
    /// Mode 2 (two-box) stage: the head owns layers 0..split (+ embedding and output head) and connects to the
    /// worker, which owns split..n_layer (`serve_worker`); split 0 = `default_split`
    pub cluster: Option<talus_cluster::Spec>,
}

/// FA parallel blocks of llama.cpp's tile kernel for n_kv cells (64-cell tiles, 8 head groups): its occupancy search
/// for the best wave efficiency, capped at the tile count.
pub fn llama_fa_pb(n_kv: usize, blocks_per_wave: usize, pb0: usize) -> usize {
    let ntiles = n_kv / 64;
    let dst = 8;
    let mut best = pb0.min(ntiles).max(1);
    let (mut eff_best, mut waves_best) = (0usize, 0usize);
    let start = best;
    for p in start..=ntiles {
        let total = dst * p;
        let waves = total.div_ceil(blocks_per_wave);
        let eff = 100 * total / (waves * blocks_per_wave);
        if eff_best >= 95 && waves > waves_best {
            break;
        }
        if eff > eff_best {
            eff_best = eff;
            waves_best = waves;
            best = p;
        }
    }
    best
}

impl Default for EngineOpts {
    fn default() -> Self {
        EngineOpts {
            cut: None,
            reserve_gib: None,
            pb768: 12,
            max_ctx: 4096,
            kernels: None,
            fa_dense: false,
            fa_bpw: 140,
            fa_pb0: 7,
            xstore_gib: None,
            xstore_spares: 16,
            xstore_auto: false,
            floor_gib: 8.0,
            margin_gib: 1.5,
            xstore_warm: None,
            prefill_chunk: 0,
            cluster: None,
        }
    }
}

/// Which tensors to dump (engine-level names of the llama.cpp graph) and when.
pub struct Dump {
    pub dir: PathBuf,
    pub every: usize,
    pub logits_every: usize,
    pub only_ffn_layer: Option<usize>,
}

struct Rope {
    theta_plain: f32,
    theta_c: f32,
    fscale: f32,
    ext: f32,
    attn_f: f32,
    corr0: f32,
    corr1: f32,
}

pub(crate) struct GateProbe {
    pub dir: PathBuf,
    pub positions: std::collections::BTreeSet<usize>,
    pub replay: bool,
}

struct GateRecovery {
    offsets: [Option<usize>; 384],
    dev: Dev,
    expert_bytes: usize,
    prefill: bool,
    decode: bool,
    partition_slots: Option<Dev>,
}

struct GateOnDemand {
    source: TensorLoc,
    dev: Dev,
    ids: Dev,
    host: std::sync::Mutex<Vec<u8>>,
    top: usize,
}

pub struct Ds41Engine {
    base_l38_gate: Option<TensorLoc>,
    gate_on_demand: Option<GateOnDemand>,
    gate_recovery: Option<GateRecovery>,
    pub(crate) gate_probe: Option<GateProbe>,
    pub hp: Ds41Hparams,
    pub cat: Ds41Catalog,
    lib: DsLib,
    tk: *mut c_void,
    s: hipStream_t,
    files: Vec<File>,
    layers: Layers,
    pub cut: usize,
    /// Mode 2 head: the link to the worker stage (layers past ours)
    head: Option<cluster::Head>,
    tok_embd: TensorLoc,
    output: Dense,
    output_norm: Dev,
    engram_reader: Option<engram::Reader>,
    /// TALUS_DS_EG_PF (default on, `=0` kill switch; bitwise, faster decode): decode reads every Engram layer's rows of the token at its start on a helper thread
    /// (parallel preads) instead of at each Engram layer; (layers, rows per layer, reader thread) / its bytes.
    eg_pf_on: bool,
    /// `--xstore-auto` floor + margin (bytes): caps the prefill read-ahead ring by the live headroom
    pub(super) ra_floor: Option<u64>,
    /// prefill read-ahead ring depth: TALUS_DS_PF_OVL, else `pf_auto` on the M3 staging path, else 0
    pub(super) pf_ovl: usize,
    /// prefill buffer geometry for the chunk step-down: (--prefill-chunk, ncmax, kv_cells, pbmax, fa_dense)
    pub(super) pf_geom: (usize, usize, usize, usize, bool),
    /// the step-down has logged its first decision
    pub(super) pf_logged: bool,
    /// TALUS_DS_PF_TRIM: the current prefill call's first position the decoder layers run (0 = all)
    pub(super) pf_keep: usize,
    /// rows of the last chunk the decoder layers skipped (its logits row j is at pf row j - pf_k0)
    pub(super) pf_k0: usize,
    /// the prompt end the trim counts back from, when the caller prefills it in several calls (serve)
    pub(super) pf_trim_end: Option<usize>,
    /// TALUS_DS_PLD v1 verify forwards: hybrid / streamed MoE layers fetch only the experts with rows (`set_pf_sparse`)
    pub(super) pf_sparse: bool,
    /// PLD v2: verify / replay prefills run the dense products on the int8 MMQ (no whole-weight FP16 dequant per call)
    pub(super) pf_mmq: bool,
    eg_pf: Option<(Vec<usize>, usize, EgPf)>,
    /// TALUS_DS_VERIFY_DEC buffers (allocated by the first `verify_dec`)
    vd: Option<Box<verify::VerDec>>,
    /// DSpark drafter (opt-in: `TALUS_DS_DSPARK=<sidecar>`, experts `TALUS_DS_DSPARK_EXPERTS=<bin>` or the sidecar's
    /// sibling experts.IQ3_XXS.bin; defaults τ 0.68 / MIN_RING 16; None = off, no capture)
    dsp: Option<dspark_gpu::DsparkGpu>,
    /// TALUS_DS_CLUSTER_DSPARK=1, worker stage: the capture buffers alone (the drafter is on the head)
    cap_only: Option<dspark_gpu::DspCap>,
    /// prefill: the end position of the current prefill call (DSpark captures its last DSP_WIN positions)
    dsp_pf_end: usize,
    rope: Rope,
    opts: EngineOpts,
    // activations
    a: Dev,
    b: Dev,
    hpre: Dev,
    xn: Dev,
    qa: Dev,
    qr: Dev,
    qb: Dev,
    q: Dev,
    fa: Dev,
    der: Dev,
    kvr: Dev,
    kvn: Dev,
    kvo: Dev,
    cp: Dev,
    cl: Dev,
    cr: Dev,
    iqr: Dev,
    iq: Dev,
    iw: Dev,
    ikr: Dev,
    ikn: Dev,
    ikr2: Dev,
    wo: Dev,
    attn_out: Dev,
    hxn: Dev,
    amix: [Dev; 4],
    fmix: [Dev; 4],
    xq: Dev,
    hq: Dev,
    shq: Dev,
    lg: Dev,
    ids: Dev,
    iota: Dev,
    /// TALUS_DS_RES=expert: the k slot ids of a hybrid layer's routed experts
    hids: Dev,
    /// TALUS_DS_RES_PF level; per layer, the expert held by each staging slot (-1 none)
    res_pf: u8,
    /// `router_fnv` of this model (residency picks identity)
    rfnv: u64,
    res_held: Vec<Vec<i32>>,
    /// TALUS_DS_XCACHE=1: per layer (built on first use) owners / recency of the hybrid slots, and the call clock
    xc: Option<Vec<Option<XcLayer>>>,
    xc_clock: u64,
    /// set by verify around its stage_misses calls (TALUS_DS_XCACHE_VPROT)
    pub(crate) xc_verify: bool,
    /// inside verify_rows (TALUS_DS_VMISS applies only there)
    pub(crate) in_verify: bool,
    /// TALUS_DS_XCACHE_WARM: the demote-on-evict hint thread's queue (started on first use)
    xc_warm: Option<std::sync::mpsc::Sender<Vec<(usize, u64, u64, c_int)>>>,
    /// level 2: predicted router outputs (logits / ids / weights) for the next layer, the pool, its pinned buffers,
    /// the outstanding batch (layer, experts by buffer slot), counters [misses, kept, prefetched used, prefetched]
    res_pred: Option<[Dev; 3]>,
    res_pool: Option<ReadPool>,
    /// TALUS_DS_RES_OVL=1 (decode, hybrid layers)
    ovl: Option<Ovl>,
    res_host: Option<[Pinned; 3]>,
    res_batch: Option<(usize, Vec<i32>, std::sync::Arc<ReadBatch>)>,
    pub res_cnt: [u64; 4],
    /// decode hybrid-layer host time (GPU idle) in s: after sync total, pread, h2d + repack; [calls, calls with reads]
    pub res_t: [f64; 3],
    /// TALUS_DS_TOKGAP=1 (diagnostics, plain decode): host time between tokens, s: [0] caller between decode calls (argmax,
    /// hashing, PLD drafting), [1] embedding row read + dequant, [2] step setup + input h2d, [3] wait for the token's GPU
    /// work before the logits d2h, [4] logits d2h; [5] calls
    pub tokgap: Option<[f64; 6]>,
    /// TALUS_DS_VSTAGE=1 (diagnostics, verify path): [0] hybrid layer calls, [1] row groups, [2] experts loaded, [3] drain
    /// wait at the ids sync (GPU still busy), [4] ids d2h + grouping, [5] inter-group syncs, [6] pread, [7] h2d / repack (s)
    pub vstage: Option<[f64; 8]>,
    /// TALUS_DS_VSPLIT (DEFAULT ON since Talus 2.0; `=0` = the old verify path): hit experts
    /// launched before the miss read (verify path, xcache on). Counters: [0] split groups,
    /// [1] all-miss fallbacks (no hit slot for the dummy), [2] miss positions recomputed (one launch per position),
    /// [3] miss positions sharing their expert with another miss position, [4] sentinel checks passed
    /// (TALUS_DS_VSPLIT_CHECK=1), [5] sentinel failures
    pub vsplit: Option<[u64; 6]>,
    tokgap_ret: Option<Instant>,
    pub res_calls: [u64; 2],
    wt: Dev,
    yg: Dev,
    yu: Dev,
    hh: Dev,
    yd: Dev,
    shg: Dev,
    shu: Dev,
    shh: Dev,
    sho: Dev,
    mo: Dev,
    fo: Dev,
    mask: Dev,
    cmask: Vec<(usize, Dev)>,
    scr: Dev,
    erow: Dev,
    erows: Dev,
    ekv: Dev,
    escr: Dev,
    egate: Dev,
    hc_out: Dev,
    rn: Dev,
    logits: Dev,
    // staged experts
    st_dev: [Dev; 3],
    st_host: [Pinned; 3],
    // step state
    cell_pos: Vec<i64>,
    hist: Vec<u32>,
    pub pos: usize,
    pub staged_bytes: u64,
    pub t_stage: f64,
    /// TALUS_DS_PROF=1: decode time per section (synchronising after each; diagnostics only), see `PROF_NAMES`
    prof: Option<(Instant, [f64; PROF_N], usize)>,
    store: Option<super::xs::DsStore>,
    pf: Option<prefill::Pf>,
    /// TALUS_DS_PICKS=<out.json>: router pick counts [phase (0 prefill, 1 decode)][layer][expert], written on drop
    /// (residency calibration; diagnostics only, decode adds one sync + d2h of the k ids per layer)
    pub(super) picks: Option<(std::path::PathBuf, Vec<u64>)>,
    /// TALUS_DS_IDS_TRACE=<out.json>: every decode FFN's (layer, k router ids) in call order plus each layer's
    /// resident experts, written on drop (verify-union / miss simulation; diagnostics only, one sync + d2h per layer)
    ids_trace: Option<(std::path::PathBuf, Vec<i32>)>,
    /// TALUS_DS_MTP_TRACE=<out>: per decode token, the DSpark target layers' input residual (after Engram) averaged
    /// over the hc streams, f32 [token][target layer][n] in `<out>.f32` plus `<out>.json` (positions, input tokens);
    /// offline draft-acceptance probe; diagnostics only (one sync + d2h per target layer)
    mtp_trace: Option<(std::path::PathBuf, Vec<f32>, Vec<(usize, u32)>)>,
}

// SAFETY: raw device / pinned pointers are owned by the engine and used from one thread at a time.
unsafe impl Send for Ds41Engine {}

/// TALUS_DS_RES_OVL (default on, `=0` kill switch; bitwise, with `TALUS_DS_RES=expert` and RES_PF <= 1; with
/// STAGE_SPLIT 4: faster decode at 8K / 32K on both test hosts): a partly resident layer's decode
/// FFN waits for its router ids on an event instead of draining the stream, so the shared expert (launched right after
/// the router) runs while the host maps ids and reads the misses on a persistent read pool; the misses' h2d, repack and
/// slot ids are then queued on the stream without host waits. Same kernels on the same bytes.
fn res_ovl_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TALUS_DS_RES_OVL").map_or(true, |v| v.trim() != "0"))
}

/// TALUS_DS_RES_OVL explicitly set to 1 (the "off" warning is only for an explicit request).
fn res_ovl_asked() -> bool {
    std::env::var("TALUS_DS_RES_OVL").is_ok_and(|v| v.trim() == "1")
}

/// A timing-free HIP event (RES_OVL).
struct Event(hip_sys::hipEvent_t);

impl Event {
    fn new() -> Result<Event> {
        let mut e: hip_sys::hipEvent_t = std::ptr::null_mut();
        // SAFETY: out pointer valid; flag 2 = hipEventDisableTiming.
        ckh(
            unsafe { hip_sys::hipEventCreateWithFlags(&mut e, 2) },
            "hipEventCreateWithFlags",
        )?;
        Ok(Event(e))
    }
    fn record(&self, s: hipStream_t) -> Result<()> {
        // SAFETY: live event and stream.
        ckh(
            unsafe { hip_sys::hipEventRecord(self.0, s) },
            "hipEventRecord",
        )
    }
    fn wait(&self) -> Result<()> {
        // SAFETY: live event.
        ckh(
            unsafe { hip_sys::hipEventSynchronize(self.0) },
            "hipEventSynchronize",
        )
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: created by hipEventCreateWithFlags, destroyed once.
        unsafe { hip_sys::hipEventDestroy(self.0) };
    }
}

/// RES_OVL state: the router-done event and pinned ids / slot ids.
struct Ovl {
    ev: Event,
    ids: Pinned,
    sid: Pinned,
}

/// TALUS_DS_STAGE_SPLIT=n (bitwise; default 4 with RES_OVL; `=1` kill switch): decode miss reads of partly resident layers split each
/// expert tensor into n parallel positional reads (one read thread per layer left the stage waiting at
/// ~10 GB/s from the page cache). Same bytes to the same places.
const STAGE_SPLIT_DEFAULT: usize = 4;

fn stage_split() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TALUS_DS_STAGE_SPLIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(STAGE_SPLIT_DEFAULT)
            .clamp(1, 64)
    })
}

fn read_loc(
    files: &[File],
    cat: &Ds41Catalog,
    t: &TensorLoc,
    off: u64,
    out: &mut [u8],
) -> Result<()> {
    files[t.shard]
        .read_exact_at(out, t.file_off + off)
        .map_err(|e| CoreError::IoError {
            message: format!("{}: {}: {e}", cat.shard_path(t).display(), t.name),
        })
}

/// Streamed (staged) layers: the n_layer - cut top layers, or with `stride` >= 2 every stride-th layer down from the
/// last, topped up with the highest remaining layers until they stream at least the suffix's expert bytes `sz`
/// (so the resident set never grows).
fn stage_set(sz: &[u64], cut: usize, stride: usize) -> Vec<bool> {
    let n_layer = sz.len();
    let mut st = vec![false; n_layer];
    if stride < 2 || cut >= n_layer {
        st[cut.min(n_layer)..].iter_mut().for_each(|v| *v = true);
        return st;
    }
    let need: u64 = sz[cut..].iter().sum();
    let mut got = 0u64;
    for il in (0..n_layer).rev().step_by(stride).take(n_layer - cut) {
        st[il] = true;
        got += sz[il];
    }
    for il in (0..n_layer).rev() {
        if got >= need {
            break;
        }
        if !st[il] {
            st[il] = true;
            got += sz[il];
        }
    }
    st
}

enum EgPf {
    Reading(std::thread::JoinHandle<std::io::Result<Vec<u8>>>),
    Read(Vec<u8>),
}

const PROF_N: usize = 8;
/// Decode profile sections (TALUS_DS_PROF=1).
pub const PROF_NAMES: [&str; PROF_N] = [
    "embd",
    "engram",
    "attn",
    "ffn-dense-mix",
    "ffn-resident",
    "ffn-staged",
    "ffn-store",
    "head",
];

/// Decode memory model for the default cut. With `cut` layers' routed experts resident
/// (the non-staged set of `stage_set`), headroom = MemAvailable - backbone - resident. The run's MemAvailable low-water
/// was headroom - `drop`, with drop <= 7.22 GiB over 147 cut-33 runs on the laptop + the desktop (median 5.7-6.0, p90
/// 6.7, worst 7.22 on the laptop, 6.90 on the desktop) and larger only when the headroom is larger (cut 32: 7.9-8.8 at 19-21 GiB).
/// The rule takes the largest cut whose predicted low (headroom - drop) is >= floor + margin: 7.0 + 9.5 + 0.25 =
/// 16.75 GiB of headroom, so the worst measured drop still ends at 9.53 GiB (the 9.5 GiB gate floor; the hard stop is 8).
/// Env (tests / experiments only): TALUS_DS_CUT_FLOOR, TALUS_DS_CUT_MARGIN, TALUS_DS_CUT_DROP (GiB);
/// TALUS_DS_CUT_RULE=0 restores the pre-rule reserve-16 cut. `--cut N` and `--reserve-gib G` still override.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CutRule {
    pub floor: f64,
    pub margin: f64,
    pub drop: f64,
}

impl Default for CutRule {
    fn default() -> Self {
        CutRule {
            floor: 9.5,
            margin: 0.25,
            drop: 7.0,
        }
    }
}

impl CutRule {
    fn from_env() -> CutRule {
        let d = CutRule::default();
        let f = |k: &str, v: f64| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.trim().parse::<f64>().ok())
                .filter(|x| x.is_finite() && *x >= 0.0)
                .unwrap_or(v)
        };
        CutRule {
            floor: f("TALUS_DS_CUT_FLOOR", d.floor),
            margin: f("TALUS_DS_CUT_MARGIN", d.margin),
            drop: f("TALUS_DS_CUT_DROP", d.drop),
        }
    }
}

fn cut_rule_off() -> bool {
    std::env::var("TALUS_DS_CUT_RULE").is_ok_and(|v| v.trim() == "0")
}

pub(super) struct CutPick {
    pub cut: usize,
    pub resident: u64,
    /// predicted decode low (GiB) at `cut`, and at `cut + 1` (or at `cut` when every layer is resident)
    pub low: f64,
    pub next_low: f64,
}

/// The largest cut whose predicted decode low (GiB) stays >= floor + margin; resident bytes follow `stage_set` (the
/// staged layers are what streams, so with a stride the resident set is not the prefix). Cut 0 if none qualifies.
pub(super) fn cut_rule(
    avail: u64,
    backbone: u64,
    sizes: &[u64],
    stride: usize,
    cfg: &CutRule,
) -> CutPick {
    let n = sizes.len();
    let gib = |b: i128| b as f64 / (1u64 << 30) as f64;
    let resident = |c: usize| -> u64 {
        let st = stage_set(sizes, c, stride);
        (0..n).filter(|&il| !st[il]).map(|il| sizes[il]).sum()
    };
    let low = |c: usize| gib(avail as i128 - backbone as i128 - resident(c) as i128) - cfg.drop;
    let need = cfg.floor + cfg.margin;
    let mut cut = 0;
    for c in (0..=n).rev() {
        if low(c) >= need {
            cut = c;
            break;
        }
    }
    CutPick {
        cut,
        resident: resident(cut),
        low: low(cut),
        next_low: low((cut + 1).min(n)),
    }
}

/// Hysteresis on top of `cut_rule`: `prev` is the cut the last load on this host +
/// model picked. A higher cut is entered only when its predicted low is >= floor + margin (the stateless rule); the
/// previous cut is kept while its predicted low stays >= floor; below that the load drops to the stateless pick.
/// No previous cut (no / corrupt state, or a different host / model / carve-out): the stateless rule ("fresh").
pub(super) struct CutSticky {
    pub pick: CutPick,
    pub reason: &'static str,
}

pub(super) fn cut_sticky(
    avail: u64,
    backbone: u64,
    sizes: &[u64],
    stride: usize,
    cfg: &CutRule,
    prev: Option<usize>,
) -> CutSticky {
    let fresh = cut_rule(avail, backbone, sizes, stride, cfg);
    let Some(p) = prev.filter(|&p| p <= sizes.len()) else {
        return CutSticky {
            pick: fresh,
            reason: "fresh",
        };
    };
    if fresh.cut > p {
        return CutSticky {
            pick: fresh,
            reason: "enter",
        };
    }
    if fresh.cut == p {
        return CutSticky {
            pick: fresh,
            reason: "stay",
        };
    }
    // fresh.cut < p: keep p while its predicted low stays >= floor (no margin)
    let stay = cut_rule(
        avail,
        backbone,
        sizes,
        stride,
        &CutRule {
            margin: 0.0,
            ..*cfg
        },
    );
    if stay.cut >= p {
        let held = cut_at(avail, backbone, sizes, stride, cfg, p);
        CutSticky {
            pick: held,
            reason: "stay",
        }
    } else {
        CutSticky {
            pick: fresh,
            reason: "drop",
        }
    }
}

/// `CutPick` for a given cut (same model as `cut_rule`).
fn cut_at(
    avail: u64,
    backbone: u64,
    sizes: &[u64],
    stride: usize,
    cfg: &CutRule,
    cut: usize,
) -> CutPick {
    let n = sizes.len();
    let gib = |b: i128| b as f64 / (1u64 << 30) as f64;
    let resident = |c: usize| -> u64 {
        let st = stage_set(sizes, c, stride);
        (0..n).filter(|&il| !st[il]).map(|il| sizes[il]).sum()
    };
    let low = |c: usize| gib(avail as i128 - backbone as i128 - resident(c) as i128) - cfg.drop;
    CutPick {
        cut,
        resident: resident(cut),
        low: low(cut),
        next_low: low((cut + 1).min(n)),
    }
}

/// State file for the sticky cut: one per host + model + memory size. TALUS_DS_CUT_STATE=0 disables it (stateless rule);
/// TALUS_DS_CUT_STATE=<path> uses that file; default $XDG_STATE_HOME/talus (else ~/.local/state/talus)/ds41-cut-<key>,
/// key = fnv64 of the per-layer expert bytes, the backbone bytes and MemTotal (a carve-out change gives a new key).
fn cut_state_path(sizes: &[u64], backbone: u64) -> Option<PathBuf> {
    match std::env::var("TALUS_DS_CUT_STATE")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("0") => return None,
        Some(p) if !p.is_empty() => return Some(PathBuf::from(p)),
        _ => {}
    }
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })?;
    let mut h: u64 = 0xcbf29ce484222325;
    for v in sizes.iter().chain([backbone, total].iter()) {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    let dir = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?
        .join("talus");
    Some(dir.join(format!("ds41-cut-{h:016x}")))
}

/// "cut=N" (one line); anything else (missing, unreadable, malformed) is None, i.e. the stateless rule.
fn parse_cut_state(s: &str) -> Option<usize> {
    s.trim().strip_prefix("cut=")?.trim().parse().ok()
}

fn read_cut_state(p: &Path) -> Option<usize> {
    std::fs::read_to_string(p)
        .ok()
        .as_deref()
        .and_then(parse_cut_state)
}

/// Best effort (a read-only home only loses the hysteresis): write to a temp file, then rename over the state.
fn write_cut_state(p: &Path, cut: usize) {
    let Some(dir) = p.parent() else { return };
    let _ = std::fs::create_dir_all(dir);
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, format!("cut={cut}\n")).is_ok() && std::fs::rename(&tmp, p).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Host-class prefill streaming defaults for the M3 staging path (no --xstore / --xstore-auto): (TALUS_DS_PF_OVL
/// ring depth, TALUS_DS_STREAM_STRIDE). MemTotal < 124.5 GiB (a 2 GiB VRAM carve-out, the desktop 123.5 GiB) gets OVL 4 +
/// stride 5: OVL 4 alone stepped the 64K chunk down to 4096 there, the spread keeps 8192 (and is
/// faster). Larger hosts (the laptop 125.1 GiB, 512 MiB carve-out) get OVL 8 (also faster).
/// Output is bitwise equal either way. TALUS_DS_PF_AUTO=0: (0, 0), the pre-flip defaults.
pub(super) fn pf_auto() -> (usize, usize) {
    if std::env::var("TALUS_DS_PF_AUTO").is_ok_and(|v| v.trim() == "0") {
        return (0, 0);
    }
    let total = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024);
    pf_auto_for(total)
}

pub(super) fn pf_auto_for(mem_total: u64) -> (usize, usize) {
    if mem_total < (249u64 << 30) / 2 {
        (4, 5)
    } else {
        (8, 0)
    }
}

pub(super) fn meminfo_avail() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    s.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

impl Ds41Engine {
    pub fn load(model: &Path, opts: EngineOpts) -> Result<Self> {
        let t0 = Instant::now();
        let mut cat = Ds41Catalog::open(model)?;
        let overlay_path = std::env::var_os("TALUS_DS_L38_OVERLAY");
        let base_l38_gate = overlay_path
            .as_ref()
            .and_then(|_| cat.tensor("blk.38.ffn_gate_exps.weight").cloned());
        let overlay = overlay_path
            .map(|path| cat.attach_l38_overlay(Path::new(&path)))
            .transpose()?;
        let hp = cat.hp.clone();
        let lib = DsLib::load(opts.kernels.as_deref())?;
        let mut tk = std::ptr::null_mut();
        // SAFETY: out-pointer valid; null config = defaults.
        ck(
            unsafe { (lib.ds.tk_ctx_create)(0, std::ptr::null(), &mut tk) },
            "tk_ctx_create",
        )?;
        let s = stream_create()?;
        let mut files = Vec::new();
        for i in 0..cat.paths.len() - usize::from(overlay.is_some()) {
            let p = cat.file_path(i);
            files.push(File::open(&p).map_err(|e| CoreError::IoError {
                message: format!("{}: {e}", p.display()),
            })?);
        }
        if let Some(file) = overlay {
            files.push(file);
        }
        let n = hp.n_embd;
        let hc = hp.hc_mult;
        let lat = hp.head_dim;
        let nh = hp.n_head;
        let qb = nh * lat;
        let k = hp.n_expert_used;
        let ff = hp.n_ff_exp;
        let topk = hp.idx_topk;
        let ctx_pad = ((opts.max_ctx + 255) / 256 * 256).max(256);
        let kv_cells = if opts.fa_dense {
            2 * ctx_pad
        } else {
            NRAW + topk
        };
        let max_ctx = opts.max_ctx;
        let bpf = opts.prefill_chunk;
        if bpf > 0 {
            if opts.fa_dense {
                return Err(bad(
                    "--prefill-chunk: the ring layout only (no --fa-dense)".into()
                ));
            }
            // MMQ's K-quant instances (Q6_K / Q5_K dense) are gated by this (read once, at the first MMQ query)
            std::env::set_var("STRATA_MMQ_KQ", "1");
        }
        if hp.n_head_kv != 1 || hc != 4 || hp.rope.n_rot != 64 {
            return Err(bad(
                "deepseek41 engine: n_head_kv 1, hc 4, n_rot 64 only".into()
            ));
        }
        // Mode 2 stage: the layers this process owns
        let (lo, hi) = match &opts.cluster {
            None => (0, hp.n_layer),
            Some(sp) => {
                let split = match sp.split {
                    0 => default_split(&hp).ok_or_else(|| {
                        bad("cluster: no valid layer split for this model".into())
                    })?,
                    s => s as usize,
                };
                if split == 0 || split >= hp.n_layer {
                    return Err(bad(format!(
                        "cluster split {split}: must be in 1..{}",
                        hp.n_layer
                    )));
                }
                stage_split_check(
                    &hp.compress_ratios,
                    &hp.kv_source_layers,
                    &hp.idx_source_layers,
                    split,
                    hp.n_layer,
                )
                .map_err(|e| bad(format!("cluster split {split}: {e}")))?;
                match sp.role {
                    talus_cluster::Role::Head => (0, split),
                    talus_cluster::Role::Worker => (split, hp.n_layer),
                }
            }
        };
        let own = |il: usize| il >= lo && il < hi;
        if opts.cluster.is_some() {
            eprintln!("ds41: cluster stage, layers {lo}..{hi} of {}", hp.n_layer);
        }

        // DSpark (P1b): open the drafter catalog now so its resident bytes are reserved before the cut is planned
        // (a worker stage with TALUS_DS_CLUSTER_DSPARK=1 only captures: the drafter lives on the head)
        let cap_worker = cluster::cluster_dspark_on()
            && matches!(&opts.cluster, Some(sp) if sp.role == talus_cluster::Role::Worker);
        let dsp_cat = match std::env::var_os("TALUS_DS_DSPARK")
            .filter(|v| !v.is_empty() && v != "0" && !cap_worker)
        {
            Some(sc) => {
                // the requantized experts: TALUS_DS_DSPARK_EXPERTS, else experts.IQ3_XXS.bin next to the sidecar
                // (the P3 default)
                let ex: PathBuf = match std::env::var_os("TALUS_DS_DSPARK_EXPERTS")
                    .filter(|v| !v.is_empty())
                {
                    Some(v) => v.into(),
                    None => {
                        let p = Path::new(&sc)
                            .parent()
                            .unwrap_or(Path::new("."))
                            .join("experts.IQ3_XXS.bin");
                        if !p.exists() {
                            return Err(bad(format!(
                                "TALUS_DS_DSPARK: no TALUS_DS_DSPARK_EXPERTS and no {} (the requantized experts file)",
                                p.display()
                            )));
                        }
                        p
                    }
                };
                Some(super::dspark::DsparkCatalog::open(Path::new(&sc), &ex)?)
            }
            None => None,
        };
        let dsp_bytes = dsp_cat.as_ref().map_or(0, |c| c.resident_bytes());
        // memory plan
        let exp_bytes = |l: &super::weights::LayerMap| -> u64 {
            [&l.exp_gate, &l.exp_up, &l.exp_down]
                .iter()
                .map(|t| t.as_ref().map_or(0, |t| t.bytes))
                .sum()
        };
        let all_exp: u64 = cat.layers.iter().map(exp_bytes).sum();
        let table = cat.engram.as_ref().map_or(0, |t| t.bytes);
        // routed-expert bytes per layer (0 for the layers of the other stage)
        let sizes: Vec<u64> = cat
            .layers
            .iter()
            .enumerate()
            .map(|(il, l)| if own(il) { exp_bytes(l) } else { 0 })
            .collect();
        let blk = |name: &str| {
            name.strip_prefix("blk.")
                .and_then(|r| r.split('.').next())
                .and_then(|v| v.parse::<usize>().ok())
        };
        // globals + the owned layers' tensors (and any past n_layer, as before), without routed experts / table
        let backbone: u64 = cat
            .all
            .values()
            .filter(|t| blk(&t.name).is_none_or(|b| b >= hp.n_layer || own(b)))
            .map(|t| t.bytes)
            .sum::<u64>()
            - sizes.iter().sum::<u64>()
            - table;
        // the drafter's device bytes count as backbone for the cut plan (DSpark on only)
        let backbone = backbone + dsp_bytes;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if dsp_bytes > 0 {
            eprintln!(
                "ds41: DSpark drafter reserves {:.2} GiB before the cut plan",
                gib(dsp_bytes)
            );
        }
        let mut auto_pool = None;
        let cut = match opts.cut {
            _ if opts.xstore_auto => {
                // KV + compressed caches at max_ctx, staging, activations / Engram / runtime (2 GiB)
                let kv: u64 = (lo..hi)
                    .map(|il| {
                        let r = hp.compress_ratios[il] as usize;
                        let c = if hp.kv_source_layers.contains(&il) {
                            (max_ctx / r + 2).div_ceil(256) * 256 * (lat + hp.idx_dim) * 2
                        } else {
                            0
                        };
                        (kv_cells * lat * 2 + c) as u64
                    })
                    .sum();
                let fixed = backbone
                    + kv
                    + (2u64 << 30)
                    + prefill::pf_bytes(&hp, bpf, opts.pb768.max(8), max_ctx) as u64;
                let k = hp.n_expert_used as u64;
                let spares = opts.xstore_spares as u64;
                // minimum pool for layers c..: (2k + spares) experts per layer (classes ~ layers here)
                let per_exp: Vec<u64> = sizes.iter().map(|b| b / hp.n_expert as u64).collect();
                let min_pool: Vec<u64> = (0..=hp.n_layer)
                    .map(|c| per_exp[c..].iter().map(|e| e * (2 * k + spares)).sum())
                    .collect();
                let floor = ((opts.floor_gib + opts.margin_gib) * (1u64 << 30) as f64) as u64;
                let p = talus_xstore::plan_memory(&talus_xstore::MemPlanIn {
                    avail: meminfo_avail().unwrap_or(0),
                    floor,
                    fixed,
                    layer_bytes: sizes.clone(),
                    min_pool,
                })
                .map_err(|e| bad(format!("ds41 memory plan: {e}")))?;
                eprintln!(
                    "ds41: plan floor+margin {:.1} GiB, fixed {:.2} GiB (KV {:.2}): cut {}, pool {:.2} GiB, slack {:.2} GiB",
                    gib(floor),
                    gib(fixed),
                    gib(kv),
                    p.cut,
                    gib(p.pool),
                    gib(p.slack)
                );
                auto_pool = Some(p.pool);
                p.cut
            }
            Some(c) => c.min(hp.n_layer),
            None => {
                let avail = meminfo_avail().unwrap_or(0);
                if opts.reserve_gib.is_some() || cut_rule_off() {
                    // --reserve-gib G, or TALUS_DS_CUT_RULE=0: the pre-rule cut (shipped G was 16)
                    let g = opts.reserve_gib.unwrap_or(16.0);
                    let reserve = (g * (1u64 << 30) as f64) as u64 + (2u64 << 30);
                    let mut budget = avail.saturating_sub(reserve + backbone);
                    let mut c = 0;
                    while c < hp.n_layer && sizes[c] <= budget {
                        budget -= sizes[c];
                        c += 1;
                    }
                    c
                } else {
                    let stride = if opts.xstore_gib.is_none() {
                        std::env::var("TALUS_DS_STREAM_STRIDE")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(pf_auto().1)
                    } else {
                        0
                    };
                    let cfg = CutRule::from_env();
                    let state = cut_state_path(&sizes, backbone);
                    let prev = state.as_deref().and_then(read_cut_state);
                    let r = cut_sticky(avail, backbone, &sizes, stride, &cfg, prev);
                    if let Some(p) = state.as_deref() {
                        write_cut_state(p, r.pick.cut);
                    }
                    eprintln!(
                        "ds41: cut rule: {} -> cut {} (prev {}), MemAvailable {:.2} GiB, backbone {:.2} GiB, resident {:.2} GiB, \
                         predicted decode low {:.2} GiB (enter >= {:.2}, stay >= {:.2}, drop {:.2}); cut {} would give {:.2}; state {}",
                        r.reason,
                        r.pick.cut,
                        prev.map_or("-".to_string(), |c| c.to_string()),
                        gib(avail),
                        gib(backbone),
                        gib(r.pick.resident),
                        r.pick.low,
                        cfg.floor + cfg.margin,
                        cfg.floor,
                        cfg.drop,
                        r.pick.cut + 1,
                        r.pick.next_low,
                        state.as_deref().map_or("off".to_string(), |p| p.display().to_string())
                    );
                    r.pick.cut
                }
            }
        };
        // which layers stream their routed experts: the top n_layer - cut (default), or with TALUS_DS_STREAM_STRIDE=s
        // (s >= 2) every s-th layer counted down from the last, so prefill's read-ahead refills between staged layers
        let staging = auto_pool.is_none() && opts.xstore_gib.is_none();
        let auto = if staging { pf_auto() } else { (0, 0) };
        let stride_env = std::env::var("TALUS_DS_STREAM_STRIDE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok());
        let stride = stride_env.unwrap_or(auto.1);
        let pf_ovl = std::env::var("TALUS_DS_PF_OVL")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(auto.0);
        if staging && cut < hp.n_layer {
            eprintln!(
                "ds41: prefill streaming: read-ahead {pf_ovl}, stride {stride} (auto {auto:?})"
            );
        }
        let mut staged = stage_set(&sizes, cut, stride);
        let rfnv = router_fnv(&files, &cat, hp.n_layer).unwrap_or(0);
        let res_src = res_mode(std::env::var("TALUS_DS_RES").ok().as_deref());
        let res_label = match &res_src {
            Some(ResSrc::Shipped) => "expert (shipped calibration picks)".to_string(),
            Some(ResSrc::File(p)) => format!("expert:{}", p.display()),
            Some(ResSrc::Builtin(name, _)) => format!("expert:{name}"),
            None => String::new(),
        };
        let res_counts_v = match &res_src {
            // nothing streamed: residency is moot; xstore: its own placement (explicit request -> warn)
            None => None,
            Some(_) if cut >= hp.n_layer => None,
            Some(src) if !staging => {
                if matches!(src, ResSrc::File(_) | ResSrc::Builtin(..))
                    || std::env::var("TALUS_DS_RES").is_ok_and(|v| !v.trim().is_empty())
                {
                    eprintln!("ds41: warning: TALUS_DS_RES={res_label} needs the M3 staging path (not with --xstore*); using layer");
                }
                None
            }
            Some(src) => {
                let txt = match src {
                    ResSrc::Shipped => Ok(RES_PICKS_DEFAULT.to_string()),
                    ResSrc::File(p) => std::fs::read_to_string(p).map_err(|e| e.to_string()),
                    ResSrc::Builtin(_, json) => Ok(json.to_string()),
                };
                match txt.and_then(|t| {
                    res_counts(
                        &t,
                        hp.n_layer,
                        hp.n_expert,
                        hp.n_expert_used,
                        rfnv,
                        *src == ResSrc::Shipped,
                    )
                }) {
                    Ok(c) => Some(c),
                    Err(e) => {
                        eprintln!("ds41: warning: TALUS_DS_RES={res_label}: {e}; using layer");
                        None
                    }
                }
            }
        };
        let res_sets = match res_counts_v {
            None => None,
            Some(counts) => {
                let budget: u64 = (0..hp.n_layer)
                    .filter(|&il| !staged[il])
                    .map(|il| sizes[il])
                    .sum();
                let per_exp: Vec<u64> = sizes.iter().map(|b| b / hp.n_expert as u64).collect();
                let sets = res_rank(&counts, &per_exp, budget, hp.n_expert_used);
                let (mut full, mut part, mut none, mut bytes) = (0, 0, 0, 0u64);
                for (il, s) in sets.iter().enumerate() {
                    if !own(il) {
                        continue;
                    }
                    staged[il] = s.is_empty();
                    match s.len() {
                        0 => none += 1,
                        n if n == hp.n_expert => full += 1,
                        n => {
                            part += 1;
                            bytes += (n + hp.n_expert_used) as u64 * per_exp[il];
                            continue;
                        }
                    }
                    if !s.is_empty() {
                        bytes += sizes[il];
                    }
                }
                eprintln!(
                    "ds41: TALUS_DS_RES={res_label}: {} experts resident, layers full {full} partial {part} streamed {none}, {:.2} GiB of budget {:.2} GiB; per layer {:?}",
                    sets.iter().map(|s| s.len()).sum::<usize>(),
                    gib(bytes),
                    gib(budget),
                    sets.iter().map(|s| s.len()).collect::<Vec<_>>()
                );
                Some(sets)
            }
        };
        if stride >= 2 && cut < hp.n_layer {
            if !staging {
                return Err(bad(
                    "TALUS_DS_STREAM_STRIDE needs the M3 staging path (no --xstore / --xstore-auto)".into(),
                ));
            }
            eprintln!(
                "ds41: streamed layers (stride {stride}): {:?}",
                (0..hp.n_layer).filter(|&il| staged[il]).collect::<Vec<_>>()
            );
        }
        let resident: u64 = (0..hp.n_layer)
            .filter(|&il| !staged[il])
            .map(|il| sizes[il])
            .sum();
        eprintln!(
            "ds41: {} layers, backbone {:.2} GiB, experts {:.2} GiB, cut {cut} (resident experts {:.2} GiB, MemAvailable {:.1} GiB)",
            hp.n_layer,
            backbone as f64 / (1u64 << 30) as f64,
            all_exp as f64 / (1u64 << 30) as f64,
            resident as f64 / (1u64 << 30) as f64,
            meminfo_avail().unwrap_or(0) as f64 / (1u64 << 30) as f64
        );

        let up = |t: &TensorLoc| -> Result<Dev> {
            let mut v = vec![0u8; t.bytes as usize];
            read_loc(&files, &cat, t, 0, &mut v)?;
            let d = Dev::new(v.len())?;
            h2d(d.p, v.as_ptr().cast(), v.len())?;
            Ok(d)
        };
        let req = |t: &Option<TensorLoc>, what: &str, il: usize| -> Result<TensorLoc> {
            t.clone()
                .ok_or_else(|| bad(format!("layer {il}: no {what}")))
        };
        let upf = |t: &Option<TensorLoc>, what: &str, il: usize| -> Result<Dev> {
            let t = req(t, what, il)?;
            if t.ty != QuantType::F32 {
                return Err(bad(format!("{}: {:?}, expected F32", t.name, t.ty)));
            }
            up(&t)
        };
        let upbf = |t: &Option<TensorLoc>, what: &str, il: usize| -> Result<Dev> {
            let t = req(t, what, il)?;
            if t.ty != QuantType::BF16 {
                return Err(bad(format!(
                    "{}: {:?}, expected BF16 (talus_ds_bf16_mv)",
                    t.name, t.ty
                )));
            }
            up(&t)
        };
        let dense = |t: &TensorLoc| -> Result<Dense> {
            let ty = t.ggml_type();
            if !dense_mmvq_supports(ty) {
                return Err(bad(format!(
                    "{}: {:?} is not a dense_mmvq type",
                    t.name, t.ty
                )));
            }
            let (n_in, n_out) = (t.ne[0] as usize, t.ne[1] as usize);
            // SAFETY: plain query.
            let mmq =
                bpf > 0 && n_in % 256 == 0 && unsafe { (lib.ds.mmq_fits)(ty as i32, n_out as i64) };
            Ok(Dense {
                w: up(t)?,
                ty: ty as c_int,
                n_in,
                n_out,
                row_bytes: t.row_bytes() as usize,
                mmq,
            })
        };
        let dn = |t: &Option<TensorLoc>, what: &str, il: usize| -> Result<Dense> {
            dense(&req(t, what, il)?)
        };

        let decode_q_a = |il: usize| -> Result<Option<Dense>> {
            let name = match il {
                0 => "TALUS_DS_QA_L0_Q5",
                39 => "TALUS_DS_QA_L39_Q5",
                _ => return Ok(None),
            };
            let Some(path) = std::env::var_os(name).map(PathBuf::from) else {
                return Ok(None);
            };
            let bytes = std::fs::read(&path)
                .map_err(|error| bad(format!("read {}: {error}", path.display())))?;
            let n_in = hp.n_embd;
            let n_out = hp.q_lora;
            let row_bytes = n_in / 256 * 176;
            if n_in % 256 != 0 || bytes.len() != n_out * row_bytes {
                return Err(bad(format!(
                    "invalid Q5_K decode query-A payload at layer {il}"
                )));
            }
            let w = Dev::new(bytes.len())?;
            h2d(w.p, bytes.as_ptr().cast(), bytes.len())?;
            eprintln!("ds41 precision probe: Q5_K decode query-A L{il}");
            Ok(Some(Dense {
                w,
                ty: 13,
                n_in,
                n_out,
                row_bytes,
                mmq: false,
            }))
        };

        let mut layers = Vec::with_capacity(hi - lo);
        let mut eidx = 0;
        for il in 0..hp.n_layer {
            if !own(il) {
                // Engram tables are indexed by the Engram layer's rank among all of them
                if hp.is_engram_layer(il) && cat.engram.is_some() {
                    eidx += 1;
                }
                continue;
            }
            let l = &cat.layers[il];
            let ratio = hp.compress_ratios[il] as usize;
            let comp = if hp.kv_source_layers.contains(&il) {
                // the indexer reads vis().nc rows (padded to 256): zeroed, masked rows past the written ones
                let c_rows = (max_ctx / ratio + 2).div_ceil(256) * 256;
                Some(Comp {
                    ratio,
                    kv: upbf(&l.comp_kv, "comp_kv", il)?,
                    gate: if ratio > 1 {
                        Some(upbf(&l.comp_gate, "comp_gate", il)?)
                    } else {
                        None
                    },
                    norm: upf(&l.comp_norm, "comp_norm", il)?,
                    idx_k: upbf(&l.idx_k, "idx_k", il)?,
                    idx_k_norm: upf(&l.idx_k_norm, "idx_k_norm", il)?,
                    ring_k: Dev::new(ratio * lat * 4)?,
                    ring_g: Dev::new(ratio * lat * 4)?,
                    c: Dev::new(c_rows * (lat + hp.idx_dim) * 2)?,
                    c_rows,
                })
            } else {
                None
            };
            let idx = if hp.idx_source_layers.contains(&il) {
                Some(Idx {
                    q_b: upbf(&l.idx_q_b, "idx_q_b", il)?,
                    proj: upbf(&l.idx_proj, "idx_proj", il)?,
                    sel: Dev::new(topk * 4 * bpf.max(1))?,
                    sc: Dev::new(((max_ctx + 255) / 256 * 256).max(256) * 4)?,
                })
            } else {
                None
            };
            let engram = if hp.is_engram_layer(il) && cat.engram.is_some() {
                let e = eidx;
                eidx += 1;
                Some(EngramW {
                    kv: dn(&l.engram_kv, "engram_kv", il)?,
                    gate: upf(&l.engram_gate, "engram_gate", il)?,
                    e,
                })
            } else {
                None
            };
            let (g, u, d) = (
                req(&l.exp_gate, "exp_gate", il)?,
                req(&l.exp_up, "exp_up", il)?,
                req(&l.exp_down, "exp_down", il)?,
            );
            let gate_type = g.ggml_type() as c_int;
            let up_type = u.ggml_type() as c_int;
            if gate_type != up_type {
                // IQ2_XXS and IQ2_XS share the same prefill MMQ activation layout.
                if !matches!((gate_type, up_type), (16, 17) | (17, 16)) {
                    return Err(bad(format!(
                        "layer {il}: unsupported mixed gate/up expert types"
                    )));
                }
                eprintln!("ds41: layer {il} mixed gate/up expert types {gate_type}/{up_type}");
            }
            let ne = hp.n_expert;
            let hyb = res_sets
                .as_ref()
                .map(|r| &r[il])
                .filter(|r| !r.is_empty() && r.len() < ne);
            let exp = if let Some(rs) = hyb {
                let kk = hp.n_expert_used;
                let ld =
                    |t: &TensorLoc, role: Role, n_out: usize, n_in: usize| -> Result<DevExperts> {
                        let eb = t.expert_bytes() as usize;
                        let mut v = vec![0u8; (rs.len() + kk) * eb];
                        // runs of consecutive expert ids are one read each
                        let mut i = 0;
                        while i < rs.len() {
                            let mut j = i + 1;
                            while j < rs.len() && rs[j] == rs[j - 1] + 1 {
                                j += 1;
                            }
                            read_loc(
                                &files,
                                &cat,
                                t,
                                rs[i] as u64 * eb as u64,
                                &mut v[i * eb..j * eb],
                            )?;
                            i = j;
                        }
                        upload_experts(&lib, &v, role, t.ty, eb, rs.len() + kk, n_out, n_in, s)
                    };
                let mut slot = vec![-1i32; ne];
                for (i, &e) in rs.iter().enumerate() {
                    slot[e as usize] = i as i32;
                }
                Experts::Hybrid {
                    dev: [
                        ld(&g, Role::ExpGate, ff, n)?,
                        ld(&u, Role::ExpUp, ff, n)?,
                        ld(&d, Role::ExpDown, n, ff)?,
                    ],
                    slot,
                    n_res: rs.len(),
                }
            } else if !staged[il] {
                let ld =
                    |t: &TensorLoc, role: Role, n_out: usize, n_in: usize| -> Result<DevExperts> {
                        let mut v = vec![0u8; t.bytes as usize];
                        read_loc(&files, &cat, t, 0, &mut v)?;
                        upload_experts(
                            &lib,
                            &v,
                            role,
                            t.ty,
                            t.expert_bytes() as usize,
                            ne,
                            n_out,
                            n_in,
                            s,
                        )
                    };
                Experts::Resident {
                    gate: ld(&g, Role::ExpGate, ff, n)?,
                    up: ld(&u, Role::ExpUp, ff, n)?,
                    down: ld(&d, Role::ExpDown, n, ff)?,
                }
            } else {
                Experts::Staged {
                    gate: g.clone(),
                    up: u.clone(),
                    down: d.clone(),
                }
            };
            let router = req(&l.router, "router", il)?;
            // F32 (UD) as is; BF16 (GSQ-RCO IQ2_XS) widened on the host (exact) for the F32 router kernel
            let router_dev = match router.ty {
                QuantType::F32 => up(&router)?,
                QuantType::BF16 => {
                    let mut v = vec![0u8; router.bytes as usize];
                    read_loc(&files, &cat, &router, 0, &mut v)?;
                    let f: Vec<f32> = v
                        .chunks_exact(2)
                        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                        .collect();
                    let d = Dev::new(f.len() * 4)?;
                    h2d(d.p, f.as_ptr().cast(), f.len() * 4)?;
                    d
                }
                _ => return Err(bad(format!("{}: router must be F32 or BF16", router.name))),
            };
            let pick = |v: &Vec<f32>| v.get(il).or(v.first()).copied().unwrap_or(0.0);
            let lay = Layer {
                ratio,
                attn_norm: upf(&l.attn_norm, "attn_norm", il)?,
                ffn_norm: upf(&l.ffn_norm, "ffn_norm", il)?,
                hc_attn: [
                    upf(&l.hc_attn[0], "hc_attn_fn", il)?,
                    upf(&l.hc_attn[1], "hc_attn_base", il)?,
                    upf(&l.hc_attn[2], "hc_attn_scale", il)?,
                ],
                hc_ffn: [
                    upf(&l.hc_ffn[0], "hc_ffn_fn", il)?,
                    upf(&l.hc_ffn[1], "hc_ffn_base", il)?,
                    upf(&l.hc_ffn[2], "hc_ffn_scale", il)?,
                ],
                q_a: dn(&l.q_a, "q_a", il)?,
                decode_q_a: decode_q_a(il)?,
                q_a_norm: upf(&l.q_a_norm, "q_a_norm", il)?,
                q_b: dn(&l.q_b, "q_b", il)?,
                kv: dn(&l.kv, "kv", il)?,
                kv_norm: upf(&l.kv_norm, "kv_norm", il)?,
                out_a: dn(&l.out_a, "out_a", il)?,
                out_b: dn(&l.out_b, "out_b", il)?,
                sinks: upf(&l.sinks, "sinks", il)?,
                comp,
                idx,
                engram,
                router: router_dev,
                router_bias: upf(&l.router_bias, "router_bias", il)?,
                ty_gu: gate_type,
                ty_up: up_type,
                ty_d: d.ggml_type() as c_int,
                eb_gu: g.expert_bytes() as usize,
                eb_up: u.expert_bytes() as usize,
                eb_d: d.expert_bytes() as usize,
                exp,
                sh_gate: dn(&l.sh_gate, "sh_gate", il)?,
                sh_up: dn(&l.sh_up, "sh_up", il)?,
                sh_down: dn(&l.sh_down, "sh_down", il)?,
                clamp: pick(&hp.clamp_exp),
                clamp_sh: pick(&hp.clamp_shexp),
                kc: Dev::new(kv_cells * lat * 2)?,
                locs: [g.clone(), u.clone(), d.clone()],
            };
            layers.push(lay);
            if il % 8 == 7 || il + 1 == hi {
                eprintln!(
                    "ds41: loaded layers 0..={il} ({:.1} s)",
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        let layers = Layers { lo, v: layers };
        for il in lo..hi {
            if let Some(src) = hp.kv_source_of(il) {
                if layers[src].comp.is_none()
                    || hp.idx_source_of(il).is_none_or(|i| layers[i].idx.is_none())
                {
                    return Err(bad(format!(
                        "layer {il}: kv / index source without compressor / indexer"
                    )));
                }
            }
        }
        let output = dense(&cat.output)?;
        let output_norm = up(&cat.output_norm)?;
        let engram_reader = match &cat.engram {
            Some(t) if !hp.engram.layers.is_empty() => {
                if hp.engram.token_map.is_empty() {
                    return Err(bad(
                        "Engram layers but no engram.token_map in the header".into()
                    ));
                }
                let map = engram::RowMap::new(t.file_off, hp.engram.head_dim, t.ne[1]);
                Some(engram::Reader::open(&cat.shard_path(t), map).map_err(|e| {
                    CoreError::IoError {
                        message: format!("engram table: {e}"),
                    }
                })?)
            }
            _ => None,
        };

        // rope constants (ggml rope / rope_yarn_corr_dims, f32 as llama.cpp)
        let r = &hp.rope;
        let nrot = r.n_rot as f32;
        let theta_plain = r.freq_base.powf(-2.0 / nrot);
        let theta_c = r.compress_freq_base.powf(-2.0 / nrot);
        let fscale = 1.0 / r.factor;
        let attn_f = 1.0 / (1.0 + 0.1 * (1.0 / fscale).ln());
        let cbase = r.compress_freq_base;
        let cdim = |nr: f32| {
            nrot * (r.orig_ctx as f32 / (nr * 2.0 * std::f32::consts::PI)).ln() / (2.0 * cbase.ln())
        };
        let rope = Rope {
            theta_plain,
            theta_c,
            fscale,
            ext: 1.0,
            attn_f,
            corr0: cdim(r.beta_fast).floor().max(0.0),
            corr1: cdim(r.beta_slow).ceil().min(nrot - 1.0),
        };

        let mut ratios: Vec<usize> = layers
            .iter()
            .map(|(_, l)| l.ratio)
            .filter(|&r| r > 0)
            .collect();
        ratios.sort();
        ratios.dedup();
        let ncmax = ((max_ctx + 255) / 256 * 256).max(256);
        let mut cmask = Vec::new();
        for r in ratios {
            cmask.push((r, Dev::new(ncmax * 2)?));
        }
        let pbmax = if opts.fa_dense {
            kv_cells / 64
        } else {
            opts.pb768.max(8)
        };
        let n_sh = hp.n_expert_shared.max(1) * ff;
        let rows = hp.engram.rows_per_token();
        let erow_bytes = hp.engram.head_dim / 32 * 18;
        let st_layers = staging_layers(&staged, res_sets.as_deref(), hp.n_expert);
        let max_eb = |f: &dyn Fn(&super::weights::LayerMap) -> &Option<TensorLoc>| {
            (0..hp.n_layer)
                .filter(|&il| st_layers[il] && own(il))
                .map(|il| {
                    f(&cat.layers[il])
                        .as_ref()
                        .map_or(0, |t| t.expert_bytes() as usize)
                })
                .max()
                .unwrap_or(0)
        };
        let (sg, su, sd) = (
            max_eb(&|l| &l.exp_gate),
            max_eb(&|l| &l.exp_up),
            max_eb(&|l| &l.exp_down),
        );
        let iota: Vec<i32> = (0..rows.max(k).max(ncmax) as i32).collect();
        let iota_d = Dev::new(iota.len() * 4)?;
        h2d(iota_d.p, iota.as_ptr().cast(), iota.len() * 4)?;
        let q8 = |n_in: usize, ncols: usize| n_in / 32 * 36 * ncols;
        let pool_req = auto_pool.or(opts.xstore_gib.map(|g| (g * (1u64 << 30) as f64) as u64));
        let first = cut.max(lo);
        let store = match pool_req.filter(|_| first < hi) {
            Some(mut pool) => {
                if opts.xstore_auto {
                    // re-check against what is really free now (pinned pool counts against MemAvailable)
                    let floor = ((opts.floor_gib + opts.margin_gib) * (1u64 << 30) as f64) as u64;
                    let now = meminfo_avail().unwrap_or(0).saturating_sub(floor);
                    if now < pool {
                        eprintln!(
                            "ds41: pool {:.2} -> {:.2} GiB (MemAvailable now)",
                            gib(pool),
                            gib(now)
                        );
                        pool = now;
                    }
                }
                let st = super::xs::DsStore::open(
                    &cat,
                    &hp,
                    first..hi,
                    pool,
                    opts.xstore_spares,
                    opts.kernels.as_deref(),
                    opts.xstore_warm.as_deref(),
                )?;
                eprintln!(
                    "ds41: expert store for layers {first}..{hi}: slots {:?} (+{} spares), pool {:.2} GiB",
                    st.slots,
                    opts.xstore_spares,
                    st.pool_bytes as f64 / (1u64 << 30) as f64
                );
                Some(st)
            }
            None => None,
        };
        let pf = if bpf > 0 {
            Some(prefill::Pf::new(
                &lib,
                &hp,
                bpf,
                ncmax,
                kv_cells,
                opts.pb768.max(8),
                opts.fa_dense,
            )?)
        } else {
            None
        };
        let mut eng = Ds41Engine {
            head: None,
            pf,
            a: Dev::new(hc * n * 4)?,
            b: Dev::new(hc * n * 4)?,
            hpre: Dev::new(n * 4)?,
            xn: Dev::new(n * 4)?,
            qa: Dev::new(hp.q_lora * 4)?,
            qr: Dev::new(hp.q_lora * 4)?,
            qb: Dev::new(qb * 4)?,
            q: Dev::new(qb * 4)?,
            fa: Dev::new(qb * 4)?,
            der: Dev::new(qb * 4)?,
            kvr: Dev::new(lat * 4)?,
            kvn: Dev::new(lat * 4)?,
            kvo: Dev::new(lat * 4)?,
            cp: Dev::new(COMPB_ROWS * lat * 4)?,
            cl: Dev::new(COMPB_ROWS * lat * 4)?,
            cr: Dev::new(COMPB_ROWS * lat * 4)?,
            iqr: Dev::new(hp.idx_heads * hp.idx_dim * 4)?,
            iq: Dev::new(hp.idx_heads * hp.idx_dim * 4)?,
            iw: Dev::new(hp.idx_heads * 4)?,
            ikr: Dev::new(COMPB_ROWS * hp.idx_dim * 4)?,
            ikn: Dev::new(COMPB_ROWS * hp.idx_dim * 4)?,
            ikr2: Dev::new(COMPB_ROWS * hp.idx_dim * 4)?,
            wo: Dev::new(hp.o_groups * hp.o_lora * 4)?,
            attn_out: Dev::new(n * 4)?,
            hxn: Dev::new(hc * n * 4)?,
            amix: [
                Dev::new(hp.hc_mix() * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * hc * 4)?,
            ],
            fmix: [
                Dev::new(hp.hc_mix() * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * 4)?,
                Dev::new(hc * hc * 4)?,
            ],
            xq: Dev::new(q8(qb.max(n).max(rows * hp.engram.head_dim), 1))?,
            hq: Dev::new(q8(ff, k))?,
            shq: Dev::new(q8(n_sh, 1))?,
            lg: Dev::new(hp.n_expert * 4)?,
            ids: Dev::new(k * 4)?,
            iota: iota_d,
            hids: Dev::new(k * 4)?,
            res_pf: if res_sets.is_some() {
                res_pf_level()
            } else {
                0
            },
            rfnv,
            res_held: vec![vec![-1; k]; hp.n_layer],
            xc: if xcache_on() && res_pf_level() <= 1 {
                Some((0..hp.n_layer).map(|_| None).collect())
            } else {
                None
            },
            xc_clock: 1,
            xc_verify: false,
            in_verify: false,
            xc_warm: None,
            res_pred: if res_sets.is_some() && res_pf_level() >= 2 {
                Some([
                    Dev::new(hp.n_expert * 4)?,
                    Dev::new(k * 4)?,
                    Dev::new(k * 4)?,
                ])
            } else {
                None
            },
            ovl: if res_sets.is_some() && res_ovl_on() && res_pf_level() <= 1 {
                Some(Ovl {
                    ev: Event::new()?,
                    ids: Pinned::new(k * 4)?,
                    sid: Pinned::new(k * 4)?,
                })
            } else {
                if res_ovl_asked() {
                    eprintln!("ds41: TALUS_DS_RES_OVL=1 needs TALUS_DS_RES=expert and TALUS_DS_RES_PF <= 1; off");
                }
                None
            },
            res_pool: if res_sets.is_some() && (res_pf_level() >= 2 || res_ovl_on()) {
                Some(ReadPool::new(&files, 8)?)
            } else {
                None
            },
            res_host: if res_sets.is_some() && res_pf_level() >= 2 {
                Some([
                    Pinned::new(sg * k)?,
                    Pinned::new(su * k)?,
                    Pinned::new(sd * k)?,
                ])
            } else {
                None
            },
            res_batch: None,
            res_cnt: [0; 4],
            res_t: [0.0; 3],
            tokgap: std::env::var("TALUS_DS_TOKGAP")
                .is_ok_and(|v| v.trim() == "1")
                .then_some([0.0; 6]),
            tokgap_ret: None,
            vstage: std::env::var("TALUS_DS_VSTAGE")
                .is_ok_and(|v| v.trim() == "1")
                .then_some([0.0; 8]),
            vsplit: env_default_on(std::env::var("TALUS_DS_VSPLIT").ok().as_deref())
                .then_some([0; 6]),
            res_calls: [0; 2],
            wt: Dev::new(k * 4)?,
            yg: Dev::new(k * ff * 4)?,
            yu: Dev::new(k * ff * 4)?,
            hh: Dev::new(k * ff * 4)?,
            yd: Dev::new(k * n * 4)?,
            shg: Dev::new(n_sh * 4)?,
            shu: Dev::new(n_sh * 4)?,
            shh: Dev::new(n_sh * 4)?,
            sho: Dev::new(n * 4)?,
            mo: Dev::new(n * 4)?,
            fo: Dev::new(n * 4)?,
            mask: Dev::new(kv_cells * 2)?,
            cmask,
            scr: Dev::new(nh * pbmax * (lat + 2) * 4 + 64)?,
            erow: Dev::new(rows * erow_bytes)?,
            erows: Dev::new(rows * hp.engram.head_dim * 4)?,
            ekv: Dev::new((hc + 1) * n * 4)?,
            escr: Dev::new((4 * hc * n + 16) * 4)?,
            egate: Dev::new(hc * 4)?,
            hc_out: Dev::new(n * 4)?,
            rn: Dev::new(n * 4)?,
            logits: Dev::new(hp.n_vocab.max(cat.output.ne[1] as usize) * 4)?,
            st_dev: [Dev::new(sg * k)?, Dev::new(su * k)?, Dev::new(sd * k)?],
            st_host: [
                Pinned::new(sg * k)?,
                Pinned::new(su * k)?,
                Pinned::new(sd * k)?,
            ],
            cell_pos: vec![-1; NRAW],
            hist: Vec::new(),
            pos: 0,
            staged_bytes: 0,
            t_stage: 0.0,
            prof: std::env::var("TALUS_DS_PROF")
                .is_ok_and(|v| v == "1")
                .then(|| (Instant::now(), [0.0; PROF_N], 0)),
            store,
            picks: std::env::var_os("TALUS_DS_PICKS")
                .filter(|v| !v.is_empty())
                .map(|v| (v.into(), vec![0; 2 * hp.n_layer * hp.n_expert])),
            mtp_trace: std::env::var_os("TALUS_DS_MTP_TRACE")
                .filter(|v| !v.is_empty() && !hp.dspark.target_layers.is_empty())
                .map(|v| (v.into(), Vec::new(), Vec::new())),
            gate_probe: None,
            base_l38_gate,
            gate_on_demand: None,
            gate_recovery: None,
            ids_trace: std::env::var_os("TALUS_DS_IDS_TRACE")
                .filter(|v| !v.is_empty())
                .map(|v| (v.into(), Vec::new())),
            hp,
            lib,
            tk,
            s,
            files,
            layers,
            cut,
            tok_embd: cat.tok_embd.clone(),
            output,
            output_norm,
            engram_reader,
            eg_pf_on: std::env::var("TALUS_DS_EG_PF").map_or(true, |v| v.trim() != "0"),
            ra_floor: opts
                .xstore_auto
                .then_some(((opts.floor_gib + opts.margin_gib) * (1u64 << 30) as f64) as u64),
            pf_ovl,
            pf_geom: (bpf, ncmax, kv_cells, opts.pb768.max(8), opts.fa_dense),
            pf_logged: false,
            pf_keep: 0,
            pf_k0: 0,
            pf_trim_end: None,
            pf_sparse: false,
            pf_mmq: false,
            eg_pf: None,
            vd: None,
            dsp: None,
            cap_only: None,
            dsp_pf_end: 0,
            rope,
            opts,
            cat,
        };
        sync(eng.s)?;
        if let Some(c) = dsp_cat {
            let td = Instant::now();
            let g = eng.dspark_load(&c)?;
            eng.dsp = Some(g);
            eprintln!(
                "ds41: {} (TALUS_DS_DSPARK; loaded in {:.1} s)",
                c.summary(),
                td.elapsed().as_secs_f64()
            );
        }
        if cap_worker {
            let tl = eng.hp.dspark.target_layers.clone();
            if tl.iter().any(|il| !eng.layers.range().contains(il)) {
                return Err(bad(format!(
                    "TALUS_DS_CLUSTER_DSPARK: target layers {tl:?} are not all on this stage"
                )));
            }
            eng.cap_only = Some(dspark_gpu::DspCap::new(tl)?);
        }
        eprintln!("ds41: engine ready in {:.1} s", t0.elapsed().as_secs_f64());
        if let Some(sp) = eng.opts.cluster.clone() {
            if sp.role == talus_cluster::Role::Head {
                eng.connect_worker(&sp.addr)?;
            }
        }
        Ok(eng)
    }

    pub fn n_vocab(&self) -> usize {
        self.output.n_out
    }

    /// Forget the sequence (KV rings, compressed rows, Engram history).
    pub fn reset(&mut self) -> Result<()> {
        self.remote_ctl(cluster::Ctl::Reset)?;
        for (_, l) in self.layers.iter() {
            memset(l.kc.p, 0, l.kc.bytes)?;
            if let Some(c) = &l.comp {
                memset(c.c.p, 0, c.c.bytes)?;
                memset(c.ring_k.p, 0, c.ring_k.bytes)?;
                memset(c.ring_g.p, 0, c.ring_g.bytes)?;
            }
        }
        self.cell_pos.iter_mut().for_each(|c| *c = -1);
        self.hist.clear();
        self.pos = 0;
        if let Some(g) = &self.dsp {
            self.dspark_reset(g);
        }
        Ok(())
    }

    // ---- kernel wrappers ----
    fn q8(&self, x: *const f32, xq: *mut c_void, n_in: usize, ncols: usize) -> Result<()> {
        // SAFETY: device buffers sized by the caller; ctx and stream live.
        ck(
            unsafe {
                (self.lib.ds.tk_quantize_q8_1)(
                    self.tk,
                    x,
                    xq,
                    n_in as i32,
                    ncols as i32,
                    self.s as _,
                )
            },
            "tk_quantize_q8_1",
        )
    }
    fn mv(&self, d: &Dense, xq: *const c_void, y: *mut f32) -> Result<()> {
        // SAFETY: weight / x / y sized by the tensor dims.
        ck(
            unsafe {
                (self.lib.ds.dense_mmvq)(
                    d.ty,
                    d.w.p,
                    xq,
                    y,
                    d.n_in as c_int,
                    d.n_out as c_int,
                    1,
                    self.s as _,
                )
            },
            "talus_ds_dense_mmvq",
        )
    }
    fn gemv(&self, d: &Dense, x: *const f32, y: *mut f32) -> Result<()> {
        self.q8(x, self.xq.p, d.n_in, 1)?;
        self.mv(d, self.xq.p, y)
    }
    fn rms(&self, x: *const f32, w: &Dev, y: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ck(
            unsafe {
                (self.lib.ds.rms_mul)(x, w.f(), y, 1, n as c_int, self.hp.rms_eps, self.s as _)
            },
            "talus_ds_rms_mul",
        )
    }
    fn bf(&self, w: &Dev, x: *const f32, y: *mut f32, n_in: usize, n_out: usize) -> Result<()> {
        // SAFETY: BF16 [n_out][n_in] weight.
        ck(
            unsafe { (self.lib.ds.bf16_mv)(w.p, x, y, n_in as c_int, n_out as c_int, self.s as _) },
            "talus_ds_bf16_mv",
        )
    }
    fn f16(&self, x: *const f32, y: *mut c_void, n: usize) -> Result<()> {
        // SAFETY: n elements.
        ck(
            unsafe { (self.lib.ds.f32_to_f16)(x, y, n as c_int, self.s as _) },
            "talus_ds_f32_to_f16",
        )
    }
    fn rope(
        &self,
        ratio: usize,
        x: *const f32,
        y: *mut f32,
        ne0: usize,
        rows: usize,
        n_offs: usize,
        pos: usize,
        fwd: bool,
    ) -> Result<()> {
        let r = &self.rope;
        let nrot = self.hp.rope.n_rot as c_int;
        // SAFETY: [rows][ne0] floats.
        let rc = unsafe {
            if ratio == 0 {
                (self.lib.ds.rope)(
                    x,
                    y,
                    ne0 as c_int,
                    rows as c_int,
                    nrot,
                    n_offs as c_int,
                    pos as c_int,
                    r.theta_plain,
                    1.0,
                    fwd as c_int,
                    self.s as _,
                )
            } else {
                (self.lib.ds.rope_yarn)(
                    x,
                    y,
                    ne0 as c_int,
                    rows as c_int,
                    nrot,
                    n_offs as c_int,
                    pos as c_int,
                    r.theta_c,
                    r.fscale,
                    r.ext,
                    r.attn_f,
                    r.corr0,
                    r.corr1,
                    fwd as c_int,
                    self.s as _,
                )
            }
        };
        ck(rc, "talus_ds_rope")
    }

    /// `rope` of `rows` rows where row i is at position pos + i / rpp (bitwise the per-position calls; x == y ok).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_b(
        &self,
        ratio: usize,
        x: *const f32,
        y: *mut f32,
        ne0: usize,
        rows: usize,
        n_offs: usize,
        pos: usize,
        rpp: usize,
        fwd: bool,
    ) -> Result<()> {
        self.rope_bp(ratio, x, y, ne0, rows, n_offs, pos, rpp, 1, fwd)
    }

    /// `rope_b` with row r at position pos + (r / rpp) * pstep.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_bp(
        &self,
        ratio: usize,
        x: *const f32,
        y: *mut f32,
        ne0: usize,
        rows: usize,
        n_offs: usize,
        pos: usize,
        rpp: usize,
        pstep: usize,
        fwd: bool,
    ) -> Result<()> {
        let r = &self.rope;
        let nrot = self.hp.rope.n_rot as c_int;
        // SAFETY: [rows][ne0] floats.
        let rc = unsafe {
            if ratio == 0 {
                (self.lib.ds.rope_b)(
                    x,
                    y,
                    ne0 as c_int,
                    rows as c_int,
                    nrot,
                    n_offs as c_int,
                    pos as c_int,
                    rpp as c_int,
                    pstep as c_int,
                    r.theta_plain,
                    1.0,
                    fwd as c_int,
                    self.s as _,
                )
            } else {
                (self.lib.ds.rope_yarn_b)(
                    x,
                    y,
                    ne0 as c_int,
                    rows as c_int,
                    nrot,
                    n_offs as c_int,
                    pos as c_int,
                    rpp as c_int,
                    pstep as c_int,
                    r.theta_c,
                    r.fscale,
                    r.ext,
                    r.attn_f,
                    r.corr0,
                    r.corr1,
                    fwd as c_int,
                    self.s as _,
                )
            }
        };
        ck(rc, "talus_ds_rope_b")
    }

    /// `rope_b` with fwd false that also writes y in FP16 to `yh` ([rows][ne0] halves; TALUS_DS_PF_ROPE_H).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rope_bwd_h(
        &self,
        ratio: usize,
        x: *const f32,
        y: *mut f32,
        yh: *mut c_void,
        ne0: usize,
        rows: usize,
        n_offs: usize,
        pos: usize,
        rpp: usize,
    ) -> Result<()> {
        let r = &self.rope;
        let yarn = ratio != 0;
        // SAFETY: x / y [rows][ne0] floats, yh [rows][ne0] halves.
        let rc = unsafe {
            (self.lib.ds.rope_bwd_h)(
                x,
                y,
                yh,
                ne0 as c_int,
                rows as c_int,
                self.hp.rope.n_rot as c_int,
                n_offs as c_int,
                pos as c_int,
                rpp as c_int,
                1,
                yarn as c_int,
                if yarn { r.theta_c } else { r.theta_plain },
                r.fscale,
                r.ext,
                if yarn { r.attn_f } else { 1.0 },
                r.corr0,
                r.corr1,
                self.s as _,
            )
        };
        ck(rc, "talus_ds_rope_bwd_h")
    }
    fn hc_mixes(&self, x: *const f32, w: &[Dev; 3], m: &[Dev; 4]) -> Result<()> {
        self.hc_mixes_p(x, w, [m[0].f(), m[1].f(), m[2].f(), m[3].f()])
    }
    fn hc_mixes_p(&self, x: *const f32, w: &[Dev; 3], m: [*mut f32; 4]) -> Result<()> {
        let hp = &self.hp;
        // SAFETY: fn [mix][hc n], base [mix], scale [3]; outputs sized at load.
        ck(
            unsafe {
                (self.lib.ds.hc_mixes)(
                    x,
                    w[0].f(),
                    w[2].f(),
                    w[1].f(),
                    hp.hc_mult as c_int,
                    hp.n_embd as c_int,
                    hp.rms_eps,
                    hp.hc_eps,
                    hp.hc_iters as c_int,
                    self.hxn.f(),
                    m[0],
                    m[1],
                    m[2],
                    m[3],
                    self.s as _,
                )
            },
            "talus_ds_hc_mixes",
        )
    }
    fn hc_pre(&self, x: *const f32, w: *const f32, y: *mut f32) -> Result<()> {
        // SAFETY: [hc][n] -> [n].
        ck(
            unsafe {
                (self.lib.ds.hc_pre)(
                    x,
                    w,
                    y,
                    self.hp.hc_mult as c_int,
                    self.hp.n_embd as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_pre",
        )
    }
    fn hc_post(&self, x: *const f32, res: *const f32, m: &[Dev; 4], y: *mut f32) -> Result<()> {
        self.hc_post_p(x, res, m[2].f(), m[3].f(), y)
    }
    fn hc_post_p(
        &self,
        x: *const f32,
        res: *const f32,
        post: *const f32,
        comb: *const f32,
        y: *mut f32,
    ) -> Result<()> {
        // SAFETY: y does not alias res (ping-pong a / b).
        ck(
            unsafe {
                (self.lib.ds.hc_post)(
                    x,
                    res,
                    post,
                    comb,
                    y,
                    self.hp.hc_mult as c_int,
                    self.hp.n_embd as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_post",
        )
    }

    fn vis(&self, ratio: usize, t: usize) -> Vis {
        if ratio == 0 {
            return Vis::default();
        }
        let nv = (t + 1) / ratio;
        let nc = if nv == 0 {
            0
        } else {
            nv.div_ceil(256).max(1) * 256
        };
        Vis {
            nv,
            nc,
            ks: nc.min(self.hp.idx_topk),
        }
    }

    fn cmask_of(&self, ratio: usize) -> &Dev {
        &self.cmask.iter().find(|(r, _)| *r == ratio).unwrap().1
    }

    /// Raw cells of the dense layout at step t (llama.cpp's KV n_kv: max(256, pad256(t+1))).
    fn n_raw(&self, t: usize) -> usize {
        if self.opts.fa_dense {
            (t + 1).div_ceil(256).max(1) * 256
        } else {
            NRAW
        }
    }

    fn fa_pb(&self, nkv: usize) -> usize {
        if self.opts.fa_dense {
            return llama_fa_pb(nkv, self.opts.fa_bpw, self.opts.fa_pb0);
        }
        match nkv {
            256 => 4,
            512 => 8,
            _ => self.opts.pb768,
        }
    }

    fn set_step(&mut self, t: usize) -> Result<()> {
        if self.opts.fa_dense {
            let win = self.hp.swa;
            let nr = self.n_raw(t);
            let m: Vec<u16> = (0..nr)
                .map(|c| {
                    if c <= t && t - c < win {
                        0x0000
                    } else {
                        0xFC00
                    }
                })
                .collect();
            h2d_async(self.mask.p, m.as_ptr().cast(), nr * 2, self.s)?;
            return self.set_cmasks(t);
        }
        self.cell_pos[t % NRAW] = t as i64;
        let win = self.hp.swa as i64;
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
        h2d_async(self.mask.p, m.as_ptr().cast(), NRAW * 2, self.s)?;
        self.set_cmasks(t)
    }

    fn set_cmasks(&self, t: usize) -> Result<()> {
        for (r, d) in &self.cmask {
            let v = self.vis(*r, t);
            if v.nc > 0 {
                let cm: Vec<u16> = (0..v.nc)
                    .map(|j| if j < v.nv { 0x0000 } else { 0xFC00 })
                    .collect();
                h2d_async(d.p, cm.as_ptr().cast(), v.nc * 2, self.s)?;
            }
        }
        // the host vectors die here: wait for the copies
        sync(self.s)
    }

    fn attention(&self, il: usize, t: usize, dd: Option<&Dump>) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        self.gemv(
            l.decode_q_a.as_ref().unwrap_or(&l.q_a),
            self.xn.f(),
            self.qa.f(),
        )?;
        self.gemv(&l.kv, self.xn.f(), self.kvr.f())?;
        self.rms(self.qa.f(), &l.q_a_norm, self.qr.f(), hp.q_lora)?;
        self.gemv(&l.q_b, self.qr.f(), self.qb.f())?;
        let p = CoreP {
            xn: self.xn.f(),
            qr: self.qr.f(),
            qb: self.qb.f(),
            kvr: self.kvr.f(),
            mask: self.mask.p,
            sel_off: 0,
            cmask: None,
            der: self.der.f(),
            defer: None,
            pre: None,
            phase: CorePhase::Full,
            chain: false,
        };
        self.attn_core(il, t, dd, &p)?;
        self.attn_out(il, t, dd)
    }

    /// The compressor step of token t: its kv / gate rows into the ring (from `pre` when the chunk precomputed them),
    /// and at a block end the pooled, normed, roped compressed row and its index key into the cache.
    fn comp_step(
        &self,
        il: usize,
        t: usize,
        xn: *const f32,
        pre: Option<PreRows>,
        dd: Option<&Dump>,
    ) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (lat, nrot) = (hp.head_dim, hp.rope.n_rot);
        let nope = lat - nrot;
        let r = l.ratio;
        let id = hp.idx_dim;
        let cs = lat + id;
        if let Some(c) = &l.comp {
            let row = t % c.ratio;
            if let Some(pr) = pre {
                d2d_async(c.ring_k.at(row * lat * 4), pr.ck.cast(), lat * 4, self.s)?;
                if c.gate.is_some() {
                    d2d_async(c.ring_g.at(row * lat * 4), pr.cg.cast(), lat * 4, self.s)?;
                }
            } else {
                self.bf(&c.kv, xn, c.ring_k.at(row * lat * 4).cast(), hp.n_embd, lat)?;
                if let Some(g) = &c.gate {
                    self.bf(g, xn, c.ring_g.at(row * lat * 4).cast(), hp.n_embd, lat)?;
                }
            }
            if (t + 1) % c.ratio == 0 {
                let slot = t / c.ratio;
                let wpos = t + 1 - c.ratio;
                if slot >= c.c_rows {
                    return Err(bad(format!("position {t} past max_ctx")));
                }
                let gate = if c.gate.is_some() {
                    c.ring_g.f() as *const f32
                } else {
                    std::ptr::null()
                };
                // SAFETY: ring [ratio][lat] rows, out [lat].
                ck(
                    unsafe {
                        (self.lib.ds.comp_pool)(
                            c.ring_k.f(),
                            gate,
                            self.cp.f(),
                            lat as c_int,
                            c.ratio as c_int,
                            lat as c_int,
                            self.s as _,
                        )
                    },
                    "talus_ds_comp_pool",
                )?;
                self.rms(self.cp.f(), &c.norm, self.cl.f(), lat)?;
                if let Some(d) = dd {
                    self.dump(d, "comp_latent", Some(il), t, self.cl.f(), lat)?;
                }
                self.rope(r, self.cl.f(), self.cr.f(), lat, 1, nope, wpos, true)?;
                self.f16(self.cr.f(), c.c.at(slot * cs * 2), lat)?;
                self.bf(&c.idx_k, self.cl.f(), self.ikr.f(), lat, id)?;
                self.rms(self.ikr.f(), &c.idx_k_norm, self.ikn.f(), id)?;
                self.rope(r, self.ikn.f(), self.ikr2.f(), id, 1, id - nrot, wpos, true)?;
                self.f16(self.ikr2.f(), c.c.at((slot * cs + lat) * 2), id)?;
            }
        }
        Ok(())
    }

    /// The per-token attention core (rope, ring / compressor writes, indexer, gather, FA, rope back) on the
    /// projections in `p`; decode passes its own buffers, prefill one token's rows of the chunk buffers.
    /// Returns the token's n_kv (raw cells + gathered rows).
    fn attn_core(&self, il: usize, t: usize, dd: Option<&Dump>, p: &CoreP) -> Result<usize> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (lat, nh, nrot) = (hp.head_dim, hp.n_head, hp.rope.n_rot);
        let nope = lat - nrot;
        let r = l.ratio;
        let pre_only = matches!(p.phase, CorePhase::IdxPre { .. });
        if p.chain && (p.defer.is_none() || dd.is_some()) {
            return Err(bad(
                "VCHAIN: chained core without VFA defer buffers or with dumps".to_string(),
            ));
        }
        if !pre_only && !p.chain {
            let qd = p.defer.map_or(self.q.f(), |d| d.0);
            self.rope(r, p.qb, qd, lat, nh, nope, t, true)?;
            self.rms(p.kvr, &l.kv_norm, self.kvn.f(), lat)?;
            self.rope(r, self.kvn.f(), self.kvo.f(), lat, 1, nope, t, true)?;
            if let Some(d) = dd {
                self.dump(d, "attn_norm", Some(il), t, p.xn, hp.n_embd)?;
                self.dump(d, "qr_norm", Some(il), t, p.qr, hp.q_lora)?;
                self.dump(d, "q", Some(il), t, self.q.f(), nh * lat)?;
                self.dump(d, "kv", Some(il), t, self.kvo.f(), lat)?;
            }
            let raw_row = if self.opts.fa_dense { t } else { t % NRAW };
            self.f16(self.kvo.f(), l.kc.at(raw_row * lat * 2), lat)?;
        }
        let v = self.vis(r, t);
        let (id, ih) = (hp.idx_dim, hp.idx_heads);
        let cs = lat + id;
        if p.phase != CorePhase::Post {
            self.comp_step(il, t, p.xn, p.pre, dd)?;
        }
        if pre_only && !(r > 0 && v.nc > 0 && l.idx.is_some()) {
            return Ok(0);
        }
        let nraw = self.n_raw(t);
        let mut nkv = nraw;
        if r > 0 && v.nc > 0 {
            let csrc = self.layers[hp.kv_source_of(il).unwrap()]
                .comp
                .as_ref()
                .unwrap();
            let cmask = p.cmask.unwrap_or_else(|| self.cmask_of(r).p);
            if let (Some(x), false) = (&l.idx, p.phase == CorePhase::Post) {
                let (iq_d, iw_d) = match p.phase {
                    CorePhase::IdxPre { iq, iw } => (iq, iw),
                    _ => (self.iq.f(), self.iw.f()),
                };
                let (iqr, iw) = match p.pre {
                    Some(pr) => (pr.iqr, pr.iw),
                    None => {
                        self.bf(&x.q_b, p.qr, self.iqr.f(), hp.q_lora, ih * id)?;
                        (self.iqr.f() as *const f32, std::ptr::null())
                    }
                };
                self.rope(r, iqr, iq_d, id, ih, id - nrot, t, true)?;
                let iw = if iw.is_null() {
                    self.bf(&x.proj, p.xn, iw_d, hp.n_embd, ih)?;
                    iw_d as *const f32
                } else if pre_only {
                    return Err(bad("VIDX: precomputed indexer rows in a verify".to_string()));
                } else {
                    iw
                };
                if pre_only {
                    return Ok(0);
                }
                let wscale = 1.0 / ((id * ih) as f32).sqrt();
                // SAFETY: C rows [nc][cs] f16 (index keys at +lat), mask [nc], scores [nc].
                ck(
                    unsafe {
                        (self.lib.ds.lidx)(
                            self.iq.f(),
                            csrc.c.at(lat * 2),
                            cs as c_int,
                            iw,
                            wscale,
                            cmask,
                            x.sc.f(),
                            ih as c_int,
                            v.nc as c_int,
                            self.s as _,
                        )
                    },
                    "talus_ds_lidx",
                )?;
                // SAFETY: scores [nc] -> ids [ks].
                ck(
                    unsafe {
                        (self.lib.ds.topk_sorted)(
                            x.sc.f(),
                            v.nc as c_int,
                            v.ks as c_int,
                            x.sel.i().add(p.sel_off),
                            self.s as _,
                        )
                    },
                    "talus_ds_topk_sorted",
                )?;
                if let Some(d) = dd {
                    self.dump(d, "idx_score", Some(il), t, x.sc.f(), v.nc)?;
                    self.dump(
                        d,
                        "comp_top_k_sorted",
                        Some(il),
                        t,
                        x.sel.i().wrapping_add(p.sel_off).cast(),
                        v.ks,
                    )?;
                }
            }
            let sel = self.layers[hp.idx_source_of(il).unwrap()]
                .idx
                .as_ref()
                .unwrap();
            // SAFETY: gathers ks rows of C after the raw cells of kc, their mask after the raw mask.
            ck(
                unsafe {
                    (self.lib.ds.gather_sel)(
                        csrc.c.p,
                        cs as c_int,
                        sel.sel.i().add(p.sel_off),
                        v.ks as c_int,
                        v.nv as c_int,
                        p.defer.map_or(l.kc.at(nraw * lat * 2), |d| d.1),
                        p.mask.cast::<u8>().add(nraw * 2).cast(),
                        self.s as _,
                    )
                },
                "talus_ds_gather_sel",
            )?;
            nkv = nraw + v.ks;
        }
        if p.defer.is_some() {
            return Ok(nkv);
        }
        let pb = self.fa_pb(nkv);
        // SAFETY: q [nh][lat], K [nkv][lat] f16, mask [nkv] f16, scratch for pbmax.
        ck(
            unsafe {
                (self.lib.ds.fa_decode)(
                    self.q.f(),
                    l.kc.p,
                    p.mask,
                    l.sinks.f(),
                    self.fa.f(),
                    nh as c_int,
                    nkv as c_int,
                    1.0 / (lat as f32).sqrt(),
                    pb as c_int,
                    self.scr.f(),
                    self.s as _,
                )
            },
            "talus_ds_fa_decode",
        )?;
        self.rope(r, self.fa.f(), p.der, lat, nh, nope, t, false)?;
        if let Some(d) = dd {
            self.dump(d, "attn_comp", Some(il), t, self.fa.f(), nh * lat)?;
            self.dump(d, "attn_derope", Some(il), t, p.der, nh * lat)?;
        }
        Ok(nkv)
    }

    fn attn_out(&self, il: usize, t: usize, dd: Option<&Dump>) -> Result<()> {
        self.attn_out_p(il, t, dd, self.der.f(), self.wo.f(), self.attn_out.f())
    }

    fn attn_out_p(
        &self,
        il: usize,
        t: usize,
        dd: Option<&Dump>,
        der: *const f32,
        wo: *mut f32,
        out: *mut f32,
    ) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (lat, nh) = (hp.head_dim, hp.n_head);
        // grouped output LoRA: group g maps nh*lat/G inputs to o_lora outputs
        let g_n = hp.o_groups;
        let gin = nh * lat / g_n;
        self.q8(der, self.xq.p, nh * lat, 1)?;
        for g in 0..g_n {
            let d = &l.out_a;
            let w = d.w.at(g * hp.o_lora * d.row_bytes);
            let x = self.xq.at(g * (gin / 32) * 36);
            // SAFETY: group slices of out_a / x_q8_1 / wo.
            ck(
                unsafe {
                    (self.lib.ds.dense_mmvq)(
                        d.ty,
                        w,
                        x,
                        wo.add(g * hp.o_lora),
                        gin as c_int,
                        hp.o_lora as c_int,
                        1,
                        self.s as _,
                    )
                },
                "talus_ds_dense_mmvq",
            )?;
        }
        if let Some(d) = dd {
            self.dump(d, "attn_wo_a", Some(il), t, wo, g_n * hp.o_lora)?;
        }
        self.gemv(&l.out_b, wo, out)
    }

    /// TALUS_DS_RES=expert, decode: map the router's k ids to slots; misses go to the staging slots after the resident
    /// ones (IQ1_S down repacked to R4 on the device, as the resident rows), from the prefetch buffers when predicted
    /// (TALUS_DS_RES_PF=2), not at all when the slot still holds the expert (RES_PF >= 1), else read now; slot ids ->
    /// `hids`. Called after `sync` (the previous layer's kernels may still read st_dev / the staging slots).
    fn stage_hybrid(&mut self, il: usize) -> Result<()> {
        let k = self.hp.n_expert_used;
        let mut ids = vec![0i32; k];
        match &self.ovl {
            // the ids were copied to pinned memory before the event; the shared expert may still run
            Some(o) => o.ev.wait()?,
            None => sync(self.s)?,
        }
        let ta = Instant::now();
        self.res_calls[0] += 1;
        let r = self.stage_hybrid_ids(il, &mut ids);
        self.res_t[0] += ta.elapsed().as_secs_f64();
        r
    }

    /// `stage_hybrid` after its sync (timed as GPU idle).
    fn stage_hybrid_ids(&mut self, il: usize, ids: &mut [i32]) -> Result<()> {
        let k = ids.len();
        match &self.ovl {
            // SAFETY: k i32 written by the d2h before the waited event.
            Some(o) => unsafe {
                std::ptr::copy_nonoverlapping(o.ids.p.cast::<i32>(), ids.as_mut_ptr(), k)
            },
            None => d2h(ids.as_mut_ptr().cast(), self.ids.p, k * 4)?,
        }
        let sid = self.stage_misses(il, ids)?;
        match &self.ovl {
            Some(o) => {
                // SAFETY: pinned k i32; the previous layer's async copy from it finished before the waited event.
                unsafe { std::ptr::copy_nonoverlapping(sid.as_ptr(), o.sid.p.cast::<i32>(), k) };
                h2d_async(self.hids.p, o.sid.p, k * 4, self.s)
            }
            None => h2d(self.hids.p, sid.as_ptr().cast(), k * 4),
        }
    }

    /// TALUS_DS_XCACHE: slot ids for one call and the loads (expert, absolute slot) it needs; builds the layer's owner /
    /// recency arrays from the current slot map on first use (resident picks stamped 1, empty staging slots 0).
    fn xc_assign(&mut self, il: usize, ids: &[i32]) -> Result<(Vec<i32>, Vec<(i32, usize)>)> {
        let k = self.hp.n_expert_used;
        let Experts::Hybrid { slot, n_res, .. } = &mut self.layers[il].exp else {
            unreachable!()
        };
        let xs = self.xc.as_mut().unwrap();
        if xs[il].is_none() {
            let n = *n_res + k;
            let mut owner = vec![-1i32; n];
            let mut stamp = vec![0u64; n];
            let seed: Vec<bool> = slot.iter().map(|&sl| sl >= 0).collect();
            for (e, &sl) in slot.iter().enumerate() {
                if sl >= 0 {
                    owner[sl as usize] = e as i32;
                    stamp[sl as usize] = 1;
                }
            }
            if xs.iter().all(|x| x.is_none()) {
                eprintln!(
                    "ds41: TALUS_DS_XCACHE=1: hybrid layers' slots are an LRU expert cache (seeded with the resident picks); warm {}",
                    xcache_warm()
                );
            }
            xs[il] = Some(XcLayer { owner, stamp, seed });
        }
        self.xc_clock += 1;
        let mut ev = Vec::new();
        let xl = xs[il].as_mut().unwrap();
        let lo = if self.xc_verify && xcache_vprot() {
            *n_res
        } else {
            0
        };
        let r = xc_pick(slot, xl, ids, self.xc_clock, &mut ev, lo)
            .map_err(|e| bad(format!("TALUS_DS_XCACHE layer {il}: {e}")))?;
        self.res_cnt[0] += r.1.len() as u64;
        let w = xcache_warm();
        if w == 1 || w == 2 {
            ev.retain(|&e| w >= 2 || xl.seed[e as usize]);
            if !ev.is_empty() {
                // with xcache the RES_PF=2 prefetch is off, so its "issued" counter reports the warm hints
                self.res_cnt[3] += ev.len() as u64;
                self.xc_hint(il, &ev, POSIX_FADV_WILLNEED)?;
            }
        }
        Ok(r)
    }

    /// TALUS_DS_XCACHE_WARM: queue page-cache `advice` for experts `es` of layer `il` (all three tensors) to the hint thread.
    fn xc_hint(&mut self, il: usize, es: &[i32], advice: c_int) -> Result<()> {
        if self.xc_warm.is_none() {
            let fds: Vec<c_int> = self
                .files
                .iter()
                .map(std::os::fd::AsRawFd::as_raw_fd)
                .collect();
            let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, u64, u64, c_int)>>();
            std::thread::Builder::new()
                .name("ds41-xc-warm".into())
                .spawn(move || {
                    for v in rx {
                        for (sh, off, len, adv) in v {
                            // SAFETY: fds stay open for the engine's life (the sender is dropped with it first).
                            unsafe { posix_fadvise(fds[sh], off as i64, len as i64, adv) };
                        }
                    }
                })
                .map_err(|e| bad(format!("xcache warm thread: {e}")))?;
            self.xc_warm = Some(tx);
        }
        let locs = &self.layers[il].locs;
        let v: Vec<(usize, u64, u64, c_int)> = es
            .iter()
            .flat_map(|&e| {
                locs.iter().map(move |t| {
                    let eb = t.expert_bytes();
                    (t.shard, t.file_off + e as u64 * eb, eb, advice)
                })
            })
            .collect();
        let _ = self.xc_warm.as_ref().unwrap().send(v);
        Ok(())
    }

    /// The hybrid layer's staging-slot ids of the routed `ids` (any count whose distinct non-resident experts fit the
    /// k staging slots): misses read into the staging buffers and copied / repacked into their slots on the stream.
    fn stage_misses(&mut self, il: usize, ids: &[i32]) -> Result<Vec<i32>> {
        let (sid, load) = self.stage_plan(il, ids)?;
        self.stage_load(il, &load)?;
        Ok(sid)
    }

    /// Slot assignment for `ids` (xcache LRU / VPROT, or the static ring): (slot id per routed id, experts to load as
    /// (expert, absolute slot)). Updates the slot map; reads nothing.
    #[allow(clippy::type_complexity)]
    pub(super) fn stage_plan(
        &mut self,
        il: usize,
        ids: &[i32],
    ) -> Result<(Vec<i32>, Vec<(i32, usize)>)> {
        // (slot id per routed expert, experts to load as (expert, absolute slot))
        let (sid, load) = if self.xc.is_some() {
            self.xc_assign(il, ids)?
        } else {
            let k = ids.len();
            let l = &self.layers[il];
            let Experts::Hybrid { slot, n_res, .. } = &l.exp else {
                unreachable!()
            };
            let ne = slot.len();
            let mut sid = vec![0i32; k];
            let mut miss = Vec::new();
            for (j, &e) in ids.iter().enumerate() {
                if e < 0 || e as usize >= ne {
                    return Err(bad(format!("router id {e} at layer {il}")));
                }
                sid[j] = slot[e as usize];
                if sid[j] < 0 && !miss.contains(&e) {
                    miss.push(e);
                }
            }
            let held = &mut self.res_held[il];
            let pos = res_slots(&miss, held, self.res_pf >= 1);
            for (m, &e) in miss.iter().enumerate() {
                for (j, &x) in ids.iter().enumerate() {
                    if x == e {
                        sid[j] = (*n_res + pos[m].0) as i32;
                    }
                }
                held[pos[m].0] = e;
            }
            self.res_cnt[0] += miss.len() as u64;
            self.res_cnt[1] += pos.iter().filter(|p| !p.1).count() as u64;
            let load: Vec<(i32, usize)> = miss
                .iter()
                .zip(&pos)
                .filter(|(_, p)| p.1)
                .map(|(&e, p)| (e, *n_res + p.0))
                .collect();
            (sid, load)
        };
        Ok((sid, load))
    }

    /// Read `load` (expert, absolute slot) into the staging buffers and copy / repack them into their slots on the stream.
    pub(super) fn stage_load(&mut self, il: usize, load: &[(i32, usize)]) -> Result<()> {
        self.stage_load_on(il, load, None)
    }

    /// `stage_load` with the slot copies / repacks queued on `cs` instead of the main stream (TALUS_DS_VPIN: the
    /// caller reads the misses in place from the pinned staging buffers meanwhile and orders `cs` itself).
    pub(super) fn stage_load_on(
        &mut self,
        il: usize,
        load: &[(i32, usize)],
        cs: Option<hipStream_t>,
    ) -> Result<()> {
        let st = cs.unwrap_or(self.s);
        let l = &self.layers[il];
        let Experts::Hybrid { dev, .. } = &l.exp else {
            unreachable!()
        };
        if !load.is_empty() {
            for (j, d) in dev.iter().enumerate() {
                let need = d.expert_bytes * load.len();
                if self.st_host[j].bytes < need || self.st_dev[j].bytes < need {
                    return Err(bad(format!(
                        "layer {il} tensor {j}: staging buffers {} / {} B < {need} B for {} missed experts",
                        self.st_host[j].bytes,
                        self.st_dev[j].bytes,
                        load.len()
                    )));
                }
            }
            let t0 = Instant::now();
            // prefetched (layer, experts) for this layer: wait for the batch, take what it has
            let mut pre: Vec<Option<usize>> = vec![None; load.len()];
            if let Some((bl, be, b)) = self.res_batch.take() {
                b.wait()?;
                if bl == il {
                    for (m, (e, _)) in load.iter().enumerate() {
                        pre[m] = be.iter().position(|x| x == e);
                    }
                }
            }
            self.res_cnt[2] += pre.iter().filter(|p| p.is_some()).count() as u64;
            self.res_calls[1] += 1;
            let tr = Instant::now();
            let (files, cat, locs) = (&self.files, &self.cat, &l.locs);
            let mut errs: Vec<Result<()>> = Vec::new();
            if let (Some(_), Some(pool)) = (&self.ovl, &self.res_pool) {
                // persistent pool: one job per (tensor, missed expert, split part) into the pinned staging buffers
                let mut jobs = Vec::new();
                for (j, host) in self.st_host.iter().enumerate() {
                    let t = &locs[j];
                    let eb = t.expert_bytes() as usize;
                    let part = eb.div_ceil(stage_split()).max(1);
                    for (m, &(e, _)) in load.iter().enumerate() {
                        let mut o = 0;
                        while o < eb {
                            let len = part.min(eb - o);
                            jobs.push((
                                t.shard,
                                t.file_off + e as u64 * eb as u64 + o as u64,
                                host.p as usize + m * eb + o,
                                len,
                            ));
                            o += len;
                        }
                    }
                }
                let b = std::sync::Arc::new(ReadBatch {
                    left: std::sync::Mutex::new((jobs.len(), None)),
                    cv: std::sync::Condvar::new(),
                });
                for (shard, off, dst, len) in jobs {
                    pool.tx
                        .as_ref()
                        .unwrap()
                        .send(ReadJob {
                            shard,
                            off,
                            dst,
                            len,
                            batch: b.clone(),
                        })
                        .map_err(|_| bad("read pool closed".into()))?;
                }
                errs.push(b.wait());
            } else {
                std::thread::scope(|sc| {
                    let mut hs = Vec::new();
                    for (j, host) in self.st_host.iter_mut().enumerate() {
                        let t = &locs[j];
                        let eb = t.expert_bytes() as usize;
                        let part = eb.div_ceil(stage_split()).max(1);
                        for (m, chunk) in host.slice().chunks_mut(eb).take(load.len()).enumerate() {
                            if pre[m].is_some() {
                                continue;
                            }
                            let e = load[m].0;
                            for (i, sub) in chunk.chunks_mut(part).enumerate() {
                                let off = e as u64 * eb as u64 + (i * part) as u64;
                                hs.push(sc.spawn(move || read_loc(files, cat, t, off, sub)));
                            }
                        }
                    }
                    for h in hs {
                        errs.push(
                            h.join()
                                .unwrap_or_else(|_| Err(bad("stage thread panicked".into()))),
                        );
                    }
                });
            }
            for e in errs {
                e?;
            }
            self.res_t[1] += tr.elapsed().as_secs_f64();
            let th = Instant::now();
            for (j, d) in dev.iter().enumerate() {
                let eb = d.expert_bytes;
                // SAFETY (offsets): slots n_res..n_res + k exist (allocated n_res + k experts); st_* hold k experts.
                let src = |m: usize| -> *mut c_void {
                    match (pre[m], &self.res_host) {
                        (Some(q), Some(h)) => unsafe { h[j].p.cast::<u8>().add(q * eb) }.cast(),
                        _ => unsafe { self.st_host[j].p.cast::<u8>().add(m * eb) }.cast(),
                    }
                };
                // p = absolute slot (resident slots 0..n_res, staging slots after them)
                let dst =
                    |p: usize| -> *mut c_void { unsafe { d.ptr.cast::<u8>().add(p * eb) }.cast() };
                // RES_OVL: queued on the stream from pinned memory (the next layer waits on a later event first)
                let ovl = self.ovl.is_some() || cs.is_some();
                let copy = |dst: *mut c_void, src: *mut c_void| {
                    if ovl {
                        h2d_async(dst, src, eb, st)
                    } else {
                        h2d(dst, src, eb)
                    }
                };
                // TALUS_DS_VMISS (verify): runs of consecutive staged experts whose source (staging, not prefetched)
                // and destination are contiguous go as one copy; the repack below still runs per expert
                let vmiss = self.in_verify && verify::vmiss_on() && ovl;
                let mut done_to = 0usize;
                for (m, &(_, p)) in load.iter().enumerate() {
                    if vmiss && m >= done_to && pre[m].is_none() {
                        let mut e2 = m + 1;
                        while e2 < load.len()
                            && pre[e2].is_none()
                            && (d.layout == ExpLayout::R4 || load[e2].1 == p + (e2 - m))
                        {
                            e2 += 1;
                        }
                        if e2 - m > 1 {
                            let dst0 = if d.layout == ExpLayout::R4 {
                                unsafe { self.st_dev[j].p.cast::<u8>().add(m * eb) }
                                    .cast::<c_void>()
                            } else {
                                dst(p)
                            };
                            h2d_async(dst0, src(m), eb * (e2 - m), st)?;
                            verify::VROW_N[6].fetch_add(
                                (e2 - m - 1) as u64,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                        done_to = if e2 - m > 1 { e2 } else { m };
                    }
                    let merged = m < done_to;
                    if d.layout == ExpLayout::R4 {
                        let sd =
                            unsafe { self.st_dev[j].p.cast::<u8>().add(m * eb) }.cast::<c_void>();
                        if !merged {
                            copy(sd, src(m))?;
                        }
                        // SAFETY: sd one plain expert; dst its staging slot; shapes as the resident rows.
                        ck(
                            unsafe {
                                (self.lib.ds.repack_r4)(
                                    sd,
                                    dst(p),
                                    eb,
                                    1,
                                    d.n_out as c_int,
                                    d.n_in as c_int,
                                    st as _,
                                )
                            },
                            "talus_ds_repack_r4",
                        )?;
                    } else if !merged {
                        copy(dst(p), src(m))?;
                    }
                }
                self.staged_bytes += (eb * load.len()) as u64;
            }
            self.res_t[2] += th.elapsed().as_secs_f64();
            self.t_stage += t0.elapsed().as_secs_f64();
        }
        if self.xc.is_some() && xcache_warm() == 3 && !load.is_empty() {
            // the bytes are in their slots now: drop their page-cache copy (exclusive caching)
            let es: Vec<i32> = load.iter().map(|&(e, _)| e).collect();
            self.res_cnt[3] += es.len() as u64;
            self.xc_hint(il, &es, POSIX_FADV_DONTNEED)?;
        }
        Ok(())
    }

    /// TALUS_DS_RES_PF=2: the next owned layer's router on this layer's FFN input (`xn`), launched right after this
    /// layer's router (outputs in `res_pred`).
    fn res_predict(&mut self, il: usize) -> Result<()> {
        let nl = il + 1;
        let Some(pd) = &self.res_pred else {
            return Ok(());
        };
        if !self.layers.range().contains(&nl)
            || !matches!(self.layers[nl].exp, Experts::Hybrid { .. })
        {
            return Ok(());
        }
        let (n, k, ne) = (self.hp.n_embd, self.hp.n_expert_used, self.hp.n_expert);
        let l = &self.layers[nl];
        // SAFETY: as the layer's router (outputs [ne] / [k] / [k]).
        ck(
            unsafe {
                (self.lib.ds.router)(
                    l.router.f(),
                    l.router_bias.f(),
                    self.xn.f(),
                    n as c_int,
                    ne as c_int,
                    1,
                    n as c_int,
                    k as c_int,
                    self.hp.w_scale,
                    pd[0].f(),
                    pd[1].i(),
                    pd[2].f(),
                    self.s as S,
                )
            },
            "talus_ds_router",
        )
    }

    /// TALUS_DS_RES_PF=2: after this layer's staging, queue reads of the next layer's predicted misses (not resident,
    /// not held in a staging slot) into `res_host`.
    fn res_issue(&mut self, il: usize) -> Result<()> {
        let nl = il + 1;
        if self.res_pred.is_none()
            || !self.layers.range().contains(&nl)
            || !matches!(self.layers[nl].exp, Experts::Hybrid { .. })
        {
            return Ok(());
        }
        let k = self.hp.n_expert_used;
        let mut ids = vec![0i32; k];
        sync(self.s)?;
        d2h(
            ids.as_mut_ptr().cast(),
            self.res_pred.as_ref().unwrap()[1].p,
            k * 4,
        )?;
        if let Some((_, _, b)) = self.res_batch.take() {
            b.wait()?;
        }
        let l = &self.layers[nl];
        let Experts::Hybrid { slot, .. } = &l.exp else {
            unreachable!()
        };
        let held = &self.res_held[nl];
        let mut want: Vec<i32> = Vec::new();
        for &e in &ids {
            if e >= 0
                && (e as usize) < slot.len()
                && slot[e as usize] < 0
                && !held.contains(&e)
                && !want.contains(&e)
            {
                want.push(e);
            }
        }
        if want.is_empty() {
            return Ok(());
        }
        self.res_cnt[3] += want.len() as u64;
        let b = std::sync::Arc::new(ReadBatch {
            left: std::sync::Mutex::new((want.len() * 3, None)),
            cv: std::sync::Condvar::new(),
        });
        let (pool, host) = (
            self.res_pool.as_ref().unwrap(),
            self.res_host.as_ref().unwrap(),
        );
        for (j, t) in l.locs.iter().enumerate() {
            let eb = t.expert_bytes() as usize;
            for (q, &e) in want.iter().enumerate() {
                pool.tx
                    .as_ref()
                    .unwrap()
                    .send(ReadJob {
                        shard: t.shard,
                        off: t.file_off + e as u64 * eb as u64,
                        dst: host[j].p as usize + q * eb,
                        len: eb,
                        batch: b.clone(),
                    })
                    .map_err(|_| bad("read pool closed".into()))?;
            }
        }
        self.res_batch = Some((nl, want, b));
        Ok(())
    }

    fn stage(&mut self, il: usize) -> Result<()> {
        let k = self.hp.n_expert_used;
        let mut ids = vec![0i32; k];
        // the previous layer's kernels may still read the staging buffers
        sync(self.s)?;
        d2h(ids.as_mut_ptr().cast(), self.ids.p, k * 4)?;
        let Experts::Staged { gate, up, down } = &self.layers[il].exp else {
            unreachable!()
        };
        let t0 = Instant::now();
        let locs = [gate, up, down];
        let files = &self.files;
        let cat = &self.cat;
        let mut errs: Vec<Result<()>> = Vec::new();
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for (j, host) in self.st_host.iter_mut().enumerate() {
                let t = locs[j];
                let eb = t.expert_bytes() as usize;
                for (slot, chunk) in host.slice().chunks_mut(eb).take(k).enumerate() {
                    let e = ids[slot];
                    hs.push(sc.spawn(move || read_loc(files, cat, t, e as u64 * eb as u64, chunk)));
                }
            }
            for h in hs {
                errs.push(
                    h.join()
                        .unwrap_or_else(|_| Err(bad("stage thread panicked".into()))),
                );
            }
        });
        for e in errs {
            e?;
        }
        for (j, t) in locs.iter().enumerate() {
            let bytes = t.expert_bytes() as usize * k;
            h2d(self.st_dev[j].p, self.st_host[j].p, bytes)?;
            self.staged_bytes += bytes as u64;
        }
        self.t_stage += t0.elapsed().as_secs_f64();
        Ok(())
    }

    pub(crate) fn set_gate_recovery(
        &mut self,
        path: &Path,
        prefill: bool,
        decode: bool,
        partition: bool,
    ) -> Result<()> {
        use sha2::{Digest, Sha256};
        if self.hp.n_embd != 5120 || self.hp.n_ff_exp != 2304 || self.hp.n_expert != 384 {
            return Err(bad(
                "stock gate recovery requires the pinned L38 dimensions".into(),
            ));
        }
        let l38 = &self.layers[38];
        if partition && (!decode || l38.ty_gu != 16 || l38.ty_up != 17) {
            return Err(bad(
                "partitioned L38 gate requires serial decode and gate/up types 16/17".into(),
            ));
        }
        let policy_file =
            File::open(path).map_err(|e| bad(format!("gate recovery policy: {e}")))?;
        if policy_file
            .metadata()
            .map_err(|e| bad(e.to_string()))?
            .len()
            > 16 * 1024
        {
            return Err(bad("gate recovery policy exceeds 16 KiB".into()));
        }
        let policy: serde_json::Value = serde_json::from_reader(policy_file)
            .map_err(|e| bad(format!("gate recovery policy: {e}")))?;
        let ids = policy["stock_expert_ids"]
            .as_array()
            .ok_or_else(|| bad("gate recovery IDs are missing".into()))?
            .iter()
            .map(|id| {
                id.as_u64()
                    .filter(|&value| value < 384)
                    .map(|value| value as usize)
                    .ok_or_else(|| bad("invalid gate recovery ID".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = policy["weight_sha256"]
            .as_str()
            .ok_or_else(|| bad("gate recovery hash is missing".into()))?;
        if ids.is_empty()
            || ids.len() > 40
            || ids.iter().any(|&id| id >= 384)
            || ids.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(bad(
                "gate recovery requires 1–40 distinct ascending expert IDs".into(),
            ));
        }
        let expert_bytes = 5120 * 2304 / 256 * 74;
        let size = ids.len() * expert_bytes;
        let weights_path = path.with_file_name("stock-gate.bin");
        let weight_file =
            File::open(&weights_path).map_err(|e| bad(format!("gate recovery weights: {e}")))?;
        if weight_file
            .metadata()
            .map_err(|e| bad(e.to_string()))?
            .len()
            != size as u64
        {
            return Err(bad("gate recovery weight extent has the wrong size".into()));
        }
        let mut weights = vec![0u8; size];
        weight_file
            .read_exact_at(&mut weights, 0)
            .map_err(|e| bad(format!("gate recovery read: {e}")))?;
        if format!("{:x}", Sha256::digest(&weights)) != expected {
            return Err(bad("gate recovery weight SHA-256 mismatch".into()));
        }
        let dev = Dev::new(size)?;
        h2d(dev.p, weights.as_ptr().cast(), size)?;
        let mut offsets = [None; 384];
        for (slot, id) in ids.iter().copied().enumerate() {
            offsets[id] = Some(slot * expert_bytes);
        }
        eprintln!(
            "ds41: loaded stock L38 recovery for {} experts, {size} bytes",
            ids.len()
        );
        let partition_slots = partition
            .then(|| Dev::new(6 * size_of::<i32>()))
            .transpose()?;
        self.gate_recovery = Some(GateRecovery {
            offsets,
            dev,
            expert_bytes,
            prefill,
            decode,
            partition_slots,
        });
        Ok(())
    }

    fn restore_stock_gate(&self, il: usize, n: usize, ff: usize, k: usize) -> Result<()> {
        let Some(recovery) = self.gate_recovery.as_ref() else {
            return Ok(());
        };
        if il != 38 || !recovery.decode {
            return Ok(());
        }
        let mut ids = [0i32; 6];
        if k != ids.len() {
            return Err(bad("stock gate recovery requires six routed IDs".into()));
        }
        sync(self.s)?;
        d2h(ids.as_mut_ptr().cast(), self.ids.p, k * 4)?;
        let mut restored = 0;
        for (slot, id) in ids.into_iter().enumerate() {
            let expert = recovery
                .offsets
                .get(id as usize)
                .ok_or_else(|| bad("invalid routed ID in stock gate recovery".into()))?;
            let Some(offset) = expert else { continue };
            // SAFETY: ids[0] is zero; this dispatch reads the single stored expert
            // and writes only the gate slice corresponding to the original route slot.
            ck(
                unsafe {
                    (self.lib.ds.mmvq_ids)(
                        17,
                        recovery.dev.at(*offset),
                        recovery.expert_bytes,
                        self.iota.i(),
                        1,
                        self.xq.p,
                        false,
                        self.yg.at(slot * ff * 4).cast(),
                        n as c_int,
                        ff as c_int,
                        self.s as S,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        -1,
                    )
                },
                "stock L38 recovery IQ2_XS gate",
            )?;
            restored += 1;
        }
        if restored > 0 {
            eprintln!(
                "ds41: static L38 stock expert recovery at {}: {restored}/6",
                self.pos
            );
        }
        Ok(())
    }

    pub(crate) fn set_gate_on_demand(&mut self, top: usize) -> Result<()> {
        let l38 = &self.layers[38];
        if !(1..=6).contains(&top) || l38.ty_gu != 16 || l38.ty_up != 17 {
            return Err(bad(
                "on-demand L38 gate requires 1–6 slots and gate/up types 16/17".into(),
            ));
        }
        let source = self
            .base_l38_gate
            .clone()
            .ok_or_else(|| bad("missing sealed stock L38 gate".into()))?;
        let stride = source.expert_bytes() as usize;
        if source.shard >= self.files.len() || stride != 5120 * 2304 / 256 * 74 {
            return Err(bad("unexpected stock L38 gate extent".into()));
        }
        let bytes = top * stride;
        self.gate_on_demand = Some(GateOnDemand {
            source,
            dev: Dev::new(bytes)?,
            ids: Dev::new(6 * size_of::<i32>())?,
            host: std::sync::Mutex::new(vec![0; bytes]),
            top,
        });
        Ok(())
    }

    fn on_demand_gate(
        &self,
        gate: *const c_void,
        gate_ids: *const i32,
        compact_stride: usize,
        n: usize,
        ff: usize,
        k: usize,
    ) -> Result<()> {
        let mode = self.gate_on_demand.as_ref().unwrap();
        if k != 6 {
            return Err(bad("on-demand L38 gate requires six routed IDs".into()));
        }
        sync(self.s)?;
        let mut routes = [0i32; 6];
        let mut weights = [0f32; 6];
        d2h(routes.as_mut_ptr().cast(), self.ids.p, size_of_val(&routes))?;
        d2h(
            weights.as_mut_ptr().cast(),
            self.wt.p,
            size_of_val(&weights),
        )?;
        if routes.iter().any(|id| !(0..384).contains(id))
            || weights.iter().any(|weight| !weight.is_finite())
        {
            return Err(bad(
                "invalid routed ID or weight for on-demand L38 gate".into()
            ));
        }
        let mut order = [0usize, 1, 2, 3, 4, 5];
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
        let (mut mask, mut packed) = ([false; 6], [0i32; 6]);
        let stride = mode.source.expert_bytes() as usize;
        let mut host = mode
            .host
            .lock()
            .map_err(|_| bad("stock L38 staging lock poisoned".into()))?;
        for (index, &slot) in order[..mode.top].iter().enumerate() {
            let offset = mode.source.file_off + routes[slot] as u64 * stride as u64;
            self.files[mode.source.shard]
                .read_exact_at(&mut host[index * stride..(index + 1) * stride], offset)
                .map_err(|e| bad(format!("read stock L38 gate expert: {e}")))?;
            mask[slot] = true;
            packed[slot] = index as i32;
        }
        h2d(mode.dev.p, host.as_ptr().cast(), host.len())?;
        h2d(mode.ids.p, packed.as_ptr().cast(), size_of_val(&packed))?;
        let runs = self.dispatch_gate_runs(
            mask,
            &mode.dev,
            &mode.ids,
            stride,
            gate,
            gate_ids,
            compact_stride,
            n,
            ff,
        )?;
        eprintln!(
            "ds41: on-demand L38 stock gate at {}: {}/6, {runs} runs",
            self.pos, mode.top
        );
        Ok(())
    }

    fn partition_stock_gate(
        &self,
        gate: *const c_void,
        gate_ids: *const i32,
        compact_stride: usize,
        n: usize,
        ff: usize,
        k: usize,
    ) -> Result<()> {
        let recovery = self.gate_recovery.as_ref().unwrap();
        let stock_slots = recovery.partition_slots.as_ref().unwrap();
        let mut routed = [0i32; 6];
        if k != routed.len() {
            return Err(bad("partitioned L38 gate requires six routed IDs".into()));
        }
        sync(self.s)?;
        d2h(routed.as_mut_ptr().cast(), self.ids.p, size_of_val(&routed))?;
        let mut mask = [false; 6];
        let mut packed = [0i32; 6];
        for (slot, id) in routed.into_iter().enumerate() {
            let offset = recovery
                .offsets
                .get(id as usize)
                .ok_or_else(|| bad("invalid routed ID in partitioned L38 gate".into()))?;
            if let Some(offset) = offset {
                mask[slot] = true;
                packed[slot] = (*offset / recovery.expert_bytes) as i32;
            }
        }
        let count = mask.iter().filter(|&&stock| stock).count();
        if count > 0 {
            h2d(stock_slots.p, packed.as_ptr().cast(), size_of_val(&packed))?;
        }
        let runs = self.dispatch_gate_runs(
            mask,
            &recovery.dev,
            stock_slots,
            recovery.expert_bytes,
            gate,
            gate_ids,
            compact_stride,
            n,
            ff,
        )?;
        if count > 0 {
            eprintln!(
                "ds41: static L38 stock expert recovery at {}: {count}/6",
                self.pos
            );
            eprintln!("ds41: partitioned L38 gate at {}: {runs} runs", self.pos);
        }
        Ok(())
    }

    fn dispatch_gate_runs(
        &self,
        mask: [bool; 6],
        stock_dev: &Dev,
        stock_slots: &Dev,
        stock_stride: usize,
        gate: *const c_void,
        gate_ids: *const i32,
        compact_stride: usize,
        n: usize,
        ff: usize,
    ) -> Result<usize> {
        let mut first = 0;
        let mut runs = 0;
        while first < mask.len() {
            let stock = mask[first];
            let width = mask[first..]
                .iter()
                .take_while(|&&member| member == stock)
                .count();
            let (ty, w, stride, ids) = if stock {
                (
                    17,
                    stock_dev.p.cast_const(),
                    stock_stride,
                    stock_slots.i().cast_const(),
                )
            } else {
                (16, gate, compact_stride, gate_ids)
            };
            // SAFETY: each run uses its own weight format and ID space. It writes only its contiguous destination slots.
            ck(
                unsafe {
                    (self.lib.ds.mmvq_ids)(
                        ty,
                        w,
                        stride,
                        ids.wrapping_add(first),
                        width as c_int,
                        self.xq.p,
                        false,
                        self.yg.at(first * ff * 4).cast(),
                        n as c_int,
                        ff as c_int,
                        self.s as S,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        -1,
                    )
                },
                "stock L38 partitioned gate run",
            )?;
            first += width;
            runs += 1;
        }
        Ok(runs)
    }

    fn gate_probe(&self, il: usize, n: usize, ff: usize, k: usize) -> Result<()> {
        let Some(probe) = self.gate_probe.as_ref() else {
            return Ok(());
        };
        if il != 38 || !probe.positions.contains(&self.pos) {
            return Ok(());
        }
        let file = probe.dir.join(format!("l38-gate-{}.bin", self.pos));
        let prefix_len = (k + n) * 4;
        let mut record = vec![0u8; prefix_len + k * ff * 4];
        sync(self.s)?;
        d2h(record.as_mut_ptr().cast(), self.ids.p, k * 4)?;
        d2h(record[k * 4..].as_mut_ptr().cast(), self.xn.p, n * 4)?;
        if probe.replay {
            let stock = std::fs::read(&file).map_err(|e| bad(format!("gate replay read: {e}")))?;
            if stock.len() != record.len() || stock[..prefix_len] != record[..prefix_len] {
                return Err(bad(format!(
                    "stock gate activation or route mismatch at {}",
                    self.pos
                )));
            }
            h2d(self.yg.p, stock[prefix_len..].as_ptr().cast(), k * ff * 4)?;
            eprintln!("ds41: restored stock L38 gate outputs at {}", self.pos);
        } else {
            d2h(
                record[prefix_len..].as_mut_ptr().cast(),
                self.yg.p,
                k * ff * 4,
            )?;
            std::fs::write(&file, record).map_err(|e| bad(format!("gate capture write: {e}")))?;
            eprintln!("ds41: captured stock L38 gate outputs at {}", self.pos);
        }
        Ok(())
    }

    fn ffn(&mut self, il: usize) -> Result<()> {
        let (n, ff, k) = (self.hp.n_embd, self.hp.n_ff_exp, self.hp.n_expert_used);
        let (n_exp, w_scale) = (self.hp.n_expert, self.hp.w_scale);
        let s = self.s as S;
        {
            let l = &self.layers[il];
            // SAFETY: router F32 [n_exp][n], bias [n_exp]; outputs [n_exp] / [k].
            ck(
                unsafe {
                    (self.lib.ds.router)(
                        l.router.f(),
                        l.router_bias.f(),
                        self.xn.f(),
                        n as c_int,
                        n_exp as c_int,
                        1,
                        n as c_int,
                        k as c_int,
                        w_scale,
                        self.lg.f(),
                        self.ids.i(),
                        self.wt.f(),
                        s,
                    )
                },
                "talus_ds_router",
            )?;
        }
        if self.res_pred.is_some() {
            self.res_predict(il)?;
        }
        if self.picks.is_some() {
            let mut ids = vec![0i32; k];
            sync(self.s)?;
            d2h(ids.as_mut_ptr().cast(), self.ids.p, k * 4)?;
            self.count_picks(1, il, ids.iter().map(|&e| (e, 1)))?;
        }
        if let Some((_, v)) = &mut self.ids_trace {
            let mut ids = vec![0i32; k];
            sync(self.s)?;
            d2h(ids.as_mut_ptr().cast(), self.ids.p, k * 4)?;
            v.push(il as i32);
            v.extend_from_slice(&ids);
        }
        let staged = matches!(self.layers[il].exp, Experts::Staged { .. });
        let sl = self.store.as_ref().and_then(|st| st.layer(il));
        // RES_OVL: ids to pinned memory + event, then the shared expert, all queued before the host stages the misses
        let ovl = self.ovl.is_some()
            && sl.is_none()
            && matches!(self.layers[il].exp, Experts::Hybrid { .. });
        if ovl {
            let o = self.ovl.as_ref().unwrap();
            // SAFETY: pinned k i32 destination; ids [k] on the device, written by the router on this stream.
            ckh(
                unsafe {
                    hip_sys::hipMemcpyAsync(
                        o.ids.p,
                        self.ids.p,
                        k * 4,
                        hip_sys::hipMemcpyDeviceToHost,
                        self.s,
                    )
                },
                "hipMemcpyAsync D2H",
            )?;
            o.ev.record(self.s)?;
            self.q8(self.xn.f(), self.xq.p, n, 1)?;
            self.shared_expert(il)?;
        }
        if let (Some(st), Some(sl)) = (&self.store, &sl) {
            // SAFETY: ids [k] i32 on the device, written by the router on this stream.
            unsafe {
                st.dev.remap(
                    sl.li,
                    il as u16,
                    sl.li as usize,
                    PHASE_DECODE,
                    self.ids.i(),
                    k,
                    None,
                    self.s,
                )?;
                st.dev.wait(sl.li as usize, self.s)?;
            }
        } else if staged {
            self.stage(il)?;
        } else if matches!(self.layers[il].exp, Experts::Hybrid { .. }) {
            self.stage_hybrid(il)?;
        }
        if self.res_pred.is_some() {
            self.res_issue(il)?;
        }
        let l = &self.layers[il];
        let (wg, wu, wd, vd, ids) = match (&l.exp, &sl, &self.store) {
            (Experts::Resident { gate, up, down }, ..) => {
                (gate.ptr, up.ptr, down.ptr, down.ids_ver(), self.ids.i())
            }
            (Experts::Hybrid { dev, .. }, ..) => (
                dev[0].ptr,
                dev[1].ptr,
                dev[2].ptr,
                dev[2].ids_ver(),
                self.hids.i(),
            ),
            (Experts::Staged { .. }, Some(sl), Some(st)) => (
                st.dev.pool_base(sl.class, 0) as _,
                st.dev.pool_base(sl.class, 1) as _,
                st.dev.pool_base(sl.class, 2) as _,
                sl.down_ver,
                st.dev.site_sids(sl.li as usize) as *mut i32,
            ),
            (Experts::Staged { .. }, ..) => (
                self.st_dev[0].p,
                self.st_dev[1].p,
                self.st_dev[2].p,
                -1,
                self.iota.i(),
            ),
        };
        if !ovl {
            self.q8(self.xn.f(), self.xq.p, n, 1)?;
        }
        let dynamic = il == 38 && self.gate_on_demand.is_some();
        let partition = il == 38
            && self
                .gate_recovery
                .as_ref()
                .is_some_and(|r| r.partition_slots.is_some());
        if dynamic {
            self.on_demand_gate(wg, ids, l.eb_gu, n, ff, k)?;
        } else if partition {
            self.partition_stock_gate(wg, ids, l.eb_gu, n, ff, k)?;
        }
        // SAFETY: expert tensors [n_exp | k][expert_bytes]; ids [k]; outputs [k][ff] / [k][n].
        unsafe {
            for product in l
                .gate_up_products(wg, wu, self.yg.f(), self.yu.f())
                .skip(usize::from(partition || dynamic))
            {
                ck(
                    (self.lib.ds.mmvq_ids)(
                        product.ty,
                        product.weight,
                        product.expert_bytes,
                        ids,
                        k as c_int,
                        self.xq.p,
                        false,
                        product.output,
                        n as c_int,
                        ff as c_int,
                        s,
                        product.peer,
                        product.peer_output,
                        -1,
                    ),
                    "talus_ds_mmvq_ids gate/up",
                )?;
            }
        }
        if !partition && !dynamic {
            self.restore_stock_gate(il, n, ff, k)?;
        }
        self.gate_probe(il, n, ff, k)?;
        unsafe {
            ck(
                (self.lib.ds.swiglu_clamp)(
                    self.yg.f(),
                    self.yu.f(),
                    self.hh.f(),
                    (k * ff) as c_int,
                    l.clamp,
                    s,
                ),
                "talus_ds_swiglu_clamp",
            )?;
        }
        self.q8(self.hh.f(), self.hq.p, ff, k)?;
        // SAFETY: as above, x per id.
        unsafe {
            ck(
                (self.lib.ds.mmvq_ids)(
                    l.ty_d,
                    wd,
                    l.eb_d,
                    ids,
                    k as c_int,
                    self.hq.p,
                    true,
                    self.yd.f(),
                    ff as c_int,
                    n as c_int,
                    s,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    vd,
                ),
                "talus_ds_mmvq_ids down",
            )?;
        }
        if !ovl {
            self.shared_expert(il)?;
        }
        // SAFETY: y [k][n], w [k], sh [n] -> moe / out [n].
        ck(
            unsafe {
                (self.lib.ds.moe_combine)(
                    self.yd.f(),
                    self.wt.f(),
                    self.sho.f(),
                    self.mo.f(),
                    self.fo.f(),
                    1,
                    n as c_int,
                    k as c_int,
                    s,
                )
            },
            "talus_ds_moe_combine",
        )
    }

    /// The shared expert on the q8_1 of xn (`xq`) -> `sho`.
    fn shared_expert(&self, il: usize) -> Result<()> {
        let l = &self.layers[il];
        let s = self.s as S;
        self.mv(&l.sh_gate, self.xq.p, self.shg.f())?;
        self.mv(&l.sh_up, self.xq.p, self.shu.f())?;
        let nsh = l.sh_gate.n_out;
        // SAFETY: [nsh] each.
        ck(
            unsafe {
                (self.lib.ds.swiglu_clamp)(
                    self.shg.f(),
                    self.shu.f(),
                    self.shh.f(),
                    nsh as c_int,
                    l.clamp_sh,
                    s,
                )
            },
            "talus_ds_swiglu_clamp",
        )?;
        self.q8(self.shh.f(), self.shq.p, nsh, 1)?;
        self.mv(&l.sh_down, self.shq.p, self.sho.f())
    }

    fn engram(&mut self, il: usize, tok: u32, t: usize) -> Result<()> {
        let nprev = self
            .hp
            .engram
            .ngram_size
            .saturating_sub(1)
            .min(self.hist.len());
        let prev = self.hist[self.hist.len() - nprev..].to_vec();
        let a = self.a.f();
        if self.layers[il].engram.is_some() {
            if let Some((ls, per, pf)) = self.eg_pf.take() {
                let buf = match pf {
                    EgPf::Read(b) => b,
                    EgPf::Reading(h) => h
                        .join()
                        .unwrap_or_else(|_| {
                            Err(std::io::Error::other("engram prefetch thread panicked"))
                        })
                        .map_err(|e| CoreError::IoError {
                            message: format!("engram rows: {e}"),
                        })?,
                };
                let rb = self.engram_reader.as_ref().unwrap().map.row_bytes as usize;
                let Some(j) = ls.iter().position(|&x| x == il) else {
                    return Err(bad(format!("engram prefetch has no layer {il}")));
                };
                let r = self.engram_rows_apply(il, &buf[j * per * rb..(j + 1) * per * rb], per, a);
                // the rest stays for the later Engram layers of this token
                self.eg_pf = Some((ls, per, EgPf::Read(buf)));
                return r;
            }
        }
        self.engram_at(il, tok, &prev, t, a)
    }

    /// Start the TALUS_DS_EG_PF read of token `tok`'s rows at position t for every Engram layer.
    fn engram_prefetch(&mut self, tok: u32, t: usize) {
        self.eg_pf = None;
        let Some(rd) = self.engram_reader.as_ref() else {
            return;
        };
        let eg = &self.hp.engram;
        let nprev = eg.ngram_size.saturating_sub(1).min(self.hist.len());
        let prev = &self.hist[self.hist.len() - nprev..];
        let (mut ls, mut flat, mut per) = (Vec::new(), Vec::new(), 0);
        for (il, l) in self.layers.iter() {
            if let Some(ew) = &l.engram {
                let rows = engram::hash(eg, ew.e, &[tok], prev, t, &[]);
                per = rows[0].len();
                ls.push(il);
                flat.extend_from_slice(&rows[0]);
            }
        }
        if ls.is_empty() {
            return;
        }
        let pr = rd.par_decode();
        let rb = pr.map.row_bytes as usize;
        self.eg_pf = Some((
            ls,
            per,
            EgPf::Reading(std::thread::spawn(move || {
                let mut b = vec![0u8; flat.len() * rb];
                pr.read_rows(&flat, &mut b, 16).map(|_| b)
            })),
        ));
    }

    /// Engram of token `tok` at position t (`prev` = the tokens before it, last ngram-1 used) into x [hc][n] at `a`.
    fn engram_at(
        &mut self,
        il: usize,
        tok: u32,
        prev: &[u32],
        t: usize,
        a: *mut f32,
    ) -> Result<()> {
        let hp = &self.hp;
        let Some(ew) = &self.layers[il].engram else {
            return Ok(());
        };
        let Some(rd) = self.engram_reader.as_mut() else {
            return Ok(());
        };
        let eg = &hp.engram;
        let nprev = eg.ngram_size.saturating_sub(1).min(prev.len());
        let prev = &prev[prev.len() - nprev..];
        let rows = engram::hash(eg, ew.e, &[tok], prev, t, &[]);
        let rb = rd.map.row_bytes as usize;
        let mut buf = vec![0u8; rows[0].len() * rb];
        rd.read_rows(&rows[0], &mut buf)
            .map_err(|e| CoreError::IoError {
                message: format!("engram rows: {e}"),
            })?;
        self.engram_rows_apply(il, &buf, rows[0].len(), a)
    }

    /// VENG: the Engram row ids of token `tok` at layer il (as `engram_at` computes them), plus a parallel reader on the
    /// same file; None when the layer has no Engram.
    pub(crate) fn engram_plan(
        &self,
        il: usize,
        tok: u32,
        prev: &[u32],
        t: usize,
    ) -> Option<(Vec<u32>, engram::ParReader)> {
        let hp = &self.hp;
        let ew = self.layers[il].engram.as_ref()?;
        let rd = self.engram_reader.as_ref()?;
        let eg = &hp.engram;
        let nprev = eg.ngram_size.saturating_sub(1).min(prev.len());
        let prev = &prev[prev.len() - nprev..];
        let rows = engram::hash(eg, ew.e, &[tok], prev, t, &[]);
        Some((rows[0].clone(), rd.par_decode()))
    }

    /// VENG: `engram_rows_apply` from pinned rows `h` through the row's own device staging `d` (async upload, no sync):
    /// the same bytes reach the same kernels in the same order.
    fn engram_rows_apply_async(
        &self,
        il: usize,
        h: &Pinned,
        d: &Dev,
        nr: usize,
        a: *mut f32,
    ) -> Result<()> {
        if self.layers[il].engram.is_none() || self.engram_reader.is_none() || nr == 0 {
            return Ok(());
        }
        let rb = self.engram_reader.as_ref().unwrap().map.row_bytes as usize;
        h2d_async(d.p, h.p, nr * rb, self.s)?;
        self.engram_rows_from(il, d, nr, a)
    }

    /// Engram of layer il from its `nr` rows already read into `buf` ([nr][row_bytes]) into x [hc][n] at `a`.
    fn engram_rows_apply(&mut self, il: usize, buf: &[u8], nr: usize, a: *mut f32) -> Result<()> {
        let hp = &self.hp;
        let Some(ew) = &self.layers[il].engram else {
            return Ok(());
        };
        let eg = &hp.engram;
        let _ = (ew, eg);
        sync(self.s)?;
        h2d(self.erow.p, buf.as_ptr().cast(), buf.len())?;
        self.engram_rows_from(il, &self.erow, nr, a)
    }

    /// The Engram kernels of layer il on `nr` staged rows in `st` (device) into x [hc][n] at `a`.
    fn engram_rows_from(&self, il: usize, st: &Dev, nr: usize, a: *mut f32) -> Result<()> {
        let hp = &self.hp;
        let Some(ew) = &self.layers[il].engram else {
            return Ok(());
        };
        let eg = &hp.engram;
        let (hc, n) = (hp.hc_mult, hp.n_embd);
        // SAFETY: table = the nr staged rows (ids 0..nr), out [nr][head_dim].
        ck(
            unsafe {
                (self.lib.ds.engram_rows)(
                    st.p,
                    self.iota.i(),
                    nr as c_int,
                    eg.head_dim as c_int,
                    self.erows.f(),
                    self.s as _,
                )
            },
            "talus_ds_engram_rows",
        )?;
        self.gemv(&ew.kv, self.erows.f(), self.ekv.f())?;
        // SAFETY: x [hc][n] in place, kv [(hc+1) n], gate [n][hc].
        ck(
            unsafe {
                (self.lib.ds.engram_gate)(
                    a,
                    self.ekv.f(),
                    ((hc + 1) * n) as c_int,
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
        )
    }

    fn dump(
        &self,
        d: &Dump,
        name: &str,
        il: Option<usize>,
        t: usize,
        p: *const f32,
        n: usize,
    ) -> Result<()> {
        if let Some(layer) = d.only_ffn_layer {
            if name != "ffn_norm" || il != Some(layer) {
                return Ok(());
            }
        }
        sync(self.s)?;
        let mut v = vec![0f32; n];
        d2h(v.as_mut_ptr().cast(), p.cast(), n * 4)?;
        let nm = match il {
            Some(il) => format!("{name}-{il}@{t}.f32"),
            None => format!("{name}@{t}.f32"),
        };
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(d.dir.join(nm), bytes).map_err(|e| CoreError::IoError {
            message: format!("dump: {e}"),
        })
    }

    fn dump_mixes(&self, d: &Dump, tag: &str, il: usize, t: usize, m: &[Dev; 4]) -> Result<()> {
        let hc = self.hp.hc_mult;
        for (k, (nm, n)) in [
            ("hc_mixes", (2 + hc) * hc),
            ("hc_pre", hc),
            ("hc_post", hc),
            ("hc_comb", hc * hc),
        ]
        .into_iter()
        .enumerate()
        {
            self.dump(d, &format!("{nm}{tag}"), Some(il), t, m[k].f(), n)?;
        }
        Ok(())
    }

    /// Decode token `tok` at the next position. With `want`, returns its logits.
    fn mark(&mut self, k: usize) -> Result<()> {
        let s = self.s;
        if let Some(p) = &mut self.prof {
            sync(s)?;
            p.1[k] += p.0.elapsed().as_secs_f64();
            p.0 = Instant::now();
        }
        Ok(())
    }

    /// Decode profile since the last call: (ms per token per section, tokens); resets it. None unless TALUS_DS_PROF=1.
    /// Cluster head: the worker's µs per decode round trip so far (None when not a head).
    pub fn cluster_step_us(&self) -> Option<&[u64]> {
        self.head.as_ref().map(|h| h.step_us.as_slice())
    }

    pub fn prof_take(&mut self) -> Option<(Vec<f64>, usize)> {
        let p = self.prof.as_mut()?;
        let n = p.2.max(1) as f64;
        let r = (p.1.iter().map(|v| v * 1e3 / n).collect(), p.2);
        *p = (Instant::now(), [0.0; PROF_N], 0);
        Some(r)
    }

    pub fn decode(
        &mut self,
        tok: u32,
        want: bool,
        dump: Option<&Dump>,
    ) -> Result<Option<Vec<f32>>> {
        let t = self.pos;
        if t >= self.opts.max_ctx {
            return Err(bad(format!("context full ({})", self.opts.max_ctx)));
        }
        if self.layers.lo > 0 {
            return Err(bad("decode: a worker stage is driven by its head".into()));
        }
        let tg0 = Instant::now();
        if let (Some(g), Some(r)) = (self.tokgap.as_mut(), self.tokgap_ret.take()) {
            g[0] += r.elapsed().as_secs_f64();
            g[5] += 1.0;
        }
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        // embedding row (Q8_0 et al.: host dequant, exact) repeated hc times
        let te = self.tok_embd.clone();
        let rb = te.row_bytes() as usize;
        let mut row = vec![0u8; rb];
        read_loc(
            &self.files,
            &self.cat,
            &te,
            tok as u64 * rb as u64,
            &mut row,
        )?;
        let e = deq::dequant(te.ty, &row, n);
        let x: Vec<f32> = (0..hc).flat_map(|_| e.iter().copied()).collect();
        let tg1 = Instant::now();
        self.set_step(t)?;
        h2d(self.a.p, x.as_ptr().cast(), x.len() * 4)?;
        if let Some(g) = self.tokgap.as_mut() {
            g[1] += (tg1 - tg0).as_secs_f64();
            g[2] += tg1.elapsed().as_secs_f64();
        }
        let dd = dump.filter(|d| t % d.every.max(1) == 0);
        self.decode_layers(tok, t, dd)?;
        if self.head.is_some() {
            self.remote_decode(tok, t)?;
        }
        if let Some(g) = &self.dsp {
            self.dsp_push_dec(g, t)?;
        }
        self.hist.push(tok);
        self.pos += 1;
        let tail_dump = dump.filter(|d| d.only_ffn_layer.is_none());
        let tail_dd = dd.filter(|d| d.only_ffn_layer.is_none());
        let want_dump = tail_dump.is_some_and(|d| t % d.logits_every.max(1) == 0);
        if !want && tail_dd.is_none() && !want_dump {
            return Ok(None);
        }
        self.decode_tail(t, tail_dd, tail_dump.filter(|_| want_dump))
            .map(Some)
    }

    /// One token through the owned layers: residual stream [hc][n] in `a` (and, past layer 0, the previous layer's
    /// FFN pre-mix in fmix[1]); the step's masks are set (`set_step`).
    fn decode_layers(&mut self, tok: u32, t: usize, dd: Option<&Dump>) -> Result<()> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        if let Some(p) = self.prof.as_mut() {
            p.2 += 1;
        }
        if self.eg_pf_on {
            self.engram_prefetch(tok, t);
        }
        self.mark(0)?;
        if let Some((_, _, pos)) = &mut self.mtp_trace {
            pos.push((t, tok));
        }
        for il in self.layers.range() {
            self.engram(il, tok, t)?;
            if self.mtp_trace.is_some() && self.hp.dspark.target_layers.contains(&il) {
                let mut h = vec![0f32; hc * n];
                sync(self.s)?;
                d2h(h.as_mut_ptr().cast(), self.a.p, hc * n * 4)?;
                if let Some((_, v, _)) = self.mtp_trace.as_mut() {
                    v.extend(
                        (0..n).map(|i| (0..hc).map(|c| h[c * n + i]).sum::<f32>() / hc as f32),
                    );
                }
            }
            // DSpark P1b: the hc-mean of this target layer's input residual (reads `a` only)
            if let Some(g) = self.dsp_cap() {
                if let Some(j) = g.tl.iter().position(|&x| x == il) {
                    self.dspark_capture(g, self.a.f(), Self::dsp_cap_dec(g, j))?;
                }
            }
            self.mark(1)?;
            let l = &self.layers[il];
            self.hc_mixes(self.a.f(), &l.hc_attn, &self.amix)?;
            if let Some(d) = dd {
                self.dump_mixes(d, "", il, t, &self.amix)?;
            }
            let cur = if il == 0 {
                self.a.f()
            } else {
                self.hc_pre(self.a.f(), self.fmix[1].f(), self.hpre.f())?;
                self.hpre.f()
            };
            if let Some(d) = dd {
                self.dump(d, "hc_attn_pre", Some(il), t, cur, n)?;
            }
            let l = &self.layers[il];
            self.rms(cur, &l.attn_norm, self.xn.f(), n)?;
            self.attention(il, t, dd)?;
            self.hc_post(self.attn_out.f(), self.a.f(), &self.amix, self.b.f())?;
            self.mark(2)?;
            let l = &self.layers[il];
            self.hc_mixes(self.b.f(), &l.hc_ffn, &self.fmix)?;
            if let Some(d) = dd {
                self.dump_mixes(d, "f", il, t, &self.fmix)?;
            }
            self.hc_pre(self.b.f(), self.amix[1].f(), self.hpre.f())?;
            self.rms(self.hpre.f(), &l.ffn_norm, self.xn.f(), n)?;
            if let Some(d) = dd {
                self.dump(d, "attn_out", Some(il), t, self.attn_out.f(), n)?;
                self.dump(d, "hc_attn_post", Some(il), t, self.b.f(), hc * n)?;
                self.dump(d, "hc_ffn_pre", Some(il), t, self.hpre.f(), n)?;
                self.dump(d, "ffn_norm", Some(il), t, self.xn.f(), n)?;
            }
            self.mark(3)?;
            self.ffn(il)?;
            self.hc_post(self.fo.f(), self.b.f(), &self.fmix, self.a.f())?;
            let k = match (
                &self.layers[il].exp,
                self.store.as_ref().and_then(|st| st.layer(il)),
            ) {
                (_, Some(_)) => 6,
                (Experts::Staged { .. } | Experts::Hybrid { .. }, _) => 5,
                _ => 4,
            };
            self.mark(k)?;
            if let Some(d) = dd {
                self.dump(d, "ffn_moe_out", Some(il), t, self.mo.f(), n)?;
                self.dump(d, "ffn_shexp", Some(il), t, self.sho.f(), n)?;
                self.dump(d, "ffn_out", Some(il), t, self.fo.f(), n)?;
                self.dump(d, "l_out", Some(il), t, self.a.f(), hc * n)?;
            }
        }
        if let Some(st) = &self.store {
            // fail closed: a step the host service failed in read clamped slots
            sync(self.s)?;
            if st.failed() {
                return Err(bad(format!("expert store failed at position {t}")));
            }
        }
        self.eg_pf = None;
        Ok(())
    }

    /// The output head over the last layer's stream in `a` / fmix[1]: logits of position t.
    fn decode_tail(
        &mut self,
        t: usize,
        dd: Option<&Dump>,
        ldump: Option<&Dump>,
    ) -> Result<Vec<f32>> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        // SAFETY: [hc][n] -> [n] with the last FFN pre-mix (unfused, il < 0).
        ck(
            unsafe {
                (self.lib.ds.hc_final)(
                    self.a.f(),
                    self.fmix[1].f(),
                    self.hc_out.f(),
                    hc as c_int,
                    n as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_final",
        )?;
        self.rms(self.hc_out.f(), &self.output_norm, self.rn.f(), n)?;
        self.gemv(&self.output, self.rn.f(), self.logits.f())?;
        let nv = self.output.n_out;
        if let Some(d) = dd {
            self.dump(d, "hc_out", None, t, self.hc_out.f(), n)?;
            self.dump(d, "result_norm", None, t, self.rn.f(), n)?;
        }
        if let Some(d) = ldump {
            self.dump(d, "result_output", None, t, self.logits.f(), nv)?;
        }
        let mut v = vec![0f32; nv];
        let tw = Instant::now();
        sync(self.s)?;
        let td = Instant::now();
        d2h(v.as_mut_ptr().cast(), self.logits.p, nv * 4)?;
        if let Some(g) = self.tokgap.as_mut() {
            g[3] += (td - tw).as_secs_f64();
            g[4] += td.elapsed().as_secs_f64();
        }
        self.mark(7)?;
        if self.tokgap.is_some() {
            self.tokgap_ret = Some(Instant::now());
        }
        Ok(v)
    }
}

impl Ds41Engine {
    /// `TALUS_DS_PICKS`: add (expert, count) pairs of one layer's routing to the phase's table
    pub(super) fn count_picks(
        &mut self,
        phase: usize,
        il: usize,
        it: impl Iterator<Item = (i32, u64)>,
    ) -> Result<()> {
        let (nl, ne) = (self.hp.n_layer, self.hp.n_expert);
        if let Some((_, v)) = self.picks.as_mut() {
            for (e, c) in it {
                if e < 0 || e as usize >= ne {
                    return Err(bad(format!("picks: router id {e} at layer {il}")));
                }
                v[(phase * nl + il) * ne + e as usize] += c;
            }
        }
        Ok(())
    }

    fn ids_trace_write(&self) -> std::io::Result<()> {
        let Some((path, v)) = &self.ids_trace else {
            return Ok(());
        };
        let ne = self.hp.n_expert;
        let join = |it: &mut dyn Iterator<Item = String>| it.collect::<Vec<_>>().join(",");
        // per layer: resident expert ids (all for Resident, none for Staged / xstore)
        let res = join(&mut self.layers.iter().map(|(_, l)| {
            let r: Vec<String> = match &l.exp {
                Experts::Resident { .. } => (0..ne).map(|e| e.to_string()).collect(),
                Experts::Hybrid { slot, .. } => slot
                    .iter()
                    .enumerate()
                    .filter(|(_, &s)| s >= 0)
                    .map(|(e, _)| e.to_string())
                    .collect(),
                Experts::Staged { .. } => Vec::new(),
            };
            format!("[{}]", r.join(","))
        }));
        let js = format!(
            "{{\"n_layer\": {}, \"n_expert\": {ne}, \"k\": {}, \"res_pf\": {}, \"resident\": [{res}],\n \"calls\": [{}]}}\n",
            self.hp.n_layer,
            self.hp.n_expert_used,
            self.res_pf,
            join(&mut v.iter().map(|x| x.to_string()))
        );
        std::fs::write(path, js)?;
        eprintln!(
            "ds41: wrote decode ids trace {} ({} calls)",
            path.display(),
            v.len() / (self.hp.n_expert_used + 1)
        );
        Ok(())
    }

    fn picks_write(&self) -> std::io::Result<()> {
        let Some((path, v)) = &self.picks else {
            return Ok(());
        };
        let (nl, ne) = (self.hp.n_layer, self.hp.n_expert);
        let tab = |ph: usize| {
            (0..nl)
                .map(|il| {
                    let r = &v[(ph * nl + il) * ne..(ph * nl + il + 1) * ne];
                    format!(
                        "[{}]",
                        r.iter()
                            .map(|c| c.to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                })
                .collect::<Vec<_>>()
                .join(",\n  ")
        };
        let js = format!(
            "{{\"n_layer\": {nl}, \"n_expert\": {ne}, \"k\": {}, \"router_fnv\": \"{:016x}\", \"prefill\": [\n  {}], \"decode\": [\n  {}]}}\n",
            self.hp.n_expert_used,
            self.rfnv,
            tab(0),
            tab(1)
        );
        std::fs::write(path, js)?;
        eprintln!("ds41: wrote router picks {}", path.display());
        Ok(())
    }
}

impl Drop for Ds41Engine {
    fn drop(&mut self) {
        let _ = sync(self.s);
        if let Some((_, _, b)) = self.res_batch.take() {
            let _ = b.wait();
        }
        if let Err(e) = self.picks_write() {
            eprintln!("ds41: TALUS_DS_PICKS write failed: {e}");
        }
        if let Some((p, v, pos)) = &self.mtp_trace {
            let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            let js = format!(
                "{{\"n_embd\": {}, \"target_layers\": {:?}, \"pos\": {:?}, \"tok\": {:?}}}\n",
                self.hp.n_embd,
                self.hp.dspark.target_layers,
                pos.iter().map(|x| x.0).collect::<Vec<_>>(),
                pos.iter().map(|x| x.1).collect::<Vec<_>>()
            );
            // append (not replace) the suffix: `<out>.f32` / `<out>.json` must not clobber a sibling `<x>.json`
            let sfx = |e: &str| {
                let mut o = p.clone().into_os_string();
                o.push(e);
                std::path::PathBuf::from(o)
            };
            let (pf, pj) = (sfx(".f32"), sfx(".json"));
            match std::fs::write(&pf, b).and_then(|_| std::fs::write(&pj, js)) {
                Ok(()) => eprintln!(
                    "ds41: wrote DSpark target trace {} ({} tokens)",
                    pf.display(),
                    pos.len()
                ),
                Err(e) => eprintln!("ds41: TALUS_DS_MTP_TRACE write failed: {e}"),
            }
        }
        if let Err(e) = self.ids_trace_write() {
            eprintln!("ds41: TALUS_DS_IDS_TRACE write failed: {e}");
        }
    }
}

#[cfg(test)]
mod stage_tests {
    use super::{
        cut_at, cut_rule, cut_sticky, parse_cut_state, pf_auto_for, read_cut_state, res_counts,
        res_mode, res_rank, res_slots, stage_set, staging_layers, write_cut_state, CutRule, ResSrc,
        RES_PICKS_DEFAULT,
    };

    #[test]
    fn cut_rule_host_cases() {
        // 40 layers of 3.08 GiB-ish experts: the laptop and the desktop numbers (backbone 7.07 GiB)
        let g = |x: f64| (x * (1u64 << 30) as f64) as u64;
        let sizes = vec![g(123.13 / 40.0); 40];
        let cfg = CutRule::default();
        // headroom threshold = 7.0 + 9.5 + 0.25 = 16.75 GiB
        let r = cut_rule(g(122.7), g(7.07), &sizes, 0, &cfg);
        assert!(
            r.low >= 9.75 && r.next_low < 9.75,
            "{} {}",
            r.low,
            r.next_low
        );
        let c = r.cut;
        // monotone: less memory never gives a larger cut, more never a smaller one
        assert!(cut_rule(g(121.0), g(7.07), &sizes, 0, &cfg).cut <= c);
        assert!(cut_rule(g(125.0), g(7.07), &sizes, 0, &cfg).cut >= c);
        // too little memory: cut 0; everything fits: cut n
        assert_eq!(cut_rule(g(10.0), g(7.07), &sizes, 0, &cfg).cut, 0);
        assert_eq!(cut_rule(g(400.0), g(7.07), &sizes, 0, &cfg).cut, 40);
        // the pick keeps the low at or above floor + margin
        for av in [118.0, 120.5, 121.4, 122.4, 122.9, 124.0] {
            let p = cut_rule(g(av), g(7.07), &sizes, 5, &cfg);
            assert!(p.cut == 0 || p.low >= cfg.floor + cfg.margin);
        }
    }

    #[test]
    fn cut_sticky_transitions() {
        let g = |x: f64| (x * (1u64 << 30) as f64) as u64;
        let sizes = vec![g(123.13 / 40.0); 40];
        let cfg = CutRule::default();
        let bb = g(7.07);
        // find avail values: a = cut c enterable (low(c) >= 9.75), s = only stay-able (9.5 <= low(c) < 9.75), d = below 9.5
        let hi = cut_rule(g(122.9), bb, &sizes, 0, &cfg);
        let c = hi.cut;
        let low_c = |av: f64| cut_at(g(av), bb, &sizes, 0, &cfg, c).low;
        let enter_av = 122.9;
        let mut stay_av = enter_av;
        while low_c(stay_av) >= 9.75 {
            stay_av -= 0.01;
        }
        let mut drop_av = stay_av;
        while low_c(drop_av) >= 9.5 {
            drop_av -= 0.01;
        }
        assert!(low_c(stay_av) >= 9.5 && low_c(stay_av) < 9.75);
        // fresh (no state): stateless rule
        let r = cut_sticky(g(stay_av), bb, &sizes, 0, &cfg, None);
        assert_eq!((r.reason, r.pick.cut), ("fresh", c - 1));
        // enter from below
        let r = cut_sticky(g(enter_av), bb, &sizes, 0, &cfg, Some(c - 1));
        assert_eq!((r.reason, r.pick.cut), ("enter", c));
        // in the band: stay at c (the stateless rule would give c - 1), and stay at c - 1 (no enter)
        let r = cut_sticky(g(stay_av), bb, &sizes, 0, &cfg, Some(c));
        assert_eq!((r.reason, r.pick.cut), ("stay", c));
        assert!(r.pick.low >= 9.5 && r.pick.low < 9.75);
        let r = cut_sticky(g(stay_av), bb, &sizes, 0, &cfg, Some(c - 1));
        assert_eq!((r.reason, r.pick.cut), ("stay", c - 1));
        // below the floor: drop to the stateless pick
        let r = cut_sticky(g(drop_av), bb, &sizes, 0, &cfg, Some(c));
        assert_eq!(r.reason, "drop");
        assert!(r.pick.cut < c && r.pick.low >= 9.75);
        // a state from another model size (out of range) is ignored
        let r = cut_sticky(g(stay_av), bb, &sizes, 0, &cfg, Some(99));
        assert_eq!(r.reason, "fresh");
    }

    #[test]
    fn cut_state_parse_and_fallback() {
        assert_eq!(parse_cut_state("cut=33\n"), Some(33));
        assert_eq!(parse_cut_state("  cut=7 "), Some(7));
        for bad in ["", "cut=", "cut=x", "33", "cut=-1", "\u{0}\u{1}garbage"] {
            assert_eq!(parse_cut_state(bad), None, "{bad:?}");
        }
        let d = std::env::temp_dir().join(format!("ds41-cut-test-{}", std::process::id()));
        let p = d.join("state");
        assert_eq!(read_cut_state(&p), None); // missing
        write_cut_state(&p, 33);
        assert_eq!(read_cut_state(&p), Some(33));
        std::fs::write(&p, b"\xff\xfe not a state").unwrap();
        assert_eq!(read_cut_state(&p), None); // corrupt -> stateless
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn pf_auto_host_class() {
        // the desktop with the 2 GiB carve-out: MemTotal 129457748 kB (OVL 4 + stride 5); the laptop 131142856 kB;
        // the desktop at UMA 512 MiB (2026-11-18): 131006028 kB, which takes the the laptop profile (OVL 8, stride 0)
        assert_eq!(pf_auto_for(129_457_748 * 1024), (4, 5));
        assert_eq!(pf_auto_for(131_142_856 * 1024), (8, 0));
        assert_eq!(pf_auto_for(131_006_028 * 1024), (8, 0));
    }

    fn on(v: &[bool]) -> Vec<usize> {
        (0..v.len()).filter(|&i| v[i]).collect()
    }

    #[test]
    fn res_rank_budget_and_staging_slots() {
        // 2 layers x 4 experts, k = 1, 10 bytes an expert; layer 1 not owned (0 bytes)
        let c = vec![vec![5, 1, 9, 3], vec![100, 100, 100, 100]];
        let pe = [10, 0];
        // rank 2, 0, 3, 1; the first costs its staging slot too, the last completes the layer (slot refunded)
        assert_eq!(res_rank(&c, &pe, 40, 1), vec![vec![0, 1, 2, 3], vec![]]);
        assert_eq!(res_rank(&c, &pe, 39, 1), vec![vec![0, 2], vec![]]);
        assert_eq!(res_rank(&c, &pe, 20, 1), vec![vec![2], vec![]]);
        assert_eq!(res_rank(&c, &pe, 19, 1), vec![Vec::<u16>::new(); 2]);
    }

    #[test]
    fn res_mode_parse() {
        assert_eq!(res_mode(Some("layer")), None);
        assert_eq!(res_mode(Some("expert")), Some(ResSrc::Shipped));
        assert_eq!(
            res_mode(Some(" expert:/x.json ")),
            Some(ResSrc::File("/x.json".into()))
        );
        assert_eq!(
            res_mode(Some("expert:builtin-edit")),
            Some(ResSrc::Builtin("builtin-edit", super::RES_PICKS_EDIT))
        );
        assert_eq!(
            res_mode(Some("expert:builtin-chat")),
            Some(ResSrc::Builtin("builtin-chat", super::RES_PICKS_CHAT))
        );
        assert_eq!(res_mode(Some("bogus")), None);
        assert_eq!(res_mode(Some("expert:")), None);
        assert_eq!(
            res_mode(None),
            super::RES_DEFAULT_ON.then_some(ResSrc::Shipped)
        );
    }

    #[test]
    fn shipped_picks_validate() {
        let f = 0x8b6b_596c_93d1_2886;
        let c = res_counts(RES_PICKS_DEFAULT, 40, 384, 6, f, true).unwrap();
        assert_eq!(c.len(), 40);
        assert!(c.iter().all(|r| r.len() == 384));
        // prefill 2,044,560 (layers 20-39 see the TRIM-kept rows only) + decode 1,023 tokens x 6 x 40
        assert_eq!(c.iter().flatten().sum::<u64>(), 2_044_560 + 245_520);
        // another model: hash, shape, k
        assert!(res_counts(RES_PICKS_DEFAULT, 40, 384, 6, f ^ 1, true)
            .unwrap_err()
            .contains("router_fnv"));
        assert!(res_counts(RES_PICKS_DEFAULT, 43, 384, 6, f, true)
            .unwrap_err()
            .contains("n_layer"));
        assert!(res_counts(RES_PICKS_DEFAULT, 40, 256, 6, f, true)
            .unwrap_err()
            .contains("n_expert"));
        assert!(res_counts(RES_PICKS_DEFAULT, 40, 384, 8, f, true)
            .unwrap_err()
            .contains("k "));
        // TALUS_DS_PICKS output without a hash: accepted from a file, not as the shipped default; garbage rejected
        let old = r#"{"n_layer": 1, "n_expert": 2, "k": 1, "prefill": [[3,0]], "decode": [[1,1]]}"#;
        assert_eq!(
            res_counts(old, 1, 2, 1, f, false).unwrap(),
            vec![vec![4, 1]]
        );
        assert!(res_counts(old, 1, 2, 1, f, true).is_err());
        assert!(res_counts("not json", 1, 2, 1, f, false).is_err());
    }

    #[test]
    fn res_slots_keep_held_experts() {
        // slots hold 7, 9, -1; misses 9, 4, 7
        let held = [7, 9, -1];
        assert_eq!(
            res_slots(&[9, 4, 7], &held, true),
            vec![(1, false), (2, true), (0, false)]
        );
        assert_eq!(
            res_slots(&[9, 4, 7], &held, false),
            vec![(0, true), (1, true), (2, true)]
        );
        // a held expert not missed again frees its slot for a new one
        assert_eq!(res_slots(&[5, 9], &held, true), vec![(0, true), (1, false)]);
    }

    #[test]
    fn staging_layers_cover_partial_res_layers() {
        // with RES=expert every layer resident or partial -> no streamed layer; the partial ones still stage
        let staged = [false, false, false, true];
        let res = vec![vec![0u16, 1, 2, 3], vec![1], Vec::new(), Vec::new()];
        assert_eq!(
            staging_layers(&staged, Some(&res), 4),
            vec![false, true, false, true]
        );
        assert_eq!(
            staging_layers(&staged, None, 4),
            vec![false, false, false, true]
        );
    }

    #[test]
    fn stage_set_suffix_and_stride() {
        let one = [1u64; 10];
        assert_eq!(on(&stage_set(&one, 7, 0)), vec![7, 8, 9]);
        assert_eq!(on(&stage_set(&one, 7, 3)), vec![3, 6, 9]);
        // too few strided layers: topped up with the highest remaining ones
        assert_eq!(on(&stage_set(&one, 4, 4)), vec![1, 5, 6, 7, 8, 9]);
        assert_eq!(on(&stage_set(&one, 10, 3)), Vec::<usize>::new());
        // bigger top layers: one more layer keeps the streamed bytes >= the suffix's
        let sz = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2];
        assert_eq!(on(&stage_set(&sz, 7, 3)), vec![3, 6, 8, 9]);
    }
}

/// Rows of the compressor scratch (cp / cl / cr / ikr / ikn / ikr2): blocks per batched launch (TALUS_DS_PF_COMPB).
pub(super) const COMPB_ROWS: usize = 64;

#[cfg(test)]
mod xc_tests {
    use super::{env_default_on, xc_pick, XcLayer};

    #[test]
    fn xcache_switches_default_on() {
        assert!(env_default_on(None));
        assert!(env_default_on(Some("1")));
        assert!(env_default_on(Some(" 1\n")));
        assert!(!env_default_on(Some("0")));
        assert!(!env_default_on(Some(" 0 ")));
    }

    /// 8 experts, 2 resident (0, 1 in slots 0, 1) + 2 staging slots (empty)
    fn setup() -> (Vec<i32>, XcLayer) {
        let mut slot = vec![-1i32; 8];
        slot[0] = 0;
        slot[1] = 1;
        (
            slot,
            XcLayer {
                owner: vec![0, 1, -1, -1],
                stamp: vec![1, 1, 0, 0],
                seed: vec![true, true, false, false, false, false, false, false],
            },
        )
    }

    #[test]
    fn empty_slots_first_then_lru() {
        let (mut slot, mut xl) = setup();
        let (sid, load) = xc_pick(&mut slot, &mut xl, &[0, 5], 2, &mut Vec::new(), 0).unwrap();
        assert_eq!(sid, vec![0, 2]);
        assert_eq!(load, vec![(5, 2)]);
        let (sid, load) = xc_pick(&mut slot, &mut xl, &[6], 3, &mut Vec::new(), 0).unwrap();
        assert_eq!((sid, load), (vec![3], vec![(6, 3)]));
        // LRU now: slot 1 (expert 1, stamp 1); expert 0 was refreshed at 2
        let mut ev = Vec::new();
        let (sid, load) = xc_pick(&mut slot, &mut xl, &[7], 4, &mut ev, 0).unwrap();
        assert_eq!(
            ev,
            vec![1],
            "evicted startup pick reported (TALUS_DS_XCACHE_WARM)"
        );
        assert_eq!((sid, load), (vec![1], vec![(7, 1)]));
        assert_eq!(slot[1], -1, "old owner unmapped");
        assert_eq!(xl.owner, vec![0, 7, 5, 6]);
    }

    #[test]
    fn victims_exclude_this_calls_experts_and_repeats_load_once() {
        let (mut slot, mut xl) = setup();
        // hits 0 and 1 are protected; misses 4, 4, 5 fill the two empty slots once each
        let (sid, load) =
            xc_pick(&mut slot, &mut xl, &[1, 4, 0, 4, 5], 2, &mut Vec::new(), 0).unwrap();
        assert_eq!(sid, vec![1, 2, 0, 2, 3]);
        assert_eq!(load, vec![(4, 2), (5, 3)]);
        // a call that needs more slots than are free errors instead of evicting its own experts
        assert!(xc_pick(&mut slot, &mut xl, &[0, 1, 4, 5, 6], 3, &mut Vec::new(), 0).is_err());
        assert!(xc_pick(&mut slot, &mut xl, &[9], 4, &mut Vec::new(), 0).is_err());
    }

    #[test]
    fn vprot_replaces_staging_region_first() {
        let (mut slot, mut xl) = setup();
        // fill the staging region (slots 2, 3), then a protected call must not take resident slots 0 / 1 while 2 / 3 are free to evict
        xc_pick(&mut slot, &mut xl, &[5, 6], 2, &mut Vec::new(), 0).unwrap();
        let (sid, _) = xc_pick(&mut slot, &mut xl, &[7], 3, &mut Vec::new(), 2).unwrap();
        assert_eq!(sid, vec![2]);
        assert_eq!((slot[0], slot[1]), (0, 1), "resident picks kept");
        // when the staging region is all used by this call, fall back to the LRU of the whole layer
        let (sid, _) = xc_pick(&mut slot, &mut xl, &[7, 6, 4], 4, &mut Vec::new(), 2).unwrap();
        assert_eq!(sid, vec![2, 3, 0]);
    }

    #[test]
    fn hit_refresh_keeps_hot_expert() {
        let (mut slot, mut xl) = setup();
        for t in 2..20u64 {
            let miss = 2 + (t % 6) as i32;
            xc_pick(&mut slot, &mut xl, &[0, miss], t, &mut Vec::new(), 0).unwrap();
            assert_eq!(slot[0], 0, "hot expert 0 never evicted");
        }
        // every mapped expert is consistent with the owner table
        for (s, &o) in xl.owner.iter().enumerate() {
            if o >= 0 {
                assert_eq!(slot[o as usize], s as i32);
            }
        }
        assert_eq!(slot.iter().filter(|&&s| s >= 0).count(), 4);
    }
}
