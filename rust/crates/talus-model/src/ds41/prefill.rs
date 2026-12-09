//! Batched prompt prefill (M4 item 5): a hybrid of llama.cpp MMQ tiles for every projection
//! (dense, shared and routed experts, over a chunk of B tokens) and the decode kernels, per token and in position
//! order, for everything that carries state or mixes tokens (hc mixes, rope, KV ring / compressor writes, indexer,
//! gather, FA). The per-token part runs the same kernels on the same inputs as `decode`, so the ring, compressed rows
//! and selections a chunk leaves behind are the ones decode would leave; only the projections' rounding differs
//! (MMQ tiles vs the one-token MMVQ), which the prefill gate measures as KLD.
//!
//! Routed experts: one host counting sort of the chunk's (token, slot) pairs by expert, then grouped MMQ products.
//! Plain resident tensors run in one product; R4 resident down tensors are unpacked into a staging buffer, and the
//! store / staged layers stream their tensors from the GGUF, a group of experts at a time (the store pool is not used,
//! the weights are the same bytes).

use std::ffi::c_void;
use std::time::Instant;

use talus_core_api::Result;

use std::os::raw::c_int;

use super::super::ffi::{ck, d2d_async, d2h, h2d, h2d_async, sync, DsLib, MoeProduct};
use super::super::hparams::Ds41Hparams;
use super::super::upload::{DevExperts, ExpLayout};
use super::{
    bad, engram, read_loc, CoreP, CorePhase, Dense, Dev, Ds41Engine, Experts, Pinned, PreRows,
    COMPB_ROWS, NRAW,
};

/// Staging for streamed / unpacked expert groups (device; two pinned host buffers of the same size).
const STAGE: usize = 256 << 20;

/// How `pf_moe` runs a hybrid layer's experts [e0, e1): resident in place (`Dev`), resident R4 unpacked into the
/// staging buffer (`R4`), read from the file into it (`File`), or assembled there expert by expert (`Mixed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HybRun {
    Dev,
    R4,
    File,
    Mixed,
}

/// Runs of a hybrid layer's experts: maximal runs of equal residency (resident ids ascending -> contiguous slots;
/// staged and R4 runs capped at `g` experts), with no run of one expert when there are two or more: a lone expert
/// takes the next run's first expert (or, at the end, the previous run's last one, or the whole previous run of
/// two) into a `Mixed` run, because a one-expert product leaves the grouped kernels for the legacy MMQ launch
/// (`mul_mat_q`, which faults on these offsets). Every expert is in exactly one run, in order.
fn hyb_runs(slot: &[i32], r4: bool, g: usize) -> Vec<(usize, usize, HybRun)> {
    let ne = slot.len();
    let mut v: Vec<(usize, usize, HybRun)> = Vec::new();
    let mut e0 = 0;
    while e0 < ne {
        let res = slot[e0] >= 0;
        let cap = if res && !r4 { ne } else { g.max(1) };
        let mut e1 = e0 + 1;
        // a resident run is one block of device memory: it also ends where the slots stop being consecutive (with
        // TALUS_DS_XCACHE the slot map is no longer ascending; the static map always is, so its runs are unchanged)
        while e1 < ne
            && e1 - e0 < cap
            && (slot[e1] >= 0) == res
            && (!res || slot[e1] == slot[e1 - 1] + 1)
        {
            e1 += 1;
        }
        let kind = match (res, r4) {
            (true, false) => HybRun::Dev,
            (true, true) => HybRun::R4,
            (false, _) => HybRun::File,
        };
        v.push((e0, e1, kind));
        e0 = e1;
    }
    if ne < 2 || g < 3 {
        return v;
    }
    let mut i = 0;
    while i < v.len() {
        if v[i].1 - v[i].0 == 1 {
            if i + 1 < v.len() {
                v[i] = (v[i].0, v[i].0 + 2, HybRun::Mixed);
                v[i + 1].0 += 1;
                if v[i + 1].0 == v[i + 1].1 {
                    v.remove(i + 1);
                }
            } else if v[i - 1].1 - v[i - 1].0 >= 3 {
                v[i - 1].1 -= 1;
                v[i] = (v[i].0 - 1, v[i].1, HybRun::Mixed);
            } else {
                let a = v[i - 1].0;
                v.pop();
                v[i - 1] = (a, ne, HybRun::Mixed);
            }
        }
        i += 1;
    }
    v
}

/// f16 bits -> f32 (finite values; the FA probe's magnitudes).
fn h2f(h: u16) -> f32 {
    let (e, f) = ((h >> 10) & 0x1F, (h & 0x3FF) as f32);
    let v = if e == 0 {
        f * (1.0 / 16_777_216.0)
    } else {
        (1.0 + f / 1024.0) * 2f32.powi(e as i32 - 15)
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

/// Engram tokens per batched gate call (bounds its scratch: 3 hc n floats per token).
const EB: usize = 256;

/// Bisect switches (bits of the decode path inside prefill): TALUS_DS_PF_GEMV=1 runs every dense projection with
/// the decode GEMV, TALUS_DS_PF_FFN=1 runs the decode FFN per token. Both on = decode's arithmetic, in prefill order.
fn env_on(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v == "1")
}

/// Speed switch TALUS_DS_PF_FAB=G (default 64, 0 = off): prefill FA for groups of G tokens per layer in one launch
/// (`talus_ds_fa_batch`), the same per-token arithmetic as the one-token FA (bitwise equal).
/// G <= 64 and G <= NRAW + 1 - swa (a later token of the group overwrites only ring cells outside an earlier token's
/// window, which its mask hides). The default turns itself off where it does not apply (--fa-dense, small windows).
pub(super) fn fab_g() -> usize {
    env_num("TALUS_DS_PF_FAB").unwrap_or(FAB_DEFAULT)
}

const FAB_DEFAULT: usize = 64;

/// TALUS_DS_PF_F16=m (default 2, NOT bitwise; 0 = the int8 MMQ, the kill switch): the quantized dense prompt products
/// (pf_dense and the grouped attention output) with FP16 operands: m = 1 hipBLASLt, m = 2 the strata WMMA GEMM in
/// 256-row slices of a dequantized FP16 weight. Unset under TALUS_DS_PF_TRIM=0 it is 0, so exact mode stays bitwise.
/// Faster prefill at 16K-120K at a small KLD cost (measured against exact mode), serve replies text-equal, greedy
/// splits vs exact only top-2 swaps at exact margin <= 0.542. Idea from gufo feat/ds41; see THIRD_PARTY_NOTICES.
pub(super) fn pf_f16() -> usize {
    env_num("TALUS_DS_PF_F16").unwrap_or(if env_num("TALUS_DS_PF_TRIM") == Some(0) {
        0
    } else {
        2
    })
}

/// TALUS_DS_PF_ROPE_H=1 (opt-in, bitwise): the batched attention output's inverse rope also writes the FP16 copy the
/// grouped output projection (out_a, TALUS_DS_PF_F16=2) reads, so its per-group FP32 -> FP16 conversions are skipped.
fn rope_h() -> bool {
    env_num("TALUS_DS_PF_ROPE_H") == Some(1)
}

/// TALUS_DS_PF_COMPB (default on since 11-16, bitwise; `=0` kill switch): see `comp_group_b`.
fn comp_b() -> bool {
    env_num("TALUS_DS_PF_COMPB") != Some(0)
}

/// TALUS_DS_PF_XH_REUSE=1 (opt-in, bitwise): see `pf_dense_pair`.
fn xh_reuse() -> bool {
    env_num("TALUS_DS_PF_XH_REUSE") == Some(1)
}

/// Memory switch TALUS_DS_PF_ASB=S (default 2048; 0 = off, whole-chunk attention): run each layer's q_b projection, attention core and output
/// projection over the chunk in sub-batches of S rows (rounded up to the FA group), so the q / attention-output rows
/// (`Pf::qb`, `Pf::wo`, ~160 KiB per token) are sized for S instead of the chunk. The same rows reach the same
/// row-independent products in the same order (bitwise the whole-chunk path). The rest of the chunk (FFN, mixes) is
/// unchanged, so an 8192 chunk keeps its expert-read amortisation in less memory.
fn asb_rows(b: usize, g: usize) -> usize {
    asb_fit(env_num("TALUS_DS_PF_ASB").unwrap_or(ASB_DEFAULT), b, g)
}

fn asb_fit(s: usize, b: usize, g: usize) -> usize {
    match s {
        0 => b,
        s => s.div_ceil(g.max(1)).saturating_mul(g.max(1)).min(b),
    }
}

// bitwise 8K-120K, tile and WMMA, serve loads; less memory at chunk 8192
const ASB_DEFAULT: usize = 2048;

fn env_num(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

/// Batched-FA buffers for G tokens: roped q, FA out, gathered rows, FA scratch, and for TALUS_DS_PF_AGB the roped kv
/// rows and the indexer scores.
fn fab_bytes(hp: &Ds41Hparams, g: usize, pbmax: usize, ncmax: usize) -> usize {
    let qn = hp.n_head * hp.head_dim;
    g * (2 * qn * 4
        + hp.idx_topk * hp.head_dim * 2
        + hp.n_head * pbmax * (hp.head_dim + 2) * 4
        + hp.head_dim * 4
        + agb_ncs(hp, ncmax) * 4)
}

/// Speed switch TALUS_DS_PF_AGB (default on, 0 = off): with batched FA, each group's q / kv rope, indexer scores,
/// top-k and row gather run as one launch each for the group (bitwise the per-token launches; the compressor step
/// stays per token and runs first for the whole group, which only fills compressed rows the earlier tokens mask).
/// TALUS_DS_PF_LB (default 1; 0 = kill switch): the layers without their own compressor / indexer (kv / idx sharers,
/// raw layers) take the batched group attention path too (faster at 32K, bitwise). (Bit 2, one
/// router-logits launch per chunk, was neutral and was removed.)
fn pf_lb() -> usize {
    env_num("TALUS_DS_PF_LB").unwrap_or(1)
}

/// TALUS_DS_PF_TRIM=rows (default 140, NOT bitwise; 0 = exact kill switch): the decoder layers (from the last layer with its
/// own compressor, whose compressor still runs over every row) run only the prompt's last `rows` positions, at least
/// the SWA window; their raw windows start there. Every row whose logits the caller wants has >= `rows` of backtrack. Idea from gufo
/// feat/ds41 (DS41_DECODER_REPLAY_ROWS) and DeepSeek DeepInfer; see THIRD_PARTY_NOTICES. KLD close to exact mode
/// exact 0.004254, serve 12/12 equal, greedy splits only at top-2 near-ties (< 0.5 logit).
fn pf_trim(swa: usize) -> usize {
    match env_num("TALUS_DS_PF_TRIM").unwrap_or(140) {
        0 => 0,
        v => v.max(swa),
    }
}

/// TALUS_DS_MOE_F16=1 (opt-in, NOT bitwise; unset / 0 = the MMQ path): routed IQ1_S products (L0-19 gate/up, L0-4
/// down) through the FP16-WMMA kernel (talus_ds_moe_f16: weights decoded to FP16 with the scales folded in, FP16
/// activations, FP32 accumulation over the whole K). Idea from gufo feat/ds41 routed_f16; see THIRD_PARTY_NOTICES.
/// Bit 2 (=3) keeps the first prototype's kernel (variant 0, FP32 rows); otherwise variant 1, the bench-tuned set:
/// gate/up read an FP16 copy of the normed rows (one conversion per layer, in the idle down q8_1 buffer).
/// TALUS_DS_MOE_F16_CHECK=1: also run MMQ on resident products and print the relative RMS difference per product.
/// Returns the kernel variant when the product takes the FP16 path.
fn moe_f16(ty: c_int, rows: usize, cols: usize) -> Option<c_int> {
    let v = env_num("TALUS_DS_MOE_F16").filter(|v| v & 1 != 0)?;
    (ty == 19 && rows % 128 == 0 && cols % 256 == 0).then_some(if v & 2 != 0 { 0 } else { 1 })
}

/// TALUS_DS_PF_GU (opt-in, default 0; bitwise): bit 1 the fused gate/up + SwiGLU launch (FP32 rows), bit 2 its q8_1
/// form straight into the down's activations (gate/up types with one scale per 32 and a D4 down; else bit 1's form).
/// IQ1_S gate/up also needs TP_MOE_IQ1S_GU=1 (the library's switch).
fn pf_gu() -> usize {
    env_num("TALUS_DS_PF_GU").unwrap_or(0)
}

fn pf_gu_check() -> bool {
    env_num("TALUS_DS_PF_GU_CHECK").is_some_and(|v| v != 0)
}

/// The fused gate/up product's types and shape (TALUS_DS_PF_GU).
struct GuK {
    ty_gu: c_int,
    eb_gu: usize,
    ty_d: c_int,
    ff: usize,
    n: usize,
    clamp: f32,
}

fn moe_f16_check() -> bool {
    env_num("TALUS_DS_MOE_F16_CHECK").is_some_and(|v| v != 0)
}

fn agb_on() -> bool {
    env_num("TALUS_DS_PF_AGB").is_none_or(|v| v != 0)
}

/// Indexer-score row length for TALUS_DS_PF_AGB: the largest padded visible count over the indexed layers' ratios.
fn agb_ncs(hp: &Ds41Hparams, ncmax: usize) -> usize {
    match hp.compress_ratios.iter().filter(|&&r| r > 0).min() {
        Some(&r) => ncmax.div_ceil(r as usize).div_ceil(256).max(1) * 256,
        None => 0,
    }
}

// Speed switch TALUS_DS_PF_OVL=N (0 = off; unset = `engine::pf_auto` on the M3 staging path, 0 under --xstore /
// --xstore-auto, where the ring took MemAvailable below the 9.5 GiB floor): stream the staged layers' expert
// groups through a read-ahead ring of N pinned slots (`crate::readahead`, N >= 2) filled by a background reader from
// the start of each chunk, so the GGUF reads overlap the GPU work of earlier layers. Bitwise equal output. Resolved
// once at load into `Ds41Engine::pf_ovl`.

struct Fab {
    g: usize,
    q: Dev,
    fa: Dev,
    ksel: Dev,
    scr: Dev,
    scr_stride: usize,
    /// TALUS_DS_PF_AGB: roped kv rows [G][head_dim] f32, indexer scores [G][ncs]
    kvs: Dev,
    sc: Dev,
    ncs: usize,
}

fn q8b(rows: usize, cols: usize) -> usize {
    // tk_q36_mmq_q8_bytes is ~ rows * cols * 36 / 32 plus tile padding; the planner only needs an upper bound
    (rows + 128) * (cols / 32 * 36 + 256)
}

struct Sizes {
    mx: usize,
    nsh: usize,
    max_in: usize,
}

fn sizes(hp: &Ds41Hparams) -> Sizes {
    let hc = hp.hc_mult;
    Sizes {
        mx: hp.hc_mix() + 2 * hc + hc * hc,
        nsh: hp.n_expert_shared.max(1) * hp.n_ff_exp,
        max_in: hp
            .n_embd
            .max(hp.q_lora)
            .max(hp.o_groups * hp.o_lora)
            .max(hp.n_head * hp.head_dim / hp.o_groups)
            .max(hp.n_expert_shared.max(1) * hp.n_ff_exp),
    }
}

/// Read-ahead ring slots for TALUS_DS_PF_OVL=n: n (>= 2), or under `--xstore-auto` (`floor` = floor + margin) 2
/// plus as many as fit the live MemAvailable above floor + 512 MiB, so the ring never takes the expert pool's
/// planned bytes (the planner counts 2 slots, the same as the sequential path's buffers).
pub(super) fn ra_slots(n: usize, floor: Option<u64>, avail: Option<u64>) -> usize {
    let n = n.max(2);
    match floor {
        None => n,
        Some(f) => {
            let extra = avail.unwrap_or(0).saturating_sub(f + (512 << 20)) / STAGE as u64;
            n.min(2 + extra as usize)
        }
    }
}

/// Bytes `Pf::new` allocates for chunks of `b` tokens (0 when off), for the `--xstore-auto` planner.
pub(super) fn pf_bytes(hp: &Ds41Hparams, b: usize, pbmax: usize, max_ctx: usize) -> usize {
    if b == 0 {
        return 0;
    }
    let ncmax = max_ctx.div_ceil(256).max(1) * 256;
    let fab = fab_bytes(hp, fab_g().min(b), pbmax, ncmax);
    let sb = asb_rows(b, fab_g().min(b));
    let z = sizes(hp);
    let (n, hc, k, ff) = (hp.n_embd, hp.hc_mult, hp.n_expert_used, hp.n_ff_exp);
    let kv_cells = NRAW + hp.idx_topk;
    let f = 4
        * b
        * (2 * hc * n
            + 4 * n
            + 2 * hp.q_lora
            + hp.head_dim
            + 2 * z.mx
            + hp.n_expert
            + 2 * k
            + 3 * k * ff
            + k * n
            + 3 * z.nsh
            + 3 * n)
        + 4 * sb * (hp.n_head * hp.head_dim + hp.o_groups * hp.o_lora);
    f + eg_bytes(hp)
        + fab
        + b * kv_cells * 2
        + q8b(b, z.max_in)
        + q8b(b * k, n)
        + q8b(b * k, ff)
        + 3 * b * k * 4
        // stg + two read buffers: the sequential path's `host` pair or the 2-slot minimum read-ahead ring; slots past
        // 2 come from the headroom above floor + margin at the first chunk (`ra_slots`), so the pool is the same
        // with TALUS_DS_PF_OVL on or off
        + STAGE * 3
        + (64 << 20)
        // TALUS_DS_PF_F16: FP16 activations, the 64 MiB dequant scratch, 32 MiB BLAS workspace, hipBLASLt code
        + if pf_f16() > 0 { 2 * b * z.max_in + (256 << 20) } else { 0 }
}

/// Engram staging bytes (`Pf::eg`, allocated on first use).
fn eg_bytes(hp: &Ds41Hparams) -> usize {
    let (n, hc) = (hp.n_embd, hp.hc_mult);
    let eg = &hp.engram;
    let nr = eg.ngram_size.saturating_sub(1) * eg.heads_per_ngram;
    EB * nr * (eg.head_dim / 32 * 18 + eg.head_dim * 4 + 4) + (3 * EB * hc * n + EB * hc) * 4
}

/// Smallest chunk the prefill step-down goes to (the earlier serve default).
const STEP_MIN: usize = 2048;

/// Prefill chunk step-down margin: before each `prefill`, the chunk is the largest of
/// `--prefill-chunk`, /2, /4 .. (not below 2048) whose buffers leave MemAvailable >= this many GiB, so the 8192
/// default stays where it fits and steps down (and back up) with the live headroom. The read-ahead ring's slots past
/// the 2 planned ones then come only from the headroom above it (`ring_floor`). TALUS_DS_PF_STEP_GIB (default 11.5 =
/// the 9.5 GiB floor + the measured in-prefill dip below the post-allocation MemAvailable, up to 1.6 GiB
/// the laptop 16K); 0 = off. Chunk size and ring slots do not change the logits.
fn step_margin() -> u64 {
    let g = std::env::var("TALUS_DS_PF_STEP_GIB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(11.5);
    (g.max(0.0) * (1u64 << 30) as f64) as u64
}

/// Floor for `ra_slots`: the `--xstore-auto` floor, raised to the step-down margin (when on) so extra ring slots never
/// take MemAvailable below it.
pub(super) fn ring_floor(ra_floor: Option<u64>, margin: u64) -> Option<u64> {
    match (ra_floor, margin) {
        (f, 0) => f,
        (Some(f), m) => Some(f.max(m)),
        (None, m) => Some(m),
    }
}

/// Largest chunk of `want`, `want / 2`, .. (not below `min(STEP_MIN, want)`) whose bytes `by(b)` fit in `free` with
/// `margin` left; the smallest when none does. `margin` 0: `want`.
pub(super) fn step_chunk(want: usize, free: u64, margin: u64, by: &dyn Fn(usize) -> u64) -> usize {
    let lo = STEP_MIN.min(want);
    let mut b = want;
    while margin > 0 && b > lo && free < by(b) + margin {
        b = (b / 2).max(lo);
    }
    b
}

pub(super) struct Pf {
    b: usize,
    /// rows of `qb` / `wo` (TALUS_DS_PF_ASB sub-batch; `b` when off)
    sb: usize,
    kv_cells: usize,
    ncmax: usize,
    mx: usize,
    a: Dev,
    bb: Dev,
    hpre: Dev,
    xn: Dev,
    qa: Dev,
    qr: Dev,
    qb: Dev,
    kvr: Dev,
    wo: Dev,
    ao: Dev,
    /// per token: attention mixes [mx] then FFN mixes [mx] (mix | pre | post | comb)
    mix: Dev,
    /// per token [kv_cells] f16: raw-cell mask, then the gathered rows' mask (written by gather_sel)
    mask: Dev,
    /// [2 ncmax] f16: zeros then -inf; the compressed mask of nv visible rows starts at ncmax - nv
    cmaster: Dev,
    xq: Dev,
    /// TALUS_DS_PF_F16: [b][max_in] f16 activations
    xh: Dev,
    xq_gu: Dev,
    xq_d: Dev,
    lg: Dev,
    ids: Dev,
    wt: Dev,
    bounds: Dev,
    ent: Dev,
    smap: Dev,
    /// GPU sort scratch (TALUS_DS_FFN_V bit 2): ceil(b k / 256) chunks x n_expert counts
    sortw: Dev,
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
    stg: Dev,
    /// sequential path's read buffers, allocated on first use (unused while the read-ahead ring runs)
    host: Option<[Pinned; 2]>,
    /// engram staging for EB tokens (allocated on first use): rows, dequantized rows, gate scratch, row ids 0..
    eg: Option<[Dev; 4]>,
    /// batched FA (TALUS_DS_PF_FAB)
    fab: Option<Fab>,
    /// read-ahead ring (TALUS_DS_PF_OVL; created on the first chunk) and this chunk's jobs in order:
    /// (layer, tensor, e0, e1, id)
    ra: Option<crate::readahead::ReadAhead>,
    ra_jobs: std::collections::VecDeque<(usize, usize, usize, usize, u64)>,
    /// time in expert streaming / unpacking (host read + copy), for the run summary
    pub t_stream: f64,
    pub bytes_stream: u64,
    /// TALUS_DS_PF_PROF=1 (diagnostics; synchronises at every section): seconds per `PF_PROF_NAMES` section, and
    /// the FFN seconds per layer (streaming included)
    pub prof: Option<(Vec<f64>, Vec<f64>)>,
    /// TALUS_DS_PF_PROF=1 with batched attention: seconds per `PF_AC_NAMES` step inside attn_core (last mark time)
    /// and per `fa_class` (window / lower ratio / higher ratio): FA rows, summed n_kv, summed split count pb
    #[allow(clippy::type_complexity)]
    pub ac: Option<std::cell::RefCell<(Instant, [f64; PF_AC_NAMES.len()], [[f64; 3]; 3])>>,
}

/// attn_core steps for TALUS_DS_PF_PROF=1 (TALUS_DS_PF_AGB path): q/kv rope + raw ring, compressor, indexer scores
/// (incl. indexer q rope), top-k, row gather, batched FA, output rope; then fa again split by layer class
/// (fa_win: compress ratio 0, fa_rlo / fa_rhi: the lower / higher compress ratio), not added to the total.
/// Then (from `PF_FFN0`) the ffn steps of resident-expert layers, and the same for staged (streamed) layers: router +
/// host sort + quantize-scatter, gate, up, swiglu + down quantize, down, shared expert, combine.
pub const PF_AC_NAMES: [&str; 24] = [
    "rope_kv", "comp", "lidx", "topk", "gather", "fa", "rope_o", "fa_win", "fa_rlo", "fa_rhi",
    "route", "gate", "up", "act", "down", "shared", "comb", "route", "gate", "up", "act", "down",
    "shared", "comb",
];
pub const PF_FFN0: usize = 10;
pub const PF_FFN_N: usize = 7;

/// Prefill profile sections (TALUS_DS_PF_PROF=1).
pub const PF_PROF_NAMES: [&str; 9] = [
    "host",
    "engram",
    "hc_pre",
    "qkv",
    "attn_core",
    "attn_out",
    "hc_mid",
    "ffn",
    "hc_post",
];

impl Pf {
    pub(super) fn new(
        lib: &DsLib,
        hp: &Ds41Hparams,
        b: usize,
        ncmax: usize,
        kv_cells: usize,
        pbmax: usize,
        fa_dense: bool,
    ) -> Result<Pf> {
        let z = sizes(hp);
        let mut g = fab_g().min(b);
        let explicit = env_num("TALUS_DS_PF_FAB").is_some();
        if !explicit && (fa_dense || g + hp.swa > NRAW + 1) {
            g = 0;
        }
        let fab = if g > 0 {
            if g > 64 || g + hp.swa > NRAW + 1 || fa_dense {
                return Err(bad(format!(
                    "TALUS_DS_PF_FAB={g}: needs <= 64, <= {} (ring / window) and no --fa-dense",
                    NRAW + 1 - hp.swa.min(NRAW)
                )));
            }
            let qn = hp.n_head * hp.head_dim;
            let scr_stride = hp.n_head * pbmax * (hp.head_dim + 2);
            let ncs = agb_ncs(hp, ncmax);
            eprintln!(
                "ds41 prefill: batched FA, groups of {g} tokens{}{}",
                if agb_on() {
                    ", batched attention launches"
                } else {
                    ""
                },
                if std::env::var("TALUS_DS_FA_WMMA").is_ok_and(|v| v.starts_with('0')) {
                    ", tile FA (TALUS_DS_FA_WMMA=0)"
                } else {
                    ", WMMA FA on gfx11"
                }
            );
            Some(Fab {
                kvs: Dev::new(g * hp.head_dim * 4)?,
                sc: Dev::new(g * ncs.max(1) * 4)?,
                ncs,
                g,
                q: Dev::new(g * qn * 4)?,
                fa: Dev::new(g * qn * 4)?,
                ksel: Dev::new(g * hp.idx_topk * hp.head_dim * 2)?,
                scr: Dev::new(g * scr_stride * 4)?,
                scr_stride,
            })
        } else {
            None
        };
        let (n, hc, k, ff) = (hp.n_embd, hp.hc_mult, hp.n_expert_used, hp.n_ff_exp);
        let sb = asb_rows(b, g);
        if sb < b {
            eprintln!("ds41 prefill: attention sub-batches of {sb} rows (TALUS_DS_PF_ASB)");
        }
        let f = |x: usize| Dev::new(x * 4);
        // SAFETY: plain queries.
        let qb =
            |rows: usize, cols: usize| unsafe { (lib.ds.mmq_q8_bytes)(rows as i64, cols as i64) };
        let mut cm = vec![0u16; 2 * ncmax];
        cm[ncmax..].iter_mut().for_each(|v| *v = 0xFC00);
        let cmaster = Dev::new(2 * ncmax * 2)?;
        h2d(cmaster.p, cm.as_ptr().cast(), cm.len() * 2)?;
        Ok(Pf {
            b,
            sb,
            kv_cells,
            ncmax,
            mx: z.mx,
            a: f(b * hc * n)?,
            bb: f(b * hc * n)?,
            hpre: f(b * n)?,
            xn: f(b * n)?,
            qa: f(b * hp.q_lora)?,
            qr: f(b * hp.q_lora)?,
            qb: f(sb * hp.n_head * hp.head_dim)?,
            kvr: f(b * hp.head_dim)?,
            wo: f(sb * hp.o_groups * hp.o_lora)?,
            ao: f(b * n)?,
            mix: f(b * 2 * z.mx)?,
            mask: Dev::new(b * kv_cells * 2)?,
            cmaster,
            xq: Dev::new(qb(b, z.max_in))?,
            xh: Dev::new(if pf_f16() > 0 { 2 * b * z.max_in } else { 64 })?,
            xq_gu: Dev::new(qb(b * k, n))?,
            xq_d: Dev::new(qb(b * k, ff))?,
            lg: f(b * hp.n_expert)?,
            ids: f(b * k)?,
            wt: f(b * k)?,
            bounds: f(hp.n_expert + 2)?,
            ent: f(b * k)?,
            smap: f(b * k)?,
            sortw: f((b * k).div_ceil(256) * hp.n_expert)?,
            yg: f(b * k * ff)?,
            yu: f(b * k * ff)?,
            hh: f(b * k * ff)?,
            yd: f(b * k * n)?,
            shg: f(b * z.nsh)?,
            shu: f(b * z.nsh)?,
            shh: f(b * z.nsh)?,
            sho: f(b * n)?,
            mo: f(b * n)?,
            fo: f(b * n)?,
            stg: Dev::new(STAGE)?,
            host: None,
            eg: None,
            fab,
            ra: None,
            ra_jobs: Default::default(),
            t_stream: 0.0,
            bytes_stream: 0,
            prof: env_on("TALUS_DS_PF_PROF")
                .then(|| (vec![0.0; PF_PROF_NAMES.len()], vec![0.0; hp.n_layer])),
            ac: env_on("TALUS_DS_PF_PROF").then(|| {
                std::cell::RefCell::new((Instant::now(), [0.0; PF_AC_NAMES.len()], [[0.0; 3]; 3]))
            }),
        })
    }
}

/// Where a routed-expert tensor's bytes come from in prefill.
#[derive(Clone, Copy)]
enum Src {
    /// plain ggml rows on the device
    Dev(*const c_void),
    /// R4 on the device (unpacked per group)
    R4(*const c_void),
    /// the GGUF (tensor index j of the layer's locs)
    File(usize),
    /// TALUS_DS_RES=expert: resident slots (base, R4?) for the layer's resident experts, the GGUF (locs[j]) for the rest
    Hyb(*const c_void, bool, usize),
}

impl Ds41Engine {
    /// PLD v1: the next prefill calls fetch only the routed experts with rows (hybrid / streamed layers).
    pub fn set_pf_sparse(&mut self, on: bool) {
        self.pf_sparse = on;
    }

    /// PLD v2: the next prefill calls run the dense products on the int8 MMQ instead of TALUS_DS_PF_F16, whose
    /// per-call FP16 dequant of the whole weight dominates a k + 1-row verify (qkv + attn_out ~270 ms per call).
    pub fn set_pf_mmq(&mut self, on: bool) {
        self.pf_mmq = on;
    }

    pub fn prefill_chunk(&self) -> usize {
        self.pf.as_ref().map_or(0, |p| p.b)
    }

    /// (seconds, bytes) spent streaming / unpacking expert groups in prefill so far.
    /// TALUS_DS_PF_PROF=1: (seconds per `PF_PROF_NAMES` section, FFN seconds per layer) so far.
    pub fn prefill_prof(&self) -> Option<&(Vec<f64>, Vec<f64>)> {
        self.pf.as_ref().and_then(|p| p.prof.as_ref())
    }

    /// TALUS_DS_PF_PROF=1: seconds per `PF_AC_NAMES` attn_core step so far.
    pub fn prefill_prof_ac(&self) -> Option<[f64; PF_AC_NAMES.len()]> {
        self.pf
            .as_ref()
            .and_then(|p| p.ac.as_ref())
            .map(|c| c.borrow().1)
    }

    /// TALUS_DS_PF_PROF=1: per FA layer class, [rows, summed n_kv, summed pb] so far.
    pub fn prefill_prof_fa(&self) -> Option<[[f64; 3]; 3]> {
        self.pf
            .as_ref()
            .and_then(|p| p.ac.as_ref())
            .map(|c| c.borrow().2)
    }

    /// TALUS_DS_PF_PROF=1: add the time since the last attn_core mark to step `k` (k = None only resets the clock).
    fn ac_mark(&self, k: Option<usize>) -> Result<()> {
        self.ac_mark_fa(k, None)
    }

    /// `ac_mark`, and for a batched FA step also the same time to its layer class slot (7 + class) and the class's
    /// rows / n_kv / pb sums.
    fn ac_mark_fa(&self, k: Option<usize>, fa: Option<(usize, &[c_int], &[c_int])>) -> Result<()> {
        if let Some(c) = self.pf.as_ref().and_then(|p| p.ac.as_ref()) {
            sync(self.s)?;
            let mut c = c.borrow_mut();
            let now = Instant::now();
            let dt = (now - c.0).as_secs_f64();
            if let Some(k) = k {
                c.1[k] += dt;
            }
            if let Some((cls, nkv, pb)) = fa {
                c.1[7 + cls] += dt;
                c.2[cls][0] += nkv.len() as f64;
                c.2[cls][1] += nkv.iter().map(|&v| v as f64).sum::<f64>();
                c.2[cls][2] += pb.iter().map(|&v| v as f64).sum::<f64>();
            }
            c.0 = now;
        }
        Ok(())
    }

    /// FA profile class of a layer: 0 window only, 1 the lowest positive compress ratio, 2 any higher one.
    fn fa_class(&self, il: usize) -> usize {
        let r = self.layers[il].ratio as usize;
        let lo = self
            .hp
            .compress_ratios
            .iter()
            .filter(|&&x| x > 0)
            .min()
            .map_or(0, |&x| x as usize);
        match r {
            0 => 0,
            _ if r == lo => 1,
            _ => 2,
        }
    }

    pub fn prefill_stream_stats(&self) -> (f64, u64) {
        self.pf
            .as_ref()
            .map_or((0.0, 0), |p| (p.t_stream, p.bytes_stream))
    }

    /// Batched prefill of `toks` at the next positions (in chunks of `--prefill-chunk`); `cb(i, logits)` gets the
    /// logits of every token i >= `want_from` (index into `toks`), in order.
    pub fn prefill(
        &mut self,
        toks: &[u32],
        want_from: usize,
        cb: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if self.pf.is_none() {
            return Err(bad("prefill: engine loaded without --prefill-chunk".into()));
        }
        self.pf_fit()?;
        let bmax = self.prefill_chunk();
        let trim = pf_trim(self.hp.swa);
        self.pf_keep = 0;
        if trim > 0 && self.head.is_none() && self.pf_trim_layer().is_some() {
            let end = self.pf_trim_end.unwrap_or(self.pos + toks.len());
            // every wanted row keeps >= trim rows of backtrack (rows with less, e.g. the first KLD rows
            // when keep was the first wanted row, carried all of the excess KLD)
            let keep = end
                .min(self.pos.saturating_add(want_from))
                .saturating_sub(trim);
            if keep > self.pos {
                self.pf_keep = keep;
            }
        }
        let mut i0 = 0;
        let dsp_start = self.pos;
        self.dsp_pf_end = self.pos + toks.len();
        let r: Result<()> = (|| {
            while i0 < toks.len() {
                let i1 = (i0 + bmax).min(toks.len());
                self.prefill_one(&toks[i0..i1])?;
                let k0 = self.pf_k0;
                for (j, i) in (i0..i1).enumerate() {
                    if i >= want_from {
                        let jr = j.checked_sub(k0).ok_or_else(|| {
                            bad(format!("prefill trim: logits of row {i} not run"))
                        })?;
                        let lg = self.pf_logits(jr)?;
                        cb(i, &lg)?;
                    }
                }
                i0 = i1;
            }
            Ok(())
        })();
        self.pf_keep = 0;
        self.pf_k0 = 0;
        r?;
        // DSpark P1b: the prompt's last DSP_WIN positions into the drafter ring, in order
        if let Some(g) = &self.dsp {
            let end = self.dsp_pf_end;
            for p in dsp_start.max(end.saturating_sub(super::super::dspark::DSP_WIN))..end {
                self.dsp_push_pf(g, p)?;
            }
        }
        // Under --xstore-auto the ring is not in the plan: give its pinned slots back before decode.
        if self.ra_floor.is_some() {
            self.pf.as_mut().unwrap().ra = None;
        }
        Ok(())
    }

    /// Serve: the prompt end `TALUS_DS_PF_TRIM` counts back from while the prompt is prefilled in several calls
    /// (None: each call's own end).
    pub fn set_pf_trim_end(&mut self, end: Option<usize>) {
        self.pf_trim_end = end;
    }

    /// The first decoder layer for `TALUS_DS_PF_TRIM`: the last owned layer with its own compressor (the later layers
    /// read its compressed cache), when no later layer has its own compressor or Engram rows.
    fn pf_trim_layer(&self) -> Option<usize> {
        let r = self.layers.range();
        let d0 = r
            .clone()
            .filter(|&il| self.layers[il].comp.is_some())
            .last()?;
        (d0 > 0 && r.start == 0 && (d0 + 1..r.end).all(|il| self.layers[il].engram.is_none()))
            .then_some(d0)
    }

    /// The chunk step-down (`step_margin`): rebuilds the prefill buffers at the chunk that fits MemAvailable now.
    fn pf_fit(&mut self) -> Result<()> {
        let (want, ncmax, kv_cells, pbmax, fa_dense) = self.pf_geom;
        let margin = step_margin();
        let Some(avail) = super::meminfo_avail() else {
            return Ok(());
        };
        let hp = &self.hp;
        let by = |b: usize| pf_bytes(hp, b, pbmax, ncmax) as u64;
        let pf = self.pf.as_ref().unwrap();
        // what the current buffers hold now (the lazy read buffers / Engram staging count once allocated)
        let mut held = by(pf.b);
        if pf.host.is_none() && pf.ra.is_none() {
            held -= 2 * STAGE as u64;
        }
        if pf.eg.is_none() {
            held -= eg_bytes(hp) as u64;
        }
        let b = step_chunk(want, avail + held, margin, &by);
        let gib = |x: u64| x as f64 / (1u64 << 30) as f64;
        if b != pf.b || !self.pf_logged {
            eprintln!(
                "ds41 prefill: chunk {} -> {b} (want {want}; MemAvailable {:.2} GiB, buffers {:.2} -> {:.2} GiB, step-down margin {:.1} GiB)",
                pf.b,
                gib(avail),
                gib(held),
                gib(by(b)),
                gib(margin)
            );
            self.pf_logged = true;
        }
        if b != pf.b {
            sync(self.s)?;
            let old = self.pf.take().unwrap();
            let (t, by_s, prof, ac) = (
                old.t_stream,
                old.bytes_stream,
                old.prof.clone(),
                old.ac.clone(),
            );
            drop(old);
            let mut n = Pf::new(&self.lib, &self.hp, b, ncmax, kv_cells, pbmax, fa_dense)?;
            (n.t_stream, n.bytes_stream, n.prof, n.ac) = (t, by_s, prof, ac);
            self.pf = Some(n);
        }
        Ok(())
    }

    /// TALUS_DS_FA_PROBE=N (diagnostic, off by default): for the first N FAB groups with masked gathered rows, rerun
    /// `talus_ds_fa_batch` on a copy of the group's K rows with every masked row (mask -inf) zeroed and count the
    /// output values that differ bitwise (0 = the FA ignores masked-row contents). Logs the masked rows' magnitude and
    /// non-finite halves. The run's own buffers are not changed.
    #[allow(clippy::type_complexity)]
    fn fa_probe(
        &mut self,
        il: usize,
        t0: usize,
        nkv: &[c_int],
        pb: &[c_int],
        bufs: (
            *mut f32,
            *mut f32,
            *mut c_void,
            *mut c_void,
            *mut f32,
            usize,
        ),
        dims: (usize, usize, usize),
    ) -> Result<()> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static DONE: AtomicUsize = AtomicUsize::new(0);
        let lim = env_num("TALUS_DS_FA_PROBE").unwrap_or(0);
        if DONE.load(Ordering::Relaxed) >= lim {
            return Ok(());
        }
        let (fq, ffa, fk, mk, fscr, fstride) = bufs;
        let (qn, kst, kv_cells) = dims;
        let g = nkv.len();
        sync(self.s)?;
        let mut m = vec![0u16; g * kv_cells];
        let mut k = vec![0u16; g * kst];
        let mut o = vec![0f32; g * qn];
        d2h(m.as_mut_ptr().cast(), mk, m.len() * 2)?;
        d2h(k.as_mut_ptr().cast(), fk, k.len() * 2)?;
        d2h(o.as_mut_ptr().cast(), ffa.cast(), o.len() * 4)?;
        let lat = self.hp.head_dim;
        let (mut nm, mut nz, mut nf, mut mx) = (0usize, 0usize, 0usize, 0f32);
        for j in 0..g {
            for i in 0..(nkv[j] as usize - NRAW) {
                if m[j * kv_cells + NRAW + i] != 0xFC00 {
                    continue;
                }
                nm += 1;
                let row = &mut k[j * kst + i * lat..j * kst + (i + 1) * lat];
                nz += row.iter().any(|&h| h & 0x7FFF != 0) as usize;
                for h in row.iter_mut() {
                    if *h & 0x7C00 == 0x7C00 {
                        nf += 1;
                    } else {
                        mx = mx.max(h2f(*h).abs());
                    }
                    *h = 0;
                }
            }
        }
        if nm == 0 {
            return Ok(());
        }
        DONE.fetch_add(1, Ordering::Relaxed);
        let k2 = Dev::new(k.len() * 2)?;
        let o2 = Dev::new(o.len() * 4)?;
        h2d(k2.p, k.as_ptr().cast(), k.len() * 2)?;
        let l = &self.layers[il];
        // SAFETY: the same launch as the run's (same q, raw ring, mask, scratch), K rows and out in the probe's buffers.
        ck(
            unsafe {
                (self.lib.ds.fa_batch)(
                    fq,
                    o2.f(),
                    qn as i64,
                    l.kc.p,
                    NRAW as c_int,
                    k2.p,
                    kst as i64,
                    mk,
                    kv_cells as i64,
                    l.sinks.f(),
                    self.hp.n_head as c_int,
                    1.0 / (lat as f32).sqrt(),
                    nkv.as_ptr(),
                    pb.as_ptr(),
                    g as c_int,
                    fscr,
                    fstride as i64,
                    self.s as _,
                )
            },
            "talus_ds_fa_batch (probe)",
        )?;
        sync(self.s)?;
        let mut o2h = vec![0f32; o.len()];
        d2h(o2h.as_mut_ptr().cast(), o2.p, o2h.len() * 4)?;
        let (mut nd, mut md, mut tok) = (0usize, 0f32, Vec::new());
        for (i, (a, b)) in o.iter().zip(&o2h).enumerate() {
            if a.to_bits() != b.to_bits() {
                nd += 1;
                md = md.max((a - b).abs());
                let j = i / qn;
                if tok.last() != Some(&j) {
                    tok.push(j);
                }
            }
        }
        eprintln!(
            "ds41 fa-probe il {il} tok {t0}+{g} nkv {}..{}: masked rows {nm} (nonzero {nz}, non-finite halves {nf}, max|x| {mx:.3e}) -> out diffs {nd}/{} max|d| {md:.3e} in {} tokens {:?}",
            nkv.iter().min().unwrap(),
            nkv.iter().max().unwrap(),
            o.len(),
            tok.len(),
            &tok[..tok.len().min(8)]
        );
        Ok(())
    }

    fn pf_ptrs(&self) -> &Pf {
        self.pf.as_ref().unwrap()
    }

    /// Logits of row j of the last chunk (the decode tail: hc_final, norm, output GEMV).
    fn pf_logits(&self, j: usize) -> Result<Vec<f32>> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        let pf = self.pf_ptrs();
        let fpre = pf
            .mix
            .f()
            .wrapping_add((j * 2 + 1) * pf.mx + self.hp.hc_mix());
        // SAFETY: [hc][n] -> [n] with the last layer's FFN pre-mix of token j.
        ck(
            unsafe {
                (self.lib.ds.hc_final)(
                    pf.a.f().add(j * hc * n),
                    fpre,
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
        let mut v = vec![0f32; nv];
        sync(self.s)?;
        d2h(v.as_mut_ptr().cast(), self.logits.p, nv * 4)?;
        Ok(v)
    }

    /// rows x [n_in] (row stride ldx floats) -> y rows (stride ldy): MMQ when the matrix fits, else the decode GEMV.
    fn pf_dense(
        &self,
        d: &Dense,
        x: *const f32,
        ldx: usize,
        rows: usize,
        y: *mut f32,
        ldy: usize,
    ) -> Result<()> {
        if !d.mmq || env_on("TALUS_DS_PF_GEMV") {
            for r in 0..rows {
                self.gemv(d, x.wrapping_add(r * ldx), y.wrapping_add(r * ldy))?;
            }
            return Ok(());
        }
        if self.dense_f16(d.ty, d.w.p, x, ldx, y, ldy, rows, d.n_out, d.n_in, false)? {
            return Ok(());
        }
        let pf = self.pf_ptrs();
        self.mmq_q(x, std::ptr::null(), pf.xq.p, d.ty, d.n_in, ldx, rows)?;
        self.mmq_mm(d.ty, d.w.p, pf.xq.p, y, rows, d.n_out, d.n_in, ldy)
    }

    /// Two products of the same input rows (q_a / kv, sh_gate / sh_up). With TALUS_DS_PF_XH_REUSE=1 (opt-in,
    /// bitwise) the second FP16 product reuses the first one's FP16 copy of x instead of converting it again.
    #[allow(clippy::too_many_arguments)]
    fn pf_dense_pair(
        &self,
        a: &Dense,
        ya: *mut f32,
        lda: usize,
        b: &Dense,
        yb: *mut f32,
        ldb: usize,
        x: *const f32,
        ldx: usize,
        rows: usize,
    ) -> Result<()> {
        let reuse = xh_reuse()
            && a.mmq
            && b.mmq
            && a.n_in == b.n_in
            && !env_on("TALUS_DS_PF_GEMV")
            && self.dense_f16(a.ty, a.w.p, x, ldx, ya, lda, rows, a.n_out, a.n_in, false)?;
        if !reuse {
            self.pf_dense(a, x, ldx, rows, ya, lda)?;
            return self.pf_dense(b, x, ldx, rows, yb, ldb);
        }
        if self.dense_f16(b.ty, b.w.p, x, ldx, yb, ldb, rows, b.n_out, b.n_in, true)? {
            return Ok(());
        }
        self.pf_dense(b, x, ldx, rows, yb, ldb)
    }

    /// TALUS_DS_PF_F16 product; false when off or not covered (the caller runs the MMQ). `reuse`: xh already holds
    /// these x rows in FP16 (the previous dense_f16 call's input), so the conversion is skipped.
    #[allow(clippy::too_many_arguments)]
    fn dense_f16(
        &self,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        ldx: usize,
        y: *mut f32,
        ldy: usize,
        rows: usize,
        n_out: usize,
        n_in: usize,
        reuse: bool,
    ) -> Result<bool> {
        if rows * n_in > self.pf_ptrs().b * sizes(&self.hp).max_in {
            return Ok(false);
        }
        let xh = self.pf_ptrs().xh.p;
        self.dense_f16_h(
            ty,
            w,
            x,
            ldx,
            y,
            ldy,
            rows,
            n_out,
            n_in,
            xh,
            if reuse { 8 } else { 0 },
        )
    }

    /// `dense_f16` with the FP16 input at `xh` and mode bits `bits` (8: xh holds x as [rows][n_in]; 16: xh holds x
    /// with x's row stride ldx, TALUS_DS_PF_ROPE_H). The caller sizes xh.
    #[allow(clippy::too_many_arguments)]
    fn dense_f16_h(
        &self,
        ty: c_int,
        w: *const c_void,
        x: *const f32,
        ldx: usize,
        y: *mut f32,
        ldy: usize,
        rows: usize,
        n_out: usize,
        n_in: usize,
        xh: *mut c_void,
        bits: usize,
    ) -> Result<bool> {
        let m = pf_f16();
        if m == 0 || self.pf_mmq {
            return Ok(false);
        }
        // SAFETY: x rows x ldx floats, y rows x ldy floats, w n_out ggml rows of n_in, xh [b][max_in] halves.
        let r = unsafe {
            (self.lib.ds.dense_f16)(
                self.tk,
                ty,
                w,
                x,
                ldx as i64,
                y,
                ldy as i64,
                rows as i64,
                n_out as i64,
                n_in as i64,
                xh,
                (m | bits) as i32,
                self.s as _,
            )
        };
        match r {
            0 => Ok(true),
            1 => Ok(false),
            e => Err(bad(format!("talus_ds_pf_dense_f16 failed ({e})"))),
        }
    }

    fn mmq_q(
        &self,
        x: *const f32,
        ids: *const i32,
        xq: *mut c_void,
        ty: c_int,
        cols: usize,
        ld: usize,
        rows: usize,
    ) -> Result<()> {
        // SAFETY: x rows [ids[r] | r] of ld floats (cols used), xq sized for rows x cols.
        ck(
            unsafe {
                (self.lib.ds.mmq_quantize)(
                    self.tk,
                    x,
                    ids,
                    xq,
                    ty,
                    cols as i64,
                    ld as i64,
                    rows as i64,
                    self.s as _,
                )
            },
            "tk_q36_mmq_quantize",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mmq_mm(
        &self,
        ty: c_int,
        w: *const c_void,
        xq: *const c_void,
        y: *mut f32,
        rows: usize,
        n_out: usize,
        n_in: usize,
        ldy: usize,
    ) -> Result<()> {
        // SAFETY: w [n_out] ggml rows of n_in, xq rows x n_in in the MMQ layout of ty, y rows x ldy.
        ck(
            unsafe {
                (self.lib.ds.prefill_mmq)(
                    self.tk,
                    ty,
                    w,
                    xq,
                    y,
                    rows as i64,
                    n_out as i64,
                    n_in as i64,
                    ldy as i64,
                    self.s as _,
                )
            },
            "tk_prefill_mmq",
        )
    }

    fn rms_rows(&self, x: *const f32, w: &Dev, y: *mut f32, rows: usize, n: usize) -> Result<()> {
        // SAFETY: rows x n floats each.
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

    /// One chunk (<= the chunk size) at positions pos.. : leaves the per-token rows of the last layer in pf.a / mix.
    fn prefill_one(&mut self, toks: &[u32]) -> Result<()> {
        if self.layers.lo > 0 {
            return Err(bad("prefill: a worker stage is driven by its head".into()));
        }
        self.prefill_stage(toks, None)
    }

    /// Floats of a chunk's stage boundary state: the residual rows pf.a [bn][hc][n], then the mix blocks
    /// [bn][2 mx] (the next layer reads the FFN slot's pre).
    pub(super) fn pf_state_len(&self, bn: usize) -> usize {
        let pf = self.pf_ptrs();
        bn * (self.hp.hc_mult * self.hp.n_embd + 2 * pf.mx)
    }

    /// `prefill_one` over the owned layers. `io` (a worker stage): the chunk's boundary state in (instead of the
    /// embeddings) and out; None on a head: the worker computes the rest of the stack in between (`remote_prefill`).
    pub(super) fn prefill_stage(&mut self, toks: &[u32], io: Option<&mut [f32]>) -> Result<()> {
        let bn_all = toks.len();
        let p_start = self.pos;
        let (mut bn, mut p0) = (bn_all, p_start);
        self.pf_k0 = 0;
        let prof = self.pf_ptrs().prof.is_some();
        let mut acc = [0.0f64; PF_PROF_NAMES.len()];
        let mut acc_l = vec![0.0f64; self.hp.n_layer];
        let mut tm = std::time::Instant::now();
        macro_rules! mark {
            ($k:expr) => {
                if prof {
                    sync(self.s)?;
                    let now = std::time::Instant::now();
                    let d = (now - tm).as_secs_f64();
                    acc[$k] += d;
                    tm = now;
                    d
                } else {
                    0.0
                }
            };
        }
        if p0 + bn > self.opts.max_ctx {
            return Err(bad(format!("context full ({})", self.opts.max_ctx)));
        }
        let hp = self.hp.clone();
        let (n, hc, lat, nh) = (hp.n_embd, hp.hc_mult, hp.head_dim, hp.n_head);
        let topk = hp.idx_topk;
        let (kv_cells, ncmax, mx) = {
            let pf = self.pf_ptrs();
            (pf.kv_cells, pf.ncmax, pf.mx)
        };
        // embeddings (decode's host dequant) and the per-token raw masks of a simulated cell_pos
        let te = self.tok_embd.clone();
        let rb = te.row_bytes() as usize;
        let mut x = Vec::with_capacity(bn * hc * n);
        let mut row = vec![0u8; rb];
        for &tok in toks.iter().filter(|_| io.is_none()) {
            read_loc(
                &self.files,
                &self.cat,
                &te,
                tok as u64 * rb as u64,
                &mut row,
            )?;
            let e = super::deq::dequant(te.ty, &row, n);
            for _ in 0..hc {
                x.extend_from_slice(&e);
            }
        }
        let win = hp.swa as i64;
        // TALUS_DS_PF_TRIM: decoder layers from d0 skip the rows before `keep` (k0 of this chunk) and mask their cells
        let keep = self.pf_keep;
        let d0 = if keep > 0 && io.is_none() && p_start < keep + hp.swa {
            self.pf_trim_layer()
        } else {
            None
        };
        let k0 = d0.map_or(0, |_| keep.saturating_sub(p_start).min(bn_all));
        let mut cp = self.cell_pos.clone();
        let mut m = vec![0u16; bn * kv_cells];
        let mut m2 = vec![
            0u16;
            if d0.is_some() {
                (bn - k0) * kv_cells
            } else {
                0
            }
        ];
        for b in 0..bn {
            let t = (p0 + b) as i64;
            cp[(p0 + b) % NRAW] = t;
            for (c, &p) in cp.iter().enumerate() {
                let on = p >= 0 && p <= t && t - p < win;
                m[b * kv_cells + c] = if on { 0 } else { 0xFC00 };
                if d0.is_some() && b >= k0 {
                    m2[(b - k0) * kv_cells + c] = if on && p >= keep as i64 { 0 } else { 0xFC00 };
                }
            }
        }
        {
            let pf = self.pf_ptrs();
            sync(self.s)?;
            match io.as_deref() {
                None => h2d(pf.a.p, x.as_ptr().cast(), x.len() * 4)?,
                Some(st) => {
                    let na = bn * hc * n;
                    if st.len() != na + bn * 2 * mx {
                        return Err(bad(format!("prefill stage: state of {} floats", st.len())));
                    }
                    h2d(pf.a.p, st.as_ptr().cast(), na * 4)?;
                    h2d(pf.mix.p, st[na..].as_ptr().cast(), bn * 2 * mx * 4)?;
                }
            }
            h2d(pf.mask.p, m.as_ptr().cast(), m.len() * 2)?;
        }
        let pp = PfP::of(self.pf_ptrs());
        let hmix = hp.hc_mix();
        let mixp = |b: usize, j: usize| -> [*mut f32; 4] {
            let base = pp.mix.wrapping_add((b * 2 + j) * mx);
            [
                base,
                base.wrapping_add(hmix),
                base.wrapping_add(hmix + hc),
                base.wrapping_add(hmix + 2 * hc),
            ]
        };
        let a_ = |b: usize| pp.a.wrapping_add(b * hc * n);
        let b_ = |b: usize| pp.bb.wrapping_add(b * hc * n);
        let hpre = |b: usize| pp.hpre.wrapping_add(b * n);
        let ctx_toks: Vec<u32> = self.hist[self.hist.len().saturating_sub(64)..].to_vec();
        let hc1 = env_on("TALUS_DS_PF_HC1");
        let eg_rx = if env_on("TALUS_DS_PF_ENGRAM1") {
            None
        } else {
            self.pf_engram_prefetch(toks, &ctx_toks, p0)
        };
        // a chunk wholly before `keep` runs no FFN from d0 on: no read-ahead for those layers
        self.ra_submit(match d0 {
            Some(d) if k0 == bn_all => d,
            _ => usize::MAX,
        })?;
        mark!(0);
        for il in self.layers.range() {
            if self.layers[il].engram.is_some() && self.engram_reader.is_some() {
                if env_on("TALUS_DS_PF_ENGRAM1") {
                    for (b, &tok) in toks.iter().enumerate() {
                        let prev: Vec<u32> =
                            ctx_toks.iter().chain(toks[..b].iter()).copied().collect();
                        self.engram_at(il, tok, &prev, p0 + b, a_(b))?;
                    }
                } else {
                    for b0 in (0..bn).step_by(EB) {
                        let b1 = (b0 + EB).min(bn);
                        let buf = match &eg_rx {
                            Some(rx) => rx
                                .recv()
                                .map_err(|_| bad("engram prefetch thread ended early".into()))?
                                .map_err(|e| bad(format!("engram rows: {e}")))?,
                            None => {
                                let prev: Vec<u32> =
                                    ctx_toks.iter().chain(toks[..b0].iter()).copied().collect();
                                self.pf_engram_read(il, &toks[b0..b1], &prev, p0 + b0)?
                            }
                        };
                        self.pf_engram(il, b1 - b0, &buf, a_(b0), &pp)?;
                    }
                }
            }
            // DSpark P1b: the hc-mean input residual of the prompt's last DSP_WIN positions at a target layer (after a
            // trim compaction at d0 the chunk's rows start at k0)
            if let Some(g) = self.dsp_cap() {
                if let Some(j) = g.tl.iter().position(|&x| x == il) {
                    let off = if k0 > 0 && d0.is_some_and(|d| il > d) {
                        k0
                    } else {
                        0
                    };
                    for b in off..bn {
                        let p = p0 + b;
                        if p + super::super::dspark::DSP_WIN >= self.dsp_pf_end {
                            self.dspark_capture(g, a_(b - off), Self::dsp_cap_pf(g, p, j))?;
                        }
                    }
                }
            }
            mark!(1);
            if Some(il) == d0 {
                if k0 > 0 {
                    self.pf_trim_comp(il, p0, k0, &pp)?;
                    self.pf_k0 = k0;
                    if k0 == bn {
                        break;
                    }
                    // the kept rows' residual and mix blocks to the front (via the free bb / xn scratch)
                    let (na, nm, kb) = (hc * n, 2 * mx, bn - k0);
                    d2d_async(
                        pp.bb.cast(),
                        pp.a.wrapping_add(k0 * na).cast(),
                        kb * na * 4,
                        self.s,
                    )?;
                    d2d_async(pp.a.cast(), pp.bb.cast(), kb * na * 4, self.s)?;
                    d2d_async(
                        pp.xn.cast(),
                        pp.mix.wrapping_add(k0 * nm).cast(),
                        kb * nm * 4,
                        self.s,
                    )?;
                    d2d_async(pp.mix.cast(), pp.xn.cast(), kb * nm * 4, self.s)?;
                    bn = kb;
                    p0 += k0;
                }
                sync(self.s)?;
                h2d(self.pf_ptrs().mask.p, m2.as_ptr().cast(), m2.len() * 2)?;
            }
            let l = &self.layers[il];
            if hc1 {
                for b in 0..bn {
                    self.hc_mixes_p(a_(b), &l.hc_attn, mixp(b, 0))?;
                    if il > 0 {
                        self.hc_pre(a_(b), mixp(b, 1)[1], hpre(b))?;
                    }
                }
            } else {
                // decode order: the attention pre reads the FFN slot's pre (as decode's fmix[1]); pp.bb is free here
                self.pf_hc_mixes(pp.a, &l.hc_attn, pp.bb, pp.mix, bn)?;
                if il > 0 {
                    self.pf_hc_pre(pp.a, mx + hmix, pp.hpre, bn, pp.mix, mx)?;
                }
            }
            if il == 0 {
                for b in 0..bn {
                    self.rms(a_(b), &l.attn_norm, pp.xn.wrapping_add(b * n), n)?;
                }
            }
            if il > 0 {
                self.rms_rows(pp.hpre, &l.attn_norm, pp.xn, bn, n)?;
            }
            mark!(2);
            let l = &self.layers[il];
            self.pf_dense_pair(&l.q_a, pp.qa, hp.q_lora, &l.kv, pp.kvr, lat, pp.xn, n, bn)?;
            self.rms_rows(pp.qa, &l.q_a_norm, pp.qr, bn, hp.q_lora)?;
            mark!(3);
            let r = self.layers[il].ratio;
            let fab = self
                .pf_ptrs()
                .fab
                .as_ref()
                .map(|f| (f.g, f.q.f(), f.fa.f(), f.ksel.p, f.scr.f(), f.scr_stride));
            let gsz = fab.map_or(1, |f| f.0);
            let qn = nh * lat;
            let pre = self.pf_bf_batch(il, bn, &pp)?;
            // TALUS_DS_PF_LB: layers without their own compressor / indexer (kv / idx sharers, raw layers)
            // need no precomputed rows, so they take the batched group path too instead of attn_core per token
            let own = self.layers[il].comp.is_some() || self.layers[il].idx.is_some();
            let agb = fab.is_some() && (pre.is_some() || (!own && pf_lb() & 1 != 0)) && agb_on();
            mark!(4);
            let sb = self.pf_ptrs().sb;
            for s0 in (0..bn).step_by(sb) {
                let s1 = (s0 + sb).min(bn);
                // TALUS_DS_PF_ASB: the q / attention-out rows of s0..s1 sit at qb[0..]; pq.qb is a virtual base so
                // row b stays at pq.qb + b qn
                let pq = PfP {
                    qb: pp.qb.wrapping_sub(s0 * qn),
                    ..pp
                };
                // TALUS_DS_PF_ROPE_H: the inverse ropes below write rows s0..s1 of q in FP16 to xh [s1 - s0][qn]
                // too (xh is free from q_b's product to out_a's)
                let fold = agb
                    && rope_h()
                    && pf_f16() == 2
                    && (s1 - s0) * qn <= self.pf_ptrs().b * sizes(&self.hp).max_in;
                self.pf_dense(
                    &self.layers[il].q_b,
                    pp.qr.wrapping_add(s0 * hp.q_lora),
                    hp.q_lora,
                    s1 - s0,
                    pp.qb,
                    qn,
                )?;
                mark!(3);
                self.ac_mark(None)?;
                for g0 in (s0..s1).step_by(gsz) {
                    let g1 = (g0 + gsz).min(s1);
                    let mut nkv: Vec<c_int> = Vec::with_capacity(g1 - g0);
                    if agb {
                        nkv = self.attn_group_b(il, p0, g0, g1, &pq, pre)?;
                    }
                    for b in (g0..g1).filter(|_| !agb) {
                        let t = p0 + b;
                        let v = self.vis(r, t);
                        let cm = if r > 0 && v.nc > 0 {
                            Some(
                                pq.cmaster
                                    .cast::<u8>()
                                    .wrapping_add((ncmax - v.nv) * 2)
                                    .cast::<c_void>(),
                            )
                        } else {
                            None
                        };
                        let q = pq.qb.wrapping_add(b * qn);
                        let j = b - g0;
                        let p = CoreP {
                            xn: pq.xn.wrapping_add(b * n),
                            qr: pq.qr.wrapping_add(b * hp.q_lora),
                            qb: q,
                            kvr: pq.kvr.wrapping_add(b * lat),
                            mask: pq.mask.cast::<u8>().wrapping_add(b * kv_cells * 2).cast(),
                            sel_off: b * topk,
                            cmask: cm,
                            der: q,
                            pre: pre.map(|(ck, cg, iqr, iw)| PreRows {
                                ck: ck.wrapping_add(b * lat),
                                cg: cg.wrapping_add(b * lat),
                                iqr: iqr.wrapping_add(b * hp.idx_heads * hp.idx_dim),
                                iw: iw.wrapping_add(b * hp.idx_heads),
                            }),
                            defer: fab.map(|f| {
                                (
                                    f.1.wrapping_add(j * qn),
                                    f.3.cast::<u8>()
                                        .wrapping_add(j * topk * lat * 2)
                                        .cast::<c_void>(),
                                )
                            }),
                            phase: CorePhase::Full,
                            chain: false,
                        };
                        nkv.push(self.attn_core(il, t, None, &p)? as c_int);
                    }
                    if let Some((_, fq, ffa, fk, fscr, fstride)) = fab {
                        let l = &self.layers[il];
                        let pb: Vec<c_int> = nkv
                            .iter()
                            .map(|&k| self.fa_pb(k as usize) as c_int)
                            .collect();
                        // SAFETY: g1 - g0 <= G rows of q / out / ksel / scratch, masks of tokens g0.. in pq.mask,
                        // raw ring kc [NRAW][lat]; nkv / pb are copied into the kernel arguments at launch.
                        ck(
                            unsafe {
                                (self.lib.ds.fa_batch)(
                                    fq,
                                    ffa,
                                    qn as i64,
                                    l.kc.p,
                                    NRAW as c_int,
                                    fk,
                                    (topk * lat) as i64,
                                    pq.mask.cast::<u8>().wrapping_add(g0 * kv_cells * 2).cast(),
                                    kv_cells as i64,
                                    l.sinks.f(),
                                    nh as c_int,
                                    1.0 / (lat as f32).sqrt(),
                                    nkv.as_ptr(),
                                    pb.as_ptr(),
                                    (g1 - g0) as c_int,
                                    fscr,
                                    fstride as i64,
                                    self.s as _,
                                )
                            },
                            "talus_ds_fa_batch",
                        )?;
                        self.ac_mark_fa(Some(5), Some((self.fa_class(il), &nkv, &pb)))?;
                        if env_num("TALUS_DS_FA_PROBE").is_some_and(|n| n > 0) {
                            let mk = pp
                                .mask
                                .cast::<u8>()
                                .wrapping_add(g0 * kv_cells * 2)
                                .cast::<c_void>();
                            self.fa_probe(
                                il,
                                p0 + g0,
                                &nkv,
                                &pb,
                                (fq, ffa, fk, mk, fscr, fstride),
                                (qn, topk * lat, kv_cells),
                            )?;
                        }
                        let nope = lat - hp.rope.n_rot;
                        if fold {
                            self.rope_bwd_h(
                                r,
                                ffa,
                                pq.qb.wrapping_add(g0 * qn),
                                self.pf_ptrs().xh.at((g0 - s0) * qn * 2),
                                lat,
                                nh * (g1 - g0),
                                nope,
                                p0 + g0,
                                nh,
                            )?;
                        } else if agb {
                            self.rope_b(
                                r,
                                ffa,
                                pq.qb.wrapping_add(g0 * qn),
                                lat,
                                nh * (g1 - g0),
                                nope,
                                p0 + g0,
                                nh,
                                false,
                            )?;
                        }
                        for b in (g0..g1).filter(|_| !agb) {
                            let q = pq.qb.wrapping_add(b * qn);
                            self.rope(
                                r,
                                ffa.wrapping_add((b - g0) * qn),
                                q,
                                lat,
                                nh,
                                nope,
                                p0 + b,
                                false,
                            )?;
                        }
                        self.ac_mark(Some(6))?;
                    }
                }
                mark!(4);
                let po = PfP {
                    ao: pp.ao.wrapping_add(s0 * n),
                    ..pp
                };
                self.pf_attn_out(il, s1 - s0, &po, fold)?;
                mark!(5);
            }
            let l = &self.layers[il];
            if hc1 {
                for b in 0..bn {
                    let am = mixp(b, 0);
                    self.hc_post_p(pp.ao.wrapping_add(b * n), a_(b), am[2], am[3], b_(b))?;
                    self.hc_mixes_p(b_(b), &l.hc_ffn, mixp(b, 1))?;
                    self.hc_pre(b_(b), am[1], hpre(b))?;
                }
            } else {
                // pp.a is free between this post (its last reader) and the FFN post (its writer)
                self.pf_hc_post(pp.ao, pp.a, hmix + hc, pp.bb, bn, pp.mix, mx)?;
                self.pf_hc_mixes(pp.bb, &l.hc_ffn, pp.a, pp.mix.wrapping_add(mx), bn)?;
                self.pf_hc_pre(pp.bb, hmix, pp.hpre, bn, pp.mix, mx)?;
            }
            self.rms_rows(pp.hpre, &l.ffn_norm, pp.xn, bn, n)?;
            mark!(6);
            if env_on("TALUS_DS_PF_FFN") {
                for b in 0..bn {
                    d2d_async(self.xn.p, pp.xn.wrapping_add(b * n).cast(), n * 4, self.s)?;
                    self.ffn(il)?;
                    d2d_async(pp.fo.wrapping_add(b * n).cast(), self.fo.p, n * 4, self.s)?;
                }
            } else {
                self.pf_ffn(il, bn, &pp)?;
            }
            acc_l[il] += mark!(7);
            if hc1 {
                for b in 0..bn {
                    let fm = mixp(b, 1);
                    self.hc_post_p(pp.fo.wrapping_add(b * n), b_(b), fm[2], fm[3], a_(b))?;
                }
            } else {
                self.pf_hc_post(pp.fo, pp.bb, mx + hmix + hc, pp.a, bn, pp.mix, mx)?;
            }
            mark!(8);
        }
        sync(self.s)?;
        if let Some((pa, pl)) = self.pf.as_mut().and_then(|p| p.prof.as_mut()) {
            pa.iter_mut().zip(acc).for_each(|(a, b)| *a += b);
            pl.iter_mut().zip(&acc_l).for_each(|(a, b)| *a += b);
        }
        if let Some(st) = io {
            let pf = self.pf_ptrs();
            let na = bn * hc * n;
            d2h(st.as_mut_ptr().cast(), pf.a.p, na * 4)?;
            d2h(st[na..].as_mut_ptr().cast(), pf.mix.p, bn * 2 * mx * 4)?;
        } else if self.head.is_some() {
            self.remote_prefill(toks, p_start)?;
        }
        self.hist.extend_from_slice(toks);
        self.pos += bn_all;
        self.cell_pos = cp;
        Ok(())
    }

    /// Head: chunk boundary state device -> host (`st` sized by `pf_state_len`), or host -> device (`back`).
    pub(super) fn pf_state_xfer(&self, bn: usize, st: &mut [f32], back: bool) -> Result<()> {
        let pf = self.pf_ptrs();
        let na = bn * self.hp.hc_mult * self.hp.n_embd;
        let nm = bn * 2 * pf.mx;
        if back {
            h2d(pf.a.p, st.as_ptr().cast(), na * 4)?;
            h2d(pf.mix.p, st[na..].as_ptr().cast(), nm * 4)
        } else {
            sync(self.s)?;
            d2h(st.as_mut_ptr().cast(), pf.a.p, na * 4)?;
            d2h(st[na..].as_mut_ptr().cast(), pf.mix.p, nm * 4)
        }
    }

    /// Worker: give the read-ahead ring's pinned slots back (the head's `prefill` does this after its last chunk).
    pub(super) fn pf_ring_drop(&mut self) {
        if self.ra_floor.is_some() {
            if let Some(pf) = self.pf.as_mut() {
                pf.ra = None;
            }
        }
    }

    /// hc_mixes over bn token rows of x ([hc][n] each); per-row mix blocks at mix + t * 2 mx; xn: bn hc n scratch.
    fn pf_hc_mixes(
        &self,
        x: *const f32,
        w: &[Dev; 3],
        xn: *mut f32,
        mix: *mut f32,
        bn: usize,
    ) -> Result<()> {
        let hp = &self.hp;
        let (n, hc, mx) = (hp.n_embd, hp.hc_mult, self.pf_ptrs().mx);
        // SAFETY: x / xn bn hc n floats; mix bn blocks of 2 mx floats; fn [mix][hc n], base [mix], scale [3].
        ck(
            unsafe {
                (self.lib.ds.hc_mixes_rows)(
                    x,
                    hc * n,
                    w[0].f(),
                    w[2].f(),
                    w[1].f(),
                    hc as c_int,
                    n as c_int,
                    hp.rms_eps,
                    hp.hc_eps,
                    hp.hc_iters as c_int,
                    xn,
                    mix,
                    2 * mx,
                    bn as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_mixes_rows",
        )
    }
    /// y [bn][n] = hc_pre of x rows with w = mix + t * 2 mx + w_off
    fn pf_hc_pre(
        &self,
        x: *const f32,
        w_off: usize,
        y: *mut f32,
        bn: usize,
        mix: *const f32,
        mx: usize,
    ) -> Result<()> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        // SAFETY: as pf_hc_mixes; y bn n floats.
        ck(
            unsafe {
                (self.lib.ds.hc_pre_rows)(
                    x,
                    hc * n,
                    mix,
                    2 * mx,
                    w_off as c_int,
                    y,
                    hc as c_int,
                    n as c_int,
                    bn as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_pre_rows",
        )
    }
    /// y [bn][hc][n] = hc_post of x [bn][n] and res rows with post = mix + t * 2 mx + p_off, comb = post + hc
    #[allow(clippy::too_many_arguments)]
    fn pf_hc_post(
        &self,
        x: *const f32,
        res: *const f32,
        p_off: usize,
        y: *mut f32,
        bn: usize,
        mix: *const f32,
        mx: usize,
    ) -> Result<()> {
        let (n, hc) = (self.hp.n_embd, self.hp.hc_mult);
        // SAFETY: y does not alias res (ping-pong a / bb).
        ck(
            unsafe {
                (self.lib.ds.hc_post_rows)(
                    x,
                    n,
                    res,
                    mix,
                    2 * mx,
                    p_off as c_int,
                    y,
                    hc as c_int,
                    n as c_int,
                    bn as c_int,
                    self.s as _,
                )
            },
            "talus_ds_hc_post_rows",
        )
    }

    /// Engram of up to EB tokens at positions p0.. (decode's `engram_at`, batched): the same hashed rows, one row read,
    /// the kv projection over the batch (pf_dense), one gate call; x = their hc rows in pf.a.
    #[allow(clippy::too_many_arguments)]
    /// The rows of an Engram sub-batch (tokens `toks` at p0, `prev` before them) of layer il, read synchronously.
    fn pf_engram_read(
        &mut self,
        il: usize,
        toks: &[u32],
        prev: &[u32],
        p0: usize,
    ) -> Result<Vec<u8>> {
        let eg = &self.hp.engram;
        let e = self.layers[il].engram.as_ref().unwrap().e;
        let nprev = eg.ngram_size.saturating_sub(1).min(prev.len());
        let flat = engram::hash(eg, e, toks, &prev[prev.len() - nprev..], p0, &[]).concat();
        let rd = self.engram_reader.as_mut().unwrap();
        let mut buf = vec![0u8; flat.len() * rd.map.row_bytes as usize];
        rd.read_rows(&flat, &mut buf)
            .map_err(|e| bad(format!("engram rows: {e}")))?;
        Ok(buf)
    }

    /// Speed switch TALUS_DS_PF_EG_T=T (default 16, 0 = off): one thread reads the Engram rows of the whole stage
    /// (every Engram layer, EB-token sub-batches in the order `prefill_stage` uses them) with T parallel preads and
    /// hands them over a bounded channel, so the reads overlap the GPU work. Same bytes as `pf_engram_read`.
    fn pf_engram_prefetch(
        &self,
        toks: &[u32],
        ctx_toks: &[u32],
        p0: usize,
    ) -> Option<std::sync::mpsc::Receiver<std::io::Result<Vec<u8>>>> {
        let th = env_num("TALUS_DS_PF_EG_T").unwrap_or(16);
        let rd = self.engram_reader.as_ref()?;
        if th == 0 {
            return None;
        }
        let eg = &self.hp.engram;
        let mut jobs: Vec<Vec<u32>> = Vec::new();
        for il in self.layers.range() {
            let Some(ew) = &self.layers[il].engram else {
                continue;
            };
            for b0 in (0..toks.len()).step_by(EB) {
                let b1 = (b0 + EB).min(toks.len());
                let prev: Vec<u32> = ctx_toks.iter().chain(toks[..b0].iter()).copied().collect();
                let nprev = eg.ngram_size.saturating_sub(1).min(prev.len());
                jobs.push(
                    engram::hash(
                        eg,
                        ew.e,
                        &toks[b0..b1],
                        &prev[prev.len() - nprev..],
                        p0 + b0,
                        &[],
                    )
                    .concat(),
                );
            }
        }
        if jobs.is_empty() {
            return None;
        }
        let pr = rd.par();
        let rb = pr.map.row_bytes as usize;
        let (tx, rx) = std::sync::mpsc::sync_channel(8);
        std::thread::spawn(move || {
            for flat in jobs {
                let mut b = vec![0u8; flat.len() * rb];
                let r = pr.read_rows(&flat, &mut b, th).map(|_| b);
                let stop = r.is_err();
                if tx.send(r).is_err() || stop {
                    return;
                }
            }
        });
        Some(rx)
    }

    /// Engram of a bn-token sub-batch from its rows `buf` ([bn][rows_per_token][row_bytes]) into x [bn][hc][n].
    fn pf_engram(&mut self, il: usize, bn: usize, buf: &[u8], x: *mut f32, pp: &PfP) -> Result<()> {
        let (hc, n) = (self.hp.hc_mult, self.hp.n_embd);
        let nr = self.hp.engram.rows_per_token();
        let hd = self.hp.engram.head_dim;
        let rb = self.engram_reader.as_ref().unwrap().map.row_bytes as usize;
        if buf.len() != bn * nr * rb {
            return Err(bad(format!(
                "prefill engram: {} row bytes for {bn} tokens",
                buf.len()
            )));
        }
        let pf = self.pf.as_mut().unwrap();
        if pf.eg.is_none() {
            let ids: Vec<i32> = (0..(EB * nr) as i32).collect();
            let d = Dev::new(ids.len() * 4)?;
            h2d(d.p, ids.as_ptr().cast(), ids.len() * 4)?;
            pf.eg = Some([
                Dev::new(EB * nr * rb)?,
                Dev::new(EB * nr * hd * 4)?,
                Dev::new((3 * EB * hc * n + EB * hc) * 4)?,
                d,
            ]);
        }
        let [erow, erows, escr, eids] = pf.eg.as_ref().unwrap();
        let (erow, erows, escr, eids) = (erow.p, erows.f(), escr.f(), eids.i());
        // the previous sub-batch's row expansion may still read erow
        sync(self.s)?;
        h2d(erow, buf.as_ptr().cast(), buf.len())?;
        // SAFETY: table = the bn * nr staged rows (ids 0..), out [bn nr][head_dim].
        ck(
            unsafe {
                (self.lib.ds.engram_rows)(
                    erow,
                    eids,
                    (bn * nr) as c_int,
                    hd as c_int,
                    erows,
                    self.s as _,
                )
            },
            "talus_ds_engram_rows",
        )?;
        let ew = self.layers[il].engram.as_ref().unwrap();
        let kv_ld = (hc + 1) * n;
        if self.hp.n_expert_used < hc + 1 {
            return Err(bad(
                "prefill engram: n_expert_used < hc + 1 (kv rows do not fit pp.yd)".into(),
            ));
        }
        // pp.yd ([b k][n] floats) holds bn x kv_ld here: it is free until the routed down product
        self.pf_dense(&ew.kv, erows, nr * hd, bn, pp.yd, kv_ld)?;
        // SAFETY: x [bn][hc][n] in place, kv [bn][kv_ld], gate [n][hc], scratch 3 bn hc n + bn hc floats.
        ck(
            unsafe {
                (self.lib.ds.engram_gate)(
                    x,
                    pp.yd,
                    kv_ld as c_int,
                    ew.gate.f(),
                    bn as c_int,
                    hc as c_int,
                    n as c_int,
                    self.hp.rms_eps,
                    escr,
                    std::ptr::null_mut(),
                    self.s as _,
                )
            },
            "talus_ds_engram_gate",
        )
    }

    /// Speed switch TALUS_DS_PF_BFB (default on, 0 = off): the attention core's BF16 projections of the whole
    /// chunk (compressor kv / gate of xn, indexer q_b of qr and weights of xn) in one `bf16_mm` each, bitwise the
    /// per-token bf16_mv, into the FFN scratch (free until the FFN): (kv [bn][lat], gate [bn][lat], iqr, iw).
    /// None (per-token path) when off, or the layer has no compressor or indexer, or the rows do not fit.
    #[allow(clippy::type_complexity)]
    /// TALUS_DS_PF_TRIM at the first decoder layer: its compressor over rows 0..k0 (positions p0..), which skip the
    /// attention and the FFN.
    fn pf_trim_comp(&self, il: usize, p0: usize, k0: usize, pp: &PfP) -> Result<()> {
        let hp = &self.hp;
        let (n, lat, ih, id) = (hp.n_embd, hp.head_dim, hp.idx_heads, hp.idx_dim);
        let mx = self.pf_ptrs().mx;
        let l = &self.layers[il];
        self.pf_hc_mixes(pp.a, &l.hc_attn, pp.bb, pp.mix, k0)?;
        self.pf_hc_pre(pp.a, mx + hp.hc_mix(), pp.hpre, k0, pp.mix, mx)?;
        self.rms_rows(pp.hpre, &l.attn_norm, pp.xn, k0, n)?;
        let pre = self.pf_bf_batch(il, k0, pp)?;
        for b in 0..k0 {
            let pr = pre.map(|(ck, cg, iqr, iw)| PreRows {
                ck: ck.wrapping_add(b * lat),
                cg: cg.wrapping_add(b * lat),
                iqr: iqr.wrapping_add(b * ih * id),
                iw: iw.wrapping_add(b * ih),
            });
            self.comp_step(il, p0 + b, pp.xn.wrapping_add(b * n), pr, None)?;
        }
        Ok(())
    }

    fn pf_bf_batch(
        &self,
        il: usize,
        bn: usize,
        pp: &PfP,
    ) -> Result<Option<(*mut f32, *mut f32, *mut f32, *mut f32)>> {
        let hp = &self.hp;
        let l = &self.layers[il];
        if env_num("TALUS_DS_PF_BFB") == Some(0) || (l.comp.is_none() && l.idx.is_none()) {
            return Ok(None);
        }
        let (n, lat, ih, id) = (hp.n_embd, hp.head_dim, hp.idx_heads, hp.idx_dim);
        let cap = hp.n_expert_used * hp.n_ff_exp;
        if 2 * lat > cap || ih * id > cap || ih > cap {
            return Ok(None);
        }
        let (kr, iqr, iw) = (pp.yg, pp.yu, pp.hh);
        let cg = kr.wrapping_add(bn * lat);
        let mm = |w: &Dev, x: *const f32, ldx: usize, y: *mut f32, nin: usize, nout: usize| {
            // SAFETY: w [nout][nin] bf16, x bn rows at ldx, y bn rows of nout (inside the FFN scratch, see cap).
            ck(
                unsafe {
                    (self.lib.ds.bf16_mm)(
                        w.p,
                        x,
                        ldx as i64,
                        y,
                        nout as i64,
                        nin as c_int,
                        nout as c_int,
                        bn as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_bf16_mm",
            )
        };
        if let Some(c) = &l.comp {
            mm(&c.kv, pp.xn, n, kr, n, lat)?;
            if let Some(g) = &c.gate {
                mm(g, pp.xn, n, cg, n, lat)?;
            }
        }
        if let Some(x) = &l.idx {
            mm(&x.q_b, pp.qr, hp.q_lora, iqr, hp.q_lora, ih * id)?;
            mm(&x.proj, pp.xn, n, iw, n, ih)?;
        }
        Ok(Some((kr, cg, iqr, iw)))
    }

    /// TALUS_DS_PF_COMPB: the compressor steps of chunk rows g0..g1 (positions p0 + b) from the chunk's precomputed
    /// kv / gate rows (ck, cg [bn][lat]), one launch per step for all the blocks that start inside the chunk and end in
    /// the group (pool, norm, rope, cache write, index key), bitwise the per-token `comp_step`. Tokens whose block
    /// started before p0 take `comp_step`; the group's trailing tokens (block ends later) go to the ring in one copy.
    #[allow(clippy::too_many_arguments)]
    fn comp_group_b(
        &self,
        il: usize,
        p0: usize,
        g0: usize,
        g1: usize,
        pp: &PfP,
        ck_: *mut f32,
        cg: *mut f32,
    ) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let c = l.comp.as_ref().unwrap();
        let (lat, nrot, id, n) = (hp.head_dim, hp.rope.n_rot, hp.idx_dim, hp.n_embd);
        let (nope, cs, rr, r) = (lat - nrot, lat + id, c.ratio, l.ratio);
        let gated = c.gate.is_some();
        let end = |b: usize| b + rr - 1 - (p0 + b) % rr;
        let mut b = g0;
        while b < g1 && end(b) + 1 < rr {
            let pr = PreRows {
                ck: ck_.wrapping_add(b * lat),
                cg: cg.wrapping_add(b * lat),
                iqr: std::ptr::null(),
                iw: std::ptr::null(),
            };
            self.comp_step(il, p0 + b, pp.xn.wrapping_add(b * n), Some(pr), None)?;
            b += 1;
        }
        if b >= g1 {
            return Ok(());
        }
        let e0 = end(b);
        let nb_all = if e0 < g1 { (g1 - 1 - e0) / rr + 1 } else { 0 };
        let mut k0 = 0;
        while k0 < nb_all {
            let nb = (nb_all - k0).min(COMPB_ROWS);
            let e = e0 + k0 * rr;
            let slot = (p0 + e) / rr;
            if slot + nb > c.c_rows {
                return Err(bad(format!(
                    "position {} past max_ctx",
                    p0 + e + (nb - 1) * rr
                )));
            }
            let src = e + 1 - rr;
            let gate = if gated {
                cg.wrapping_add(src * lat) as *const f32
            } else {
                std::ptr::null()
            };
            // SAFETY: nb blocks of rr rows [lat] at stride rr * lat inside the chunk's ck / cg rows; out nb rows of cp.
            ck(
                unsafe {
                    (self.lib.ds.comp_pool_b)(
                        ck_.wrapping_add(src * lat),
                        gate,
                        self.cp.f(),
                        lat as c_int,
                        rr as c_int,
                        lat as c_int,
                        nb as c_int,
                        (rr * lat) as i64,
                        lat as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_comp_pool_b",
            )?;
            let wpos = p0 + e + 1 - rr;
            self.rms_rows(self.cp.f(), &c.norm, self.cl.f(), nb, lat)?;
            self.rope_bp(
                r,
                self.cl.f(),
                self.cr.f(),
                lat,
                nb,
                nope,
                wpos,
                1,
                rr,
                true,
            )?;
            self.f2h_2d(self.cr.f(), lat, c.c.at(slot * cs * 2), cs, nb, lat)?;
            // SAFETY: idx_k [id][lat] bf16, nb rows of cl -> ikr (both inside the COMPB_ROWS scratch).
            ck(
                unsafe {
                    (self.lib.ds.bf16_mm)(
                        c.idx_k.p,
                        self.cl.f(),
                        lat as i64,
                        self.ikr.f(),
                        id as i64,
                        lat as c_int,
                        id as c_int,
                        nb as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_bf16_mm",
            )?;
            self.rms_rows(self.ikr.f(), &c.idx_k_norm, self.ikn.f(), nb, id)?;
            self.rope_bp(
                r,
                self.ikn.f(),
                self.ikr2.f(),
                id,
                nb,
                id - nrot,
                wpos,
                1,
                rr,
                true,
            )?;
            self.f2h_2d(self.ikr2.f(), id, c.c.at((slot * cs + lat) * 2), cs, nb, id)?;
            k0 += nb;
        }
        let tb = if nb_all > 0 {
            e0 + (nb_all - 1) * rr + 1
        } else {
            b
        };
        if tb < g1 {
            let (row, m) = ((p0 + tb) % rr, (g1 - tb) * lat * 4);
            d2d_async(
                c.ring_k.at(row * lat * 4),
                ck_.wrapping_add(tb * lat).cast(),
                m,
                self.s,
            )?;
            if gated {
                d2d_async(
                    c.ring_g.at(row * lat * 4),
                    cg.wrapping_add(tb * lat).cast(),
                    m,
                    self.s,
                )?;
            }
        }
        Ok(())
    }

    fn f2h_2d(
        &self,
        x: *const f32,
        ldx: usize,
        y: *mut c_void,
        ldy: usize,
        rows: usize,
        n: usize,
    ) -> Result<()> {
        // SAFETY: rows rows of n floats at ldx -> halves at ldy.
        ck(
            unsafe {
                (self.lib.ds.f2h_2d)(
                    x,
                    ldx as c_int,
                    y,
                    ldy as c_int,
                    rows as c_int,
                    n as c_int,
                    self.s as _,
                )
            },
            "talus_ds_f2h_2d",
        )
    }

    /// TALUS_DS_PF_AGB: the attention core of chunk rows g0..g1 (one FAB group, positions p0 + b) up to the batched FA,
    /// one launch per step for the group: q rope into the FAB q rows, kv norm + rope into the raw ring, the compressor
    /// step per token, then indexer scores, top-k and the row gather. Returns each token's KV count for the FA.
    #[allow(clippy::type_complexity)]
    fn attn_group_b(
        &self,
        il: usize,
        p0: usize,
        g0: usize,
        g1: usize,
        pp: &PfP,
        pre: Option<(*mut f32, *mut f32, *mut f32, *mut f32)>,
    ) -> Result<Vec<c_int>> {
        let hp = &self.hp;
        let pf = self.pf_ptrs();
        let fab = pf.fab.as_ref().unwrap();
        let (kv_cells, ncmax) = (pf.kv_cells, pf.ncmax);
        let l = &self.layers[il];
        let (lat, nh, nrot, n) = (hp.head_dim, hp.n_head, hp.rope.n_rot, hp.n_embd);
        let (ih, id, topk) = (hp.idx_heads, hp.idx_dim, hp.idx_topk);
        let (nope, qn, cs) = (lat - nrot, nh * lat, lat + hp.idx_dim);
        let r = l.ratio;
        let gn = g1 - g0;
        let t0 = p0 + g0;
        self.rope_b(
            r,
            pp.qb.wrapping_add(g0 * qn),
            fab.q.f(),
            lat,
            nh * gn,
            nope,
            t0,
            nh,
            true,
        )?;
        let kvs = fab.kvs.f();
        self.rms_rows(pp.kvr.wrapping_add(g0 * lat), &l.kv_norm, kvs, gn, lat)?;
        self.rope_b(r, kvs, kvs, lat, gn, nope, t0, 1, true)?;
        // raw ring rows t0 % NRAW.. (split at the ring end)
        let row0 = t0 % NRAW;
        let n1 = gn.min(NRAW - row0);
        self.f16(kvs, l.kc.at(row0 * lat * 2), n1 * lat)?;
        if n1 < gn {
            self.f16(kvs.wrapping_add(n1 * lat), l.kc.p, (gn - n1) * lat)?;
        }
        self.ac_mark(Some(0))?;
        let need = || {
            pre.ok_or_else(|| {
                bad(format!(
                    "layer {il}: batched attention without precomputed rows"
                ))
            })
        };
        if l.comp.is_some() && comp_b() {
            let (ck_, cg, _, _) = need()?;
            self.comp_group_b(il, p0, g0, g1, pp, ck_, cg)?;
        } else if l.comp.is_some() {
            let (ck_, cg, iqr, iw) = need()?;
            for b in g0..g1 {
                let pr = PreRows {
                    ck: ck_.wrapping_add(b * lat),
                    cg: cg.wrapping_add(b * lat),
                    iqr: iqr.wrapping_add(b * ih * id),
                    iw: iw.wrapping_add(b * ih),
                };
                self.comp_step(il, p0 + b, pp.xn.wrapping_add(b * n), Some(pr), None)?;
            }
        }
        self.ac_mark(Some(1))?;
        let nraw = NRAW;
        let vis: Vec<_> = (g0..g1).map(|b| self.vis(r, p0 + b)).collect();
        if r == 0 || vis.iter().all(|v| v.nc == 0) {
            return Ok(vec![nraw as c_int; gn]);
        }
        let csrc = self.layers[hp.kv_source_of(il).unwrap()]
            .comp
            .as_ref()
            .unwrap();
        let ks: Vec<c_int> = vis.iter().map(|v| v.ks as c_int).collect();
        if let Some(x) = &l.idx {
            let (_, _, iqr, iw) = need()?;
            let qi = iqr.wrapping_add(g0 * ih * id);
            self.rope_b(r, qi, qi, id, ih * gn, id - nrot, t0, ih, true)?;
            let nc: Vec<c_int> = vis.iter().map(|v| v.nc as c_int).collect();
            let moff: Vec<c_int> = vis.iter().map(|v| (ncmax - v.nv) as c_int).collect();
            let wscale = 1.0 / ((id * ih) as f32).sqrt();
            // SAFETY: gn tokens: q rows [ih id], w rows [ih], C rows [nc][cs] f16 (keys at +lat), mask from cmaster
            // [2 ncmax] at moff, scores [ncs] per token; nc / moff are copied into the kernel arguments.
            ck(
                unsafe {
                    (self.lib.ds.lidx_b)(
                        qi,
                        (ih * id) as i64,
                        csrc.c.at(lat * 2),
                        cs as c_int,
                        iw.wrapping_add(g0 * ih),
                        ih as i64,
                        wscale,
                        pp.cmaster,
                        moff.as_ptr(),
                        fab.sc.f(),
                        fab.ncs as i64,
                        ih as c_int,
                        nc.as_ptr(),
                        gn as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_lidx_b",
            )?;
            self.ac_mark(Some(2))?;
            // SAFETY: scores [gn][ncs] -> ids at sel + b topk.
            ck(
                unsafe {
                    (self.lib.ds.topk_b)(
                        fab.sc.f(),
                        fab.ncs as i64,
                        x.sel.i().add(g0 * topk),
                        topk as i64,
                        nc.as_ptr(),
                        ks.as_ptr(),
                        gn as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_topk_b",
            )?;
            self.ac_mark(Some(3))?;
        }
        let sel = self.layers[hp.idx_source_of(il).unwrap()]
            .idx
            .as_ref()
            .unwrap();
        let nv: Vec<c_int> = vis.iter().map(|v| v.nv as c_int).collect();
        // SAFETY: gn tokens' ks rows of C into the FAB rows [topk][lat], their masks after the raw cells.
        ck(
            unsafe {
                (self.lib.ds.gather_sel_b)(
                    csrc.c.p,
                    cs as c_int,
                    sel.sel.i().add(g0 * topk),
                    topk as i64,
                    fab.ksel.p,
                    (topk * lat) as i64,
                    pp.mask.cast::<u8>().add((g0 * kv_cells + nraw) * 2).cast(),
                    kv_cells as i64,
                    ks.as_ptr(),
                    nv.as_ptr(),
                    gn as c_int,
                    self.s as _,
                )
            },
            "talus_ds_gather_sel_b",
        )?;
        self.ac_mark(Some(4))?;
        Ok(ks.iter().map(|&k| nraw as c_int + k).collect())
    }

    /// `fold`: xh holds pp.qb's rows in FP16 at the same stride (TALUS_DS_PF_ROPE_H), so the groups read it in place.
    fn pf_attn_out(&self, il: usize, bn: usize, pp: &PfP, fold: bool) -> Result<()> {
        let hp = &self.hp;
        let l = &self.layers[il];
        let (lat, nh, n) = (hp.head_dim, hp.n_head, hp.n_embd);
        let g_n = hp.o_groups;
        let gin = nh * lat / g_n;
        let wo_ld = g_n * hp.o_lora;
        let d = &l.out_a;
        // SAFETY: plain query.
        let grp = d.mmq
            && !env_on("TALUS_DS_PF_GEMV")
            && gin % 256 == 0
            && unsafe { (self.lib.ds.mmq_fits)(d.ty, hp.o_lora as i64) };
        if !grp {
            for b in 0..bn {
                self.attn_out_p(
                    il,
                    0,
                    None,
                    pp.qb.wrapping_add(b * nh * lat),
                    pp.wo.wrapping_add(b * wo_ld),
                    pp.ao.wrapping_add(b * n),
                )?;
            }
            return Ok(());
        }
        let mut fold = fold;
        for g in 0..g_n {
            let f16 = fold
                && self.dense_f16_h(
                    d.ty,
                    d.w.at(g * hp.o_lora * d.row_bytes),
                    pp.qb.wrapping_add(g * gin),
                    nh * lat,
                    pp.wo.wrapping_add(g * hp.o_lora),
                    wo_ld,
                    bn,
                    hp.o_lora,
                    gin,
                    self.pf_ptrs().xh.at(g * gin * 2),
                    16,
                )?;
            // declined in place (e.g. < 64 rows): the plain conversion below overwrites xh, so no later group reads it
            fold &= f16;
            let f16 = f16
                || self.dense_f16(
                    d.ty,
                    d.w.at(g * hp.o_lora * d.row_bytes),
                    pp.qb.wrapping_add(g * gin),
                    nh * lat,
                    pp.wo.wrapping_add(g * hp.o_lora),
                    wo_ld,
                    bn,
                    hp.o_lora,
                    gin,
                    false,
                )?;
            if f16 {
                continue;
            }
            self.mmq_q(
                pp.qb.wrapping_add(g * gin),
                std::ptr::null(),
                pp.xq,
                d.ty,
                gin,
                nh * lat,
                bn,
            )?;
            self.mmq_mm(
                d.ty,
                d.w.at(g * hp.o_lora * d.row_bytes),
                pp.xq,
                pp.wo.wrapping_add(g * hp.o_lora),
                bn,
                hp.o_lora,
                gin,
                wo_ld,
            )?;
        }
        self.pf_dense(&l.out_b, pp.wo, wo_ld, bn, pp.ao, n)
    }

    /// TALUS_DS_PF_OVL: queue every group of every staged layer's three expert tensors for this chunk (in the order
    /// `pf_moe` consumes them; groups no row routes to are read and dropped).
    /// Read-ahead of the staged layers below `upto`.
    fn ra_submit(&mut self, upto: usize) -> Result<()> {
        let n = self.pf_ovl;
        if n == 0 || env_on("TALUS_DS_PF_FFN") {
            return Ok(());
        }
        let staged: Vec<usize> = self
            .layers
            .range()
            .filter(|&il| il < upto && matches!(self.layers[il].exp, Experts::Staged { .. }))
            .collect();
        if staged.is_empty() {
            return Ok(());
        }
        let files = self
            .files
            .iter()
            .map(|f| f.try_clone())
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(|e| bad(format!("prefill read-ahead: {e}")))?;
        let ne = self.hp.n_expert;
        let pf = self.pf.as_mut().unwrap();
        if pf.ra.is_none() {
            let avail = super::meminfo_avail();
            let n = ra_slots(n, ring_floor(self.ra_floor, step_margin()), avail);
            eprintln!(
                "ds41 prefill: expert read-ahead, {} slots of {} MiB (MemAvailable {:.2} GiB)",
                n,
                STAGE >> 20,
                avail.unwrap_or(0) as f64 / (1u64 << 30) as f64
            );
            // TALUS_DS_PF_OVL_T=k: parallel preads per read-ahead job (default 8; output does not depend on it)
            let th = env_num("TALUS_DS_PF_OVL_T").map_or(8, |v| v.clamp(1, 64));
            pf.ra = Some(crate::readahead::ReadAhead::new(files, n, STAGE, th)?);
        }
        let ra = pf.ra.as_ref().unwrap();
        // a chunk that failed mid-stream leaves jobs behind
        ra.reset();
        pf.ra_jobs.clear();
        for il in staged {
            let l = &self.layers[il];
            for j in 0..3 {
                let loc = &l.locs[j];
                let eb = loc.expert_bytes() as usize;
                let g = (STAGE / eb).max(1);
                let mut e0 = 0;
                while e0 < ne {
                    let e1 = (e0 + g).min(ne);
                    let id = ra.submit(vec![crate::readahead::Seg {
                        file: loc.shard,
                        off: loc.file_off + (e0 * eb) as u64,
                        len: (e1 - e0) * eb,
                    }])?;
                    pf.ra_jobs.push_back((il, j, e0, e1, id));
                    e0 = e1;
                }
            }
        }
        Ok(())
    }

    fn pf_ffn(&mut self, il: usize, bn: usize, pp: &PfP) -> Result<()> {
        let hp = self.hp.clone();
        let (n, ff, k, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert_used, hp.n_expert);
        let s = self.s;
        let f0 = PF_FFN0
            + if matches!(
                self.layers[il].exp,
                Experts::Staged { .. } | Experts::Hybrid { .. }
            ) {
                PF_FFN_N
            } else {
                0
            };
        self.ac_mark(None)?;
        {
            let l = &self.layers[il];
            // SAFETY: router F32 [ne][n]; x [bn][n]; outputs [bn][ne] / [bn][k].
            ck(
                unsafe {
                    (self.lib.ds.router)(
                        l.router.f(),
                        l.router_bias.f(),
                        pp.xn,
                        n as c_int,
                        ne as c_int,
                        bn as c_int,
                        n as c_int,
                        k as c_int,
                        hp.w_scale,
                        pp.lg,
                        pp.ids,
                        pp.wt,
                        s as _,
                    )
                },
                "talus_ds_router",
            )?;
        }
        // counting sort of the (t, s) pairs by expert, stable in (t, s); TALUS_DS_FFN_V bit 2: on the GPU (only the
        // bounds come back)
        let nr = bn * k;
        // SAFETY: no arguments.
        let fv = unsafe { (self.lib.ds.ffn_v)() };
        let mut bounds = vec![0i32; ne + 1];
        if fv & 2 != 0 {
            // SAFETY: ids [nr] (router output), bounds [ne + 2], ent / smap [nr], sortw ceil(nr / 256) ne.
            ck(
                unsafe {
                    (self.lib.ds.moe_sort)(
                        pp.ids,
                        nr as c_int,
                        ne as c_int,
                        pp.bounds,
                        pp.ent,
                        pp.smap,
                        pp.sortw,
                        s as _,
                    )
                },
                "talus_ds_moe_sort",
            )?;
            let mut b2 = vec![0i32; ne + 2];
            sync(s)?;
            d2h(b2.as_mut_ptr().cast(), pp.bounds.cast(), (ne + 2) * 4)?;
            if b2[ne + 1] != 0 {
                return Err(bad(format!(
                    "prefill: router id outside [0, {ne}) at layer {il}"
                )));
            }
            bounds.copy_from_slice(&b2[..ne + 1]);
        } else {
            let mut ids = vec![0i32; nr];
            sync(s)?;
            d2h(ids.as_mut_ptr().cast(), pp.ids.cast(), nr * 4)?;
            for &e in &ids {
                if e < 0 || e as usize >= ne {
                    return Err(bad(format!("prefill: router id {e} at layer {il}")));
                }
                bounds[e as usize + 1] += 1;
            }
            for e in 0..ne {
                bounds[e + 1] += bounds[e];
            }
            let mut cur = bounds.clone();
            let mut ent = vec![0i32; nr];
            let mut smap = vec![0i32; nr];
            for (ts, &e) in ids.iter().enumerate() {
                let r = cur[e as usize] as usize;
                cur[e as usize] += 1;
                ent[r] = ts as i32;
                smap[ts] = r as i32;
            }
            h2d(pp.bounds.cast(), bounds.as_ptr().cast(), bounds.len() * 4)?;
            h2d(pp.ent.cast(), ent.as_ptr().cast(), nr * 4)?;
            h2d(pp.smap.cast(), smap.as_ptr().cast(), nr * 4)?;
        }
        if self.picks.is_some() {
            self.count_picks(
                0,
                il,
                (0..ne).map(|e| (e as i32, (bounds[e + 1] - bounds[e]) as u64)),
            )?;
        }
        let (ty_gu, ty_up, ty_d, eb_gu, eb_up, eb_d, clamp, clamp_sh) = {
            let l = &self.layers[il];
            (
                l.ty_gu, l.ty_up, l.ty_d, l.eb_gu, l.eb_up, l.eb_d, l.clamp, l.clamp_sh,
            )
        };
        let srcs = match &self.layers[il].exp {
            Experts::Resident { gate, up, down } => {
                let one = |d: &DevExperts| match d.layout {
                    ExpLayout::Plain => Src::Dev(d.ptr as *const c_void),
                    ExpLayout::R4 => Src::R4(d.ptr as *const c_void),
                };
                [one(gate), one(up), one(down)]
            }
            Experts::Staged { .. } => [Src::File(0), Src::File(1), Src::File(2)],
            Experts::Hybrid { dev, .. } => {
                let one = |j: usize| {
                    Src::Hyb(
                        dev[j].ptr as *const c_void,
                        dev[j].layout == ExpLayout::R4,
                        j,
                    )
                };
                [one(0), one(1), one(2)]
            }
        };
        // TALUS_DS_MOE_F16: the FP16 products read the FP32 rows (no q8_1 copy unless MMQ runs too)
        let chk = moe_f16_check();
        let (v_gu, v_d) = (moe_f16(ty_gu, ff, n), moe_f16(ty_d, n, ff));
        let (f_gu, f_d) = (v_gu.is_some(), v_d.is_some());
        // variant 1 gate/up: FP16 copy of xn [bn][n] in xq_d (q8_1 rows for the down, written only after gate/up)
        // SAFETY: plain query (xq_d holds at least this for the chunk's bn <= b rows).
        let qd = unsafe { (self.lib.ds.mmq_q8_bytes)((bn * k) as i64, ff as i64) };
        let x16 = v_gu == Some(1) && qd >= bn * n * 2;
        if x16 {
            // SAFETY: xn [bn][n] FP32 -> xq_d (sized above) as FP16.
            ck(
                unsafe { (self.lib.ds.f32_to_f16)(pp.xn, pp.xq_d, (bn * n) as c_int, s as _) },
                "talus_ds_f32_to_f16",
            )?;
        }
        let xf_gu = v_gu.map(|v| {
            let x = if x16 {
                pp.xq_d.cast_const()
            } else {
                pp.xn.cast_const().cast()
            };
            (x, x16, n, k, v)
        });
        let xf_d = v_d.map(|v| (pp.hh.cast_const().cast(), false, ff, 1, v));
        if !f_gu || chk {
            // SAFETY: x [bn][n] -> xq_gu rows smap[t k + s].
            ck(
                unsafe {
                    (self.lib.ds.mmq_quantize_scatter)(
                        self.tk, pp.xn, pp.smap, pp.xq_gu, ty_gu, n as i64, bn as i64, nr as i64,
                        k as c_int, s as _,
                    )
                },
                "tk_q36_mmq_quantize_scatter",
            )?;
        }
        self.ac_mark(Some(f0))?;
        // TALUS_DS_PF_GU (opt-in, bitwise): gate + up + SwiGLU in one tp_moe launch (bit 1, FP32 hh), bit 2 straight
        // into the down's q8_1 rows where the types allow; resident plain experts, MMQ products only
        let recover_gate = il == 38 && self.gate_recovery.as_ref().is_some_and(|r| r.prefill);
        if il == 38
            && bn <= 32
            && std::env::var_os("TALUS_DS_EXPERIMENT_PREFILL_L38_TRACE").is_some()
        {
            let used: Vec<_> = bounds
                .windows(2)
                .enumerate()
                .filter_map(|(id, ends)| (ends[1] > ends[0]).then_some((id, ends[1] - ends[0])))
                .collect();
            eprintln!("ds41 L38 prefill routes rows={nr} stock_ids={used:?}");
        }
        if recover_gate && (f_gu || chk || !matches!(ty_gu, 16 | 17)) {
            return Err(bad(
                "prefill gate recovery requires the IQ2 MMQ activation layout".into(),
            ));
        }
        let gu_v = if ty_gu == ty_up && !recover_gate {
            pf_gu()
        } else {
            0
        };
        let gu_w = match (srcs[0], srcs[1]) {
            (Src::Dev(g), Src::Dev(u)) if gu_v & 3 != 0 && !f_gu && !f_d && !chk => Some((g, u)),
            _ => None,
        };
        let gk = GuK {
            ty_gu,
            eb_gu,
            ty_d,
            ff,
            n,
            clamp,
        };
        let mut gu_done = 0;
        if let (Some((g, u)), false) = (gu_w, pf_gu_check()) {
            gu_done = self.pf_gu_run(g, u, &gk, gu_v, &bounds, pp)?;
        }
        if gu_done == 0 {
            self.pf_moe(
                il, srcs[0], 0, ty_gu, eb_gu, ff, n, pp.xq_gu, xf_gu, pp.yg, &bounds, pp,
            )?;
            self.ac_mark(Some(f0 + 1))?;
            self.pf_moe(
                il, srcs[1], 1, ty_up, eb_up, ff, n, pp.xq_gu, xf_gu, pp.yu, &bounds, pp,
            )?;
            if recover_gate {
                let stock = self.gate_recovery.as_ref().unwrap();
                let mut restored = 0;
                for (expert, off) in stock.offsets.iter().enumerate() {
                    let Some(off) = off else {
                        continue;
                    };
                    let count = bounds[expert + 1] - bounds[expert];
                    if count == 0 {
                        continue;
                    }
                    let product = MoeProduct {
                        w: stock.dev.at(*off),
                        qtype: 17,
                        w_rows: ff as i64,
                        w_cols: n as i64,
                        expert_bytes: stock.expert_bytes,
                        n_experts: 1,
                        x_q8_1: pp.xq_gu,
                        bounds_dev: pp.bounds.wrapping_add(expert),
                        ids_dev: pp.ent,
                        total_rows: nr as i64,
                        max_rows: count as i64,
                        dst: pp.yg,
                        ld_dst: ff as i64,
                        y_scale_dev: std::ptr::null(),
                    };
                    // SAFETY: identical sorted row offsets and output stride as pf_moe.
                    ck(
                        unsafe { (self.lib.ds.prefill_moe_mmq_l)(self.tk, &product, 1, s as _) },
                        "stock L38 prefill recovery IQ2_XS gate",
                    )?;
                    restored += count;
                }
                eprintln!("ds41: prefill L38 stock recovery {restored}/{nr} sorted slots");
            }
            self.ac_mark(Some(f0 + 2))?;
            // SAFETY: [nr][ff] each.
            ck(
                unsafe {
                    (self.lib.ds.swiglu_clamp)(
                        pp.yg,
                        pp.yu,
                        pp.hh,
                        (nr * ff) as c_int,
                        clamp,
                        s as _,
                    )
                },
                "talus_ds_swiglu_clamp",
            )?;
        } else {
            self.ac_mark(Some(f0 + 1))?;
            self.ac_mark(Some(f0 + 2))?;
        }
        if (!f_d || chk) && gu_done != 2 {
            self.mmq_q(pp.hh, pp.ent, pp.xq_d, ty_d, ff, ff, nr)?;
        }
        if let (Some((g, u)), true) = (gu_w, pf_gu_check()) {
            self.pf_gu_check(il, g, u, &gk, gu_v, &bounds, pp)?;
        }
        self.ac_mark(Some(f0 + 3))?;
        self.pf_moe(
            il, srcs[2], 2, ty_d, eb_d, n, ff, pp.xq_d, xf_d, pp.yd, &bounds, pp,
        )?;
        self.ac_mark(Some(f0 + 4))?;
        let l = &self.layers[il];
        let nsh = l.sh_gate.n_out;
        self.pf_dense_pair(&l.sh_gate, pp.shg, nsh, &l.sh_up, pp.shu, nsh, pp.xn, n, bn)?;
        // SAFETY: [bn][nsh] each.
        ck(
            unsafe {
                (self.lib.ds.swiglu_clamp)(
                    pp.shg,
                    pp.shu,
                    pp.shh,
                    (bn * nsh) as c_int,
                    clamp_sh,
                    s as _,
                )
            },
            "talus_ds_swiglu_clamp",
        )?;
        self.pf_dense(&l.sh_down, pp.shh, nsh, bn, pp.sho, n)?;
        self.ac_mark(Some(f0 + 5))?;
        // SAFETY: y [bn k][n], w [bn][k], sh [bn][n] -> moe / out [bn][n].
        ck(
            unsafe {
                (self.lib.ds.moe_combine)(
                    pp.yd,
                    pp.wt,
                    pp.sho,
                    // bit 4: moe_out is never read in prefill
                    if fv & 4 != 0 {
                        std::ptr::null_mut()
                    } else {
                        pp.mo
                    },
                    pp.fo,
                    bn as c_int,
                    n as c_int,
                    k as c_int,
                    s as _,
                )
            },
            "talus_ds_moe_combine",
        )?;
        self.ac_mark(Some(f0 + 6))
    }

    /// TALUS_DS_PF_GU: one fused gate/up + SwiGLU launch over all experts into FP32 `dst` rows ent[r] (q8 None) or the
    /// down's q8_1 rows (sorted order). false = not covered (nothing launched).
    fn pf_gu_launch(
        &self,
        g: *const c_void,
        u: *const c_void,
        k: &GuK,
        q8: Option<(*mut c_void, usize)>,
        dst: *mut f32,
        bounds: &[i32],
        pp: &PfP,
    ) -> Result<bool> {
        let ne = bounds.len() - 1;
        let total = bounds[ne] as i64;
        let mr = (0..ne)
            .map(|e| bounds[e + 1] - bounds[e])
            .max()
            .unwrap_or(0) as i64;
        let p = MoeProduct {
            w: g,
            qtype: k.ty_gu,
            w_rows: k.ff as i64,
            w_cols: k.n as i64,
            expert_bytes: k.eb_gu,
            n_experts: ne as i32,
            x_q8_1: pp.xq_gu,
            bounds_dev: pp.bounds,
            ids_dev: pp.ent,
            total_rows: total,
            max_rows: mr,
            dst,
            ld_dst: k.ff as i64,
            y_scale_dev: std::ptr::null(),
        };
        let (xq, rows) = q8.map_or((std::ptr::null_mut(), 0), |(x, r)| (x, r as i64));
        // SAFETY: the product's buffers are live device memory as described; xq (when set) holds `rows` q8_1 rows of ff.
        match unsafe { (self.lib.ds.moe_gu)(&p, u, k.clamp, k.ty_d, xq, rows, self.s as _) } {
            0 => Ok(true),
            1 => Ok(false),
            rc => Err(bad(format!("talus_ds_pf_moe_gu failed ({rc})"))),
        }
    }

    /// TALUS_DS_PF_GU: 0 (not covered, nothing run), 1 (hh written) or 2 (xq_d written).
    fn pf_gu_run(
        &self,
        g: *const c_void,
        u: *const c_void,
        k: &GuK,
        v: usize,
        bounds: &[i32],
        pp: &PfP,
    ) -> Result<u8> {
        let nr = bounds[bounds.len() - 1] as usize;
        let null = std::ptr::null_mut();
        if v & 2 != 0 && self.pf_gu_launch(g, u, k, Some((pp.xq_d, nr)), null, bounds, pp)? {
            return Ok(2);
        }
        if v & 1 != 0 && self.pf_gu_launch(g, u, k, None, pp.hh, bounds, pp)? {
            return Ok(1);
        }
        Ok(0)
    }

    /// TALUS_DS_PF_GU_CHECK=1: after the separate gate / up / SwiGLU / quantize (hh, xq_d), the fused forms into yg
    /// (FP32) and yu (q8_1 bytes) and a bitwise compare on stderr (the separate results stay in use).
    #[allow(clippy::too_many_arguments)]
    fn pf_gu_check(
        &self,
        il: usize,
        g: *const c_void,
        u: *const c_void,
        k: &GuK,
        v: usize,
        bounds: &[i32],
        pp: &PfP,
    ) -> Result<()> {
        let nr = bounds[bounds.len() - 1] as usize;
        let ff = k.ff;
        // SAFETY: plain size query.
        let qb = unsafe { (self.lib.ds.mmq_q8_bytes)(nr as i64, ff as i64) };
        let cmp = |a: *const c_void, b: *const c_void, bytes: usize| -> Result<(usize, usize)> {
            let (mut x, mut y) = (vec![0u8; bytes], vec![0u8; bytes]);
            sync(self.s)?;
            d2h(x.as_mut_ptr().cast(), a, bytes)?;
            d2h(y.as_mut_ptr().cast(), b, bytes)?;
            let diff = x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count();
            Ok((diff, bytes / 4))
        };
        let mut msg = format!("ds-pf-gu-check L{il} ty {}/{} rows {nr}", k.ty_gu, k.ty_d);
        if v & 1 != 0 {
            if self.pf_gu_launch(g, u, k, None, pp.yg, bounds, pp)? {
                let (d, t) = cmp(
                    pp.yg.cast_const().cast(),
                    pp.hh.cast_const().cast(),
                    nr * ff * 4,
                )?;
                msg += &format!(" f32 {d}/{t} differ");
            } else {
                msg += " f32 n/a";
            }
        }
        if v & 2 != 0 {
            let yu = pp.yu.cast::<c_void>();
            if qb <= nr * ff * 4
                && self.pf_gu_launch(g, u, k, Some((yu, nr)), std::ptr::null_mut(), bounds, pp)?
            {
                let (d, t) = cmp(yu.cast_const(), pp.xq_d.cast_const(), qb)?;
                msg += &format!(" q8 {d}/{t} differ");
            } else {
                msg += " q8 n/a";
            }
        }
        eprintln!("{msg}");
        Ok(())
    }

    /// One routed product (rows sorted by expert, `bounds` absolute) into dst rows ent[r] (row stride w_rows).
    #[allow(clippy::too_many_arguments)]
    fn pf_moe(
        &mut self,
        il: usize,
        src: Src,
        j: usize,
        ty: c_int,
        eb: usize,
        w_rows: usize,
        w_cols: usize,
        xq: *mut c_void,
        xf: Option<(*const c_void, bool, usize, usize, c_int)>,
        dst: *mut f32,
        bounds: &[i32],
        pp: &PfP,
    ) -> Result<()> {
        let ne = bounds.len() - 1;
        let chk = xf.is_some() && moe_f16_check() && matches!(src, Src::Dev(_));
        let total = bounds[ne] as i64;
        let max_in = |e0: usize, e1: usize| {
            (e0..e1)
                .map(|e| bounds[e + 1] - bounds[e])
                .max()
                .unwrap_or(0) as i64
        };
        let (ds, tk, st) = (self.lib.ds, self.tk, self.s);
        let run = |w: *const c_void, e0: usize, e1: usize| -> Result<()> {
            let mr = max_in(e0, e1);
            if mr == 0 {
                return Ok(());
            }
            let p = MoeProduct {
                w,
                qtype: ty,
                w_rows: w_rows as i64,
                w_cols: w_cols as i64,
                expert_bytes: eb,
                n_experts: (e1 - e0) as i32,
                x_q8_1: xq,
                bounds_dev: pp.bounds.wrapping_add(e0),
                ids_dev: pp.ent,
                total_rows: total,
                max_rows: mr,
                dst,
                ld_dst: w_rows as i64,
                y_scale_dev: std::ptr::null(),
            };
            let mmq = || {
                // SAFETY: the product's buffers are live device memory sized as described.
                ck(
                    unsafe { (ds.prefill_moe_mmq_l)(tk, &p, 1, st as _) },
                    "tk_prefill_moe_mmq_l",
                )
            };
            let Some((x, half, ldx, div, var)) = xf else {
                return mmq();
            };
            let mut want = Vec::new();
            if chk {
                mmq()?;
                want = vec![0f32; total as usize * w_rows];
                sync(st)?;
                d2h(want.as_mut_ptr().cast(), dst.cast(), want.len() * 4)?;
            }
            // SAFETY: as the MMQ product; x holds FP32 / FP16 (half) rows (ldx elements) ids[r] / div for every sorted row r.
            let rc = unsafe {
                (ds.moe_f16)(
                    w,
                    ty,
                    eb,
                    w_rows as c_int,
                    w_cols as c_int,
                    (e1 - e0) as c_int,
                    x,
                    c_int::from(half),
                    ldx as i64,
                    div as c_int,
                    pp.bounds.wrapping_add(e0),
                    pp.ent,
                    mr,
                    dst,
                    w_rows as i64,
                    var,
                    st as _,
                )
            };
            match rc {
                0 => {}
                1 => return mmq(),
                _ => return Err(bad(format!("talus_ds_moe_f16 failed ({rc})"))),
            }
            if chk {
                let mut got = vec![0f32; want.len()];
                sync(st)?;
                d2h(got.as_mut_ptr().cast(), dst.cast(), got.len() * 4)?;
                let (mut se, mut sw, mut mx) = (0f64, 0f64, 0f64);
                for (a, b) in want.iter().zip(&got) {
                    let d = (*a as f64) - (*b as f64);
                    se += d * d;
                    sw += (*a as f64) * (*a as f64);
                    mx = mx.max(d.abs());
                }
                eprintln!(
                    "moe_f16 check layer {il} tensor {j} ty {ty} {w_rows}x{w_cols} rows {total}: rel rms {:.3e}, max abs diff {mx:.3e}, nonfinite {}",
                    (se / sw.max(1e-30)).sqrt(),
                    got.iter().filter(|v| !v.is_finite()).count()
                );
            }
            Ok(())
        };
        let g = (STAGE / eb).max(1);
        let short_limit =
            match std::env::var("TALUS_DS_EXPERIMENT_SHORT_EXPERT_READ_USED").as_deref() {
                Ok("1") => 192,
                Ok("64") => 384,
                _ => 0,
            };
        let short_sparse = short_limit > 0 && total <= short_limit && self.gate_on_demand.is_none();
        if short_sparse && matches!(src, Src::File(_)) && self.pf.as_ref().unwrap().ra.is_some() {
            return Err(bad(
                "short staged sparse control requires read-ahead off".into()
            ));
        }
        match src {
            Src::Dev(w) => run(w, 0, ne),
            Src::R4(w) => {
                let t0 = Instant::now();
                let mut e0 = 0;
                while e0 < ne {
                    let e1 = (e0 + g).min(ne);
                    if max_in(e0, e1) > 0 {
                        // SAFETY: e1 - e0 experts of eb bytes into the staging buffer (the previous group's product
                        // is ordered before this on the stream).
                        ck(
                            unsafe {
                                (ds.unpack_r4)(
                                    w.cast::<u8>().add(e0 * eb).cast(),
                                    pp.stg,
                                    eb,
                                    (e1 - e0) as c_int,
                                    w_rows as c_int,
                                    w_cols as c_int,
                                    st as _,
                                )
                            },
                            "talus_ds_unpack_r4",
                        )?;
                        run(pp.stg, e0, e1)?;
                    }
                    e0 = e1;
                }
                let pf = self.pf.as_mut().unwrap();
                pf.t_stream += t0.elapsed().as_secs_f64();
                Ok(())
            }
            Src::File(jj) if self.pf.as_ref().unwrap().ra.is_some() => {
                debug_assert_eq!(jj, j);
                let t0 = Instant::now();
                let mut bytes = 0u64;
                let mut e0 = 0;
                while e0 < ne {
                    let pf = self.pf.as_mut().unwrap();
                    let Some((jl, jt, j0, j1, id)) = pf.ra_jobs.pop_front() else {
                        return Err(bad(format!(
                            "prefill read-ahead: no job for layer {il} tensor {j}"
                        )));
                    };
                    if (jl, jt, j0) != (il, j, e0) {
                        return Err(bad(format!(
                            "prefill read-ahead: job ({jl}, {jt}, {j0}) != ({il}, {j}, {e0})"
                        )));
                    }
                    let ra = pf.ra.as_ref().unwrap();
                    let e1 = j1;
                    if max_in(e0, e1) == 0 {
                        ra.take(id)?;
                        ra.release(id, None)?;
                    } else {
                        let len = (e1 - e0) * eb;
                        let hp_ = ra.take(id)?;
                        // the copy is ordered after the previous group's product (which read stg) on the stream
                        h2d_async(pp.stg, hp_, len, st)?;
                        ra.release(id, Some(st))?;
                        run(pp.stg, e0, e1)?;
                        bytes += len as u64;
                    }
                    e0 = e1;
                }
                let pf = self.pf.as_mut().unwrap();
                pf.t_stream += t0.elapsed().as_secs_f64();
                pf.bytes_stream += bytes;
                Ok(())
            }
            Src::File(jj) if self.pf_sparse || short_sparse => {
                let t0 = Instant::now();
                let loc = self.layers[il].locs[jj].clone();
                let mut bytes = 0u64;
                let mut e0 = 0;
                while e0 < ne {
                    let e1 = (e0 + g).min(ne);
                    if max_in(e0, e1) > 0 {
                        bytes +=
                            self.pf_fill_used(&loc, e0, e1, eb, bounds, None, w_rows, w_cols)?;
                        run(pp.stg, e0, e1)?;
                    }
                    e0 = e1;
                }
                let pf = self.pf.as_mut().unwrap();
                pf.t_stream += t0.elapsed().as_secs_f64();
                pf.bytes_stream += bytes;
                if short_sparse {
                    eprintln!(
                        "ds41 short staged reads layer={il} tensor={j} rows={total} bytes={bytes}"
                    );
                }
                Ok(())
            }
            Src::File(jj) => {
                debug_assert_eq!(jj, j);
                let t0 = Instant::now();
                let loc = self.layers[il].locs[jj].clone();
                // the previous call's last copy may still read host[0] / host[1]
                sync(st)?;
                let mut e0 = 0;
                let mut gi = 0usize;
                let mut bytes = 0u64;
                while e0 < ne {
                    let e1 = (e0 + g).min(ne);
                    if max_in(e0, e1) == 0 {
                        e0 = e1;
                        continue;
                    }
                    let len = (e1 - e0) * eb;
                    let hp_ = self.pf_read(&loc, e0 * eb, len, gi)?;
                    // the previous product (reading stg) must finish before the copy overwrites it
                    sync(st)?;
                    h2d_async(pp.stg, hp_, len, st)?;
                    run(pp.stg, e0, e1)?;
                    bytes += len as u64;
                    gi += 1;
                    e0 = e1;
                }
                let pf = self.pf.as_mut().unwrap();
                pf.t_stream += t0.elapsed().as_secs_f64();
                pf.bytes_stream += bytes;
                Ok(())
            }
            Src::Hyb(w, r4, jj) => {
                debug_assert_eq!(jj, j);
                let t0 = Instant::now();
                let loc = self.layers[il].locs[jj].clone();
                let Experts::Hybrid { slot, .. } = &self.layers[il].exp else {
                    unreachable!()
                };
                let slot = slot.clone();
                let short_hybrid = short_sparse
                    && !r4
                    && !self.pf_sparse
                    && self.pf.as_ref().unwrap().ra.is_none()
                    && std::env::var("TALUS_DS_EXPERIMENT_SHORT_HYBRID_USED").as_deref() == Ok("1");
                sync(st)?;
                let (mut gi, mut bytes) = (0usize, 0u64);
                let mut sparse_groups = 0;
                for (e0, e1, kind) in hyb_runs(&slot, r4, g) {
                    if max_in(e0, e1) == 0 {
                        continue;
                    }
                    // SAFETY (all arms): resident expert e lives at slot[e] * eb of w; stg holds g >= e1 - e0 experts;
                    // writes to stg are ordered after the previous product (which read it) on the stream.
                    let at = |e: usize| unsafe { w.cast::<u8>().add(slot[e] as usize * eb) };
                    match kind {
                        HybRun::Dev => run(at(e0).cast(), e0, e1)?,
                        HybRun::File | HybRun::Mixed if self.pf_sparse || short_hybrid => {
                            sparse_groups += usize::from(short_hybrid);
                            let res = (slot.as_slice(), w, r4);
                            bytes += self.pf_fill_used(
                                &loc,
                                e0,
                                e1,
                                eb,
                                bounds,
                                Some(res),
                                w_rows,
                                w_cols,
                            )?;
                            run(pp.stg, e0, e1)?;
                        }
                        HybRun::R4 => {
                            ck(
                                unsafe {
                                    (ds.unpack_r4)(
                                        at(e0).cast(),
                                        pp.stg,
                                        eb,
                                        (e1 - e0) as c_int,
                                        w_rows as c_int,
                                        w_cols as c_int,
                                        st as _,
                                    )
                                },
                                "talus_ds_unpack_r4",
                            )?;
                            run(pp.stg, e0, e1)?;
                        }
                        HybRun::File => {
                            let len = (e1 - e0) * eb;
                            let hp_ = self.pf_read(&loc, e0 * eb, len, gi)?;
                            sync(st)?;
                            h2d_async(pp.stg, hp_, len, st)?;
                            run(pp.stg, e0, e1)?;
                            bytes += len as u64;
                            gi += 1;
                        }
                        HybRun::Mixed => {
                            for e in e0..e1 {
                                let dst = unsafe { pp.stg.cast::<u8>().add((e - e0) * eb) }
                                    .cast::<c_void>();
                                if slot[e] >= 0 && r4 {
                                    ck(
                                        unsafe {
                                            (ds.unpack_r4)(
                                                at(e).cast(),
                                                dst,
                                                eb,
                                                1,
                                                w_rows as c_int,
                                                w_cols as c_int,
                                                st as _,
                                            )
                                        },
                                        "talus_ds_unpack_r4",
                                    )?;
                                } else if slot[e] >= 0 {
                                    d2d_async(dst, at(e).cast(), eb, st)?;
                                } else {
                                    let hp_ = self.pf_read(&loc, e * eb, eb, gi)?;
                                    sync(st)?;
                                    h2d_async(dst, hp_, eb, st)?;
                                    bytes += eb as u64;
                                    gi += 1;
                                }
                            }
                            run(pp.stg, e0, e1)?;
                        }
                    }
                }
                let pf = self.pf.as_mut().unwrap();
                pf.t_stream += t0.elapsed().as_secs_f64();
                pf.bytes_stream += bytes;
                if short_hybrid && sparse_groups > 0 {
                    eprintln!("ds41 short hybrid used layer={il} tensor={j} rows={total} bytes={bytes} groups={sparse_groups}");
                }
                Ok(())
            }
        }
    }

    /// Read `len` bytes at `off` of `loc` into pinned host buffer `gi % 2` (threaded); returns its pointer. The caller
    /// orders the buffer's previous copy (two groups back) before this.
    fn pf_read(
        &mut self,
        loc: &super::super::weights::TensorLoc,
        off: usize,
        len: usize,
        gi: usize,
    ) -> Result<*mut c_void> {
        let (files, cat) = (&self.files, &self.cat);
        let pf = self.pf.as_mut().unwrap();
        if pf.host.is_none() {
            pf.host = Some([Pinned::new(STAGE)?, Pinned::new(STAGE)?]);
        }
        let host = pf.host.as_mut().unwrap()[gi % 2].slice();
        let buf = &mut host[..len];
        // read the group with a few threads while the GPU runs the previous group's product
        let parts = 8usize;
        let step = len.div_ceil(parts).div_ceil(4096) * 4096;
        let mut errs: Vec<Result<()>> = Vec::new();
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for (pi, ch) in buf.chunks_mut(step).enumerate() {
                let off = (off + pi * step) as u64;
                hs.push(sc.spawn(move || read_loc(files, cat, loc, off, ch)));
            }
            for h in hs {
                errs.push(
                    h.join()
                        .unwrap_or_else(|_| Err(bad("prefill read thread panicked".into()))),
                );
            }
        });
        for e in errs {
            e?;
        }
        Ok(pf.host.as_ref().unwrap()[gi % 2].p)
    }

    /// `pf_sparse` (PLD v1 verify): only the experts of e0..e1 with rows into the staging buffer at (e - e0) * eb (the
    /// others' bytes are stale; the product reads no expert without rows). `res` (a hybrid layer): (slot, resident base,
    /// R4) — resident experts by d2d / unpack, the rest from the GGUF. Returns the bytes read from the file.
    #[allow(clippy::too_many_arguments)]
    fn pf_fill_used(
        &mut self,
        loc: &super::super::weights::TensorLoc,
        e0: usize,
        e1: usize,
        eb: usize,
        bounds: &[i32],
        res: Option<(&[i32], *const c_void, bool)>,
        w_rows: usize,
        w_cols: usize,
    ) -> Result<u64> {
        let (st, ds) = (self.s, self.lib.ds);
        let stg = self.pf_ptrs().stg.p;
        let used = (e0..e1).filter(|&e| bounds[e + 1] > bounds[e]);
        let resident = |e: usize| res.is_some_and(|(sl, _, _)| sl[e] >= 0);
        let miss: Vec<usize> = used.clone().filter(|&e| !resident(e)).collect();
        // the previous product read stg; the previous copies read the pinned buffer
        sync(st)?;
        if !miss.is_empty() {
            let (files, cat) = (&self.files, &self.cat);
            let pf = self.pf.as_mut().unwrap();
            if pf.host.is_none() {
                pf.host = Some([Pinned::new(STAGE)?, Pinned::new(STAGE)?]);
            }
            let host = pf.host.as_mut().unwrap()[0].slice();
            let mut errs: Vec<Result<()>> = Vec::new();
            std::thread::scope(|sc| {
                let mut hs = Vec::new();
                let mut rest = &mut host[..(e1 - e0) * eb];
                let mut at = e0;
                for &e in &miss {
                    let (_, tail) = rest.split_at_mut((e - at) * eb);
                    let (buf, tail) = tail.split_at_mut(eb);
                    rest = tail;
                    at = e + 1;
                    hs.push(sc.spawn(move || read_loc(files, cat, loc, (e * eb) as u64, buf)));
                }
                for h in hs {
                    errs.push(
                        h.join()
                            .unwrap_or_else(|_| Err(bad("prefill read thread panicked".into()))),
                    );
                }
            });
            for e in errs {
                e?;
            }
        }
        let hp = self
            .pf
            .as_ref()
            .unwrap()
            .host
            .as_ref()
            .map(|h| h[0].p.cast::<u8>());
        for e in used {
            // SAFETY: stg / the pinned buffer hold e1 - e0 <= STAGE / eb experts; a resident expert lives at slot[e] * eb.
            let dst = unsafe { stg.cast::<u8>().add((e - e0) * eb) }.cast::<c_void>();
            match res {
                Some((sl, w, r4)) if sl[e] >= 0 => {
                    let src = unsafe { w.cast::<u8>().add(sl[e] as usize * eb) }.cast::<c_void>();
                    if r4 {
                        ck(
                            unsafe {
                                (ds.unpack_r4)(
                                    src,
                                    dst,
                                    eb,
                                    1,
                                    w_rows as c_int,
                                    w_cols as c_int,
                                    st as _,
                                )
                            },
                            "talus_ds_unpack_r4",
                        )?;
                    } else {
                        d2d_async(dst, src, eb, st)?;
                    }
                }
                _ => {
                    let src = unsafe { hp.unwrap().add((e - e0) * eb) }.cast::<c_void>();
                    h2d_async(dst, src, eb, st)?;
                }
            }
        }
        Ok((miss.len() * eb) as u64)
    }
}

/// Raw pointers of the chunk buffers (so the per-token loops can borrow the engine mutably).
#[derive(Clone, Copy)]
struct PfP {
    a: *mut f32,
    bb: *mut f32,
    hpre: *mut f32,
    xn: *mut f32,
    qa: *mut f32,
    qr: *mut f32,
    qb: *mut f32,
    kvr: *mut f32,
    wo: *mut f32,
    ao: *mut f32,
    mix: *mut f32,
    mask: *mut c_void,
    cmaster: *mut c_void,
    xq: *mut c_void,
    xq_gu: *mut c_void,
    xq_d: *mut c_void,
    lg: *mut f32,
    ids: *mut i32,
    wt: *mut f32,
    bounds: *mut i32,
    ent: *mut i32,
    smap: *mut i32,
    sortw: *mut i32,
    yg: *mut f32,
    yu: *mut f32,
    hh: *mut f32,
    yd: *mut f32,
    shg: *mut f32,
    shu: *mut f32,
    shh: *mut f32,
    sho: *mut f32,
    mo: *mut f32,
    fo: *mut f32,
    stg: *mut c_void,
}

impl PfP {
    fn of(p: &Pf) -> PfP {
        PfP {
            a: p.a.f(),
            bb: p.bb.f(),
            hpre: p.hpre.f(),
            xn: p.xn.f(),
            qa: p.qa.f(),
            qr: p.qr.f(),
            qb: p.qb.f(),
            kvr: p.kvr.f(),
            wo: p.wo.f(),
            ao: p.ao.f(),
            mix: p.mix.f(),
            mask: p.mask.p,
            cmaster: p.cmaster.p,
            xq: p.xq.p,
            xq_gu: p.xq_gu.p,
            xq_d: p.xq_d.p,
            lg: p.lg.f(),
            ids: p.ids.i(),
            wt: p.wt.f(),
            bounds: p.bounds.i(),
            ent: p.ent.i(),
            smap: p.smap.i(),
            sortw: p.sortw.i(),
            yg: p.yg.f(),
            yu: p.yu.f(),
            hh: p.hh.f(),
            yd: p.yd.f(),
            shg: p.shg.f(),
            shu: p.shu.f(),
            shh: p.shh.f(),
            sho: p.sho.f(),
            mo: p.mo.f(),
            fo: p.fo.f(),
            stg: p.stg.p,
        }
    }
}

#[cfg(test)]
mod ra_tests {
    use super::{asb_fit, h2f, hyb_runs, ra_slots, ring_floor, step_chunk, HybRun, STAGE};

    fn check_runs(slot: &[i32], r4: bool, g: usize) {
        let v = hyb_runs(slot, r4, g);
        let mut e = 0;
        for &(a, b, k) in &v {
            assert_eq!(a, e, "{slot:?}: {v:?}");
            assert!(b - a >= 2, "one-expert run {a}..{b} in {v:?}");
            match k {
                HybRun::Mixed => assert!(b - a <= 3),
                HybRun::Dev => assert!((a..b).all(|x| slot[x] >= 0) && !r4),
                HybRun::R4 => assert!((a..b).all(|x| slot[x] >= 0) && r4 && b - a <= g),
                HybRun::File => assert!((a..b).all(|x| slot[x] < 0) && b - a <= g),
            }
            if k == HybRun::Dev {
                for x in a..b {
                    assert_eq!(slot[x], slot[a] + (x - a) as i32);
                }
            }
            e = b;
        }
        assert_eq!(e, slot.len());
    }

    #[test]
    fn hyb_runs_split_non_consecutive_slots() {
        // TALUS_DS_XCACHE: resident experts in any slot order (an LRU-replaced map); runs must stay contiguous blocks
        let mut x: u64 = 7;
        for _ in 0..200 {
            let mut slot = vec![-1i32; 64];
            let mut free: Vec<i32> = (0..40).collect();
            for e in slot.iter_mut() {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if (x >> 33) % 3 != 0 && !free.is_empty() {
                    let i = ((x >> 40) as usize) % free.len();
                    *e = free.swap_remove(i);
                }
            }
            for &(r4, g) in &[(false, 8), (true, 8), (false, 3)] {
                check_runs(&slot, r4, g);
            }
        }
    }

    #[test]
    fn hyb_runs_have_no_lone_expert() {
        // resident pattern bits -> slots ascending over resident ids
        let mk = |res: &[bool]| {
            let mut n = 0;
            res.iter()
                .map(|&r| {
                    if r {
                        n += 1;
                        n - 1
                    } else {
                        -1
                    }
                })
                .collect::<Vec<i32>>()
        };
        let mut x = 0x9e37_79b9_u32;
        for ne in 2..40 {
            for _ in 0..200 {
                let res: Vec<bool> = (0..ne)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        x % 3 != 0
                    })
                    .collect();
                for &r4 in &[false, true] {
                    for &g in &[3, 4, 29] {
                        check_runs(&mk(&res), r4, g);
                    }
                }
            }
        }
        // lone last expert after a run of two / of three; lone first
        check_runs(&mk(&[true, true, true, false, false, true]), false, 8);
        check_runs(&mk(&[true, true, true, true, false, false, true]), false, 8);
        check_runs(&mk(&[false, true, true, true]), true, 8);
        assert_eq!(
            hyb_runs(&mk(&[true, false, true, true]), false, 8),
            vec![(0, 2, HybRun::Mixed), (2, 4, HybRun::Dev)]
        );
    }

    #[test]
    fn h2f_bits() {
        assert_eq!(h2f(0x3C00), 1.0);
        assert_eq!(h2f(0xC000), -2.0);
        assert_eq!(h2f(0x7BFF), 65504.0);
        assert_eq!(h2f(0x0001), 2f32.powi(-24));
    }

    #[test]
    fn ring_floor_margin() {
        let g = 1u64 << 30;
        assert_eq!(ring_floor(None, 0), None);
        assert_eq!(ring_floor(Some(9 * g), 0), Some(9 * g));
        assert_eq!(ring_floor(None, 11 * g), Some(11 * g));
        assert_eq!(ring_floor(Some(9 * g), 11 * g), Some(11 * g));
        assert_eq!(ring_floor(Some(12 * g), 11 * g), Some(12 * g));
        // measured at 16K on the laptop: 12.14 GiB after the chunk buffers, margin 11.5: the 2 planned slots only
        assert_eq!(
            ra_slots(8, ring_floor(None, 23 * g / 2), Some(12 * g + g / 7)),
            2
        );
    }

    #[test]
    fn ra_slots_headroom() {
        let g = 1u64 << 30;
        assert_eq!(ra_slots(8, None, None), 8);
        assert_eq!(ra_slots(1, None, None), 2);
        // no headroom above floor + 512 MiB: the 2 planned slots only
        assert_eq!(ra_slots(8, Some(9 * g), Some(9 * g)), 2);
        assert_eq!(ra_slots(8, Some(9 * g), None), 2);
        // 1 GiB above floor + 512 MiB: 4 more 256 MiB slots
        assert_eq!(
            ra_slots(8, Some(9 * g), Some(9 * g + (512 << 20) + g)),
            2 + (g / STAGE as u64) as usize
        );
        assert_eq!(ra_slots(8, Some(9 * g), Some(40 * g)), 8);
    }

    #[test]
    fn step_chunk_fits() {
        let g = 1u64 << 30;
        // 1 GiB per 1024 tokens, 10 GiB margin
        let by = |b: usize| b as u64 / 1024 * g;
        assert_eq!(step_chunk(8192, 18 * g, 10 * g, &by), 8192);
        assert_eq!(step_chunk(8192, 18 * g - 1, 10 * g, &by), 4096);
        assert_eq!(step_chunk(8192, 13 * g, 10 * g, &by), 2048);
        // nothing fits: the smallest, never below 2048 (or below the asked chunk)
        assert_eq!(step_chunk(8192, g, 10 * g, &by), 2048);
        assert_eq!(step_chunk(512, g, 10 * g, &by), 512);
        assert_eq!(step_chunk(8192, g, 0, &by), 8192);
    }

    #[test]
    fn asb_fit_rows() {
        assert_eq!(asb_fit(0, 8192, 64), 8192);
        assert_eq!(asb_fit(2048, 8192, 64), 2048);
        // whole FA groups only, never past the chunk
        assert_eq!(asb_fit(2000, 8192, 64), 2048);
        assert_eq!(asb_fit(2048, 8192, 48), 2064);
        assert_eq!(asb_fit(2048, 1024, 64), 1024);
        assert_eq!(asb_fit(100, 8192, 0), 100);
    }
}
