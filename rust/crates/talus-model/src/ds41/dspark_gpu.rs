//! DSpark P1 steps 2 + 3 (DESIGN-dspark-p1.md): the drafter on the GPU with the shipped kernels only, and
//! `--dspark-replay`, which feeds recorded target hiddens (TALUS_DS_MTP_TRACE pairs) through it.
//!
//! The drafter follows dspark_probe.py (the reference model.py port used for P0) op for op:
//! - ring push per target position: mx = rms(fc @ [h37 h38 h39], enc_norm); per block kv = rope(rms(attn_kv @ mx, kv_norm))
//!   into the block's 128-entry ring (f16, position % 128);
//! - draft of 5 rows [next token, NOISE x 4] at positions start + 1 .. + 5 through 3 blocks: hc mixes / pre / post,
//!   attention (q_a / q_b, rope; K = V = [ring | the 5 block kv], every row sees all of them, sinks; inverse rope;
//!   grouped out_a, out_b), MoE (router logits through talus_ds_router; the drafter's top 3 of 128 = the first 3 of the
//!   kernel's descending top 6, weights renormalised over 3 on the host; routed experts from the requantized side file
//!   through the shipped ds_mmvq_ids; shared expert; combine);
//! - heads: output_norm, the target's LM head (Q6_K, shared), then the Markov per position (BF16 mat-vec) with
//!   the argmax and the top-1 probability on the host (the only step without a shipped kernel).
//!
//! Nothing here touches the target's decode / verify state: replay only reads the target's LM head and token embedding.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_int, c_void, CString};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use talus_core_api::Result;

use super::super::dspark::{
    DsparkCatalog, DSP_BLOCKS, DSP_BS, DSP_EXPERTS, DSP_EXPERTS_USED, DSP_NOISE, DSP_WIN,
};
use super::super::ffi::{d2d_async, d2h, h2d, sync};
use super::*;

const N: usize = 5120;
const HC: usize = 4;
const LAT: usize = 512;
const NH: usize = 64;
const NROT: usize = 64;
const QL: usize = 1280;
const FF: usize = 2304;
const OG: usize = 8;
const OL: usize = 1024;
const NV: usize = 129280;
const MK: usize = 256;
const NKV: usize = 192; // 128 ring + 5 block rows, padded to the FA tile (64)
const CLAMP: f32 = 10.0;

struct DBlock {
    attn_norm: Dev,
    q_a: Dense,
    q_a_norm: Dev,
    q_b: Dense,
    kv: Dense,
    kv_norm: Dev,
    sinks: Dev,
    out_a: Dense,
    out_b: Dense,
    ffn_norm: Dev,
    router: Dev,
    bias: Dev,
    /// expert id -> device slot (TALUS_DS_DSPARK_KEEP; identity when every expert is loaded)
    slot: Vec<i32>,
    shg: Dense,
    shu: Dense,
    shd: Dense,
    hc_attn: [Dev; 3],
    hc_ffn: [Dev; 3],
    wg: Dev,
    wu: Dev,
    wd: Dev,
    ring: Dev,
}

/// P1b live capture buffers: what the target side of DSpark needs (a Mode 2 worker holds these without the drafter).
pub(super) struct DspCap {
    pub(super) tl: Vec<usize>,
    quarter: Dev,
    cap_dec: Dev,
    cap_ver: Dev,
    cap_pf: Dev,
}

impl DspCap {
    pub(super) fn new(tl: Vec<usize>) -> Result<DspCap> {
        if tl.len() != 3 {
            return Err(bad(format!("DSpark: {} target layers, want 3", tl.len())));
        }
        let quarter = Dev::new(HC * 4)?;
        h2d(quarter.p, [0.25f32; HC].as_ptr().cast(), HC * 4)?;
        Ok(DspCap {
            tl,
            quarter,
            cap_dec: Dev::new(3 * N * 4)?,
            cap_ver: Dev::new(verify_rows() * 3 * N * 4)?,
            cap_pf: Dev::new(DSP_WIN * 3 * N * 4)?,
        })
    }
}

/// Which captured rows `dsp_cap_xfer` moves.
#[derive(Clone, Copy)]
pub(super) enum CapAt {
    Dec,
    Ver,
    Pf(usize),
}

/// Floats of one captured position ([3][5120]).
pub(super) const CAP_ROW: usize = 3 * N;

/// The positions of a prefill chunk p0..p0 + bn whose capture is kept (the last DSP_WIN before `end`).
pub(super) fn cap_pf_range(p0: usize, bn: usize, end: usize) -> std::ops::Range<usize> {
    p0.max(end.saturating_sub(DSP_WIN)).min(p0 + bn)..p0 + bn
}

type DspGateLaunch = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
) -> c_int;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

struct DspDeviceGate {
    /// The legacy sidecar's handle (null for the folded entry in libtalus_kernels.so).
    handle: *mut c_void,
    launch: DspGateLaunch,
    partial: Dev,
    winner: Dev,
    sums: Dev,
    result: Dev,
    reads: Cell<[u64; 2]>,
}

// The loader handle holds an immutable library reference. Each engine owns its
// buffers and uses them only on that engine's stream.
unsafe impl Send for DspDeviceGate {}

impl DspDeviceGate {
    /// `Some(path)`: the legacy sidecar (TALUS_DS_DSPARK_DEVICE_GATE_LIB); None: the folded talus_dsp_gate_v1.
    fn load(path: Option<String>) -> Result<Self> {
        let partial = Dev::new(128 * 8)?;
        let winner = Dev::new(8)?;
        let sums = Dev::new(128 * 8)?;
        let result = Dev::new(8)?;
        let (handle, symbol) = match path {
            Some(path) => {
                let path =
                    CString::new(path).map_err(|_| bad("NUL in DSpark device gate path".into()))?;
                let handle = unsafe { dlopen(path.as_ptr(), 2) };
                if handle.is_null() {
                    return Err(bad("could not load DSpark device gate library".into()));
                }
                (handle, unsafe {
                    dlsym(handle, c"talus_dsp_gate_v1".as_ptr())
                })
            }
            None => (
                std::ptr::null_mut(),
                crate::ds41::ffi::kernels_sym(c"talus_dsp_gate_v1"),
            ),
        };
        if symbol.is_null() {
            if !handle.is_null() {
                unsafe {
                    dlclose(handle);
                }
            }
            return Err(bad("DSpark device gate: talus_dsp_gate_v1 not found".into()));
        }
        let launch = unsafe { std::mem::transmute::<*mut c_void, DspGateLaunch>(symbol) };
        eprintln!("ds41 dspark: device fixed-tau confidence active");
        Ok(Self {
            handle,
            launch,
            partial,
            winner,
            sums,
            result,
            reads: Cell::new([0; 2]),
        })
    }

    fn read(
        &self,
        base: *const c_void,
        markov: *const c_void,
        stream: S,
        tau: f32,
    ) -> Result<Option<(usize, f32)>> {
        ck(
            unsafe {
                (self.launch)(
                    base,
                    markov,
                    self.partial.p,
                    self.winner.p,
                    self.sums.p,
                    self.result.p,
                    stream,
                )
            },
            "DSpark device confidence",
        )?;
        sync(stream as _)?;
        let mut result = [0u32; 2];
        d2h(result.as_mut_ptr().cast(), self.result.p, 8)?;
        let p = f32::from_bits(result[1]);
        let safe = (result[0] as usize) < NV && p.is_finite() && (p - tau).abs() > 1e-5;
        let mut reads = self.reads.get();
        reads[usize::from(!safe)] += 1;
        self.reads.set(reads);
        Ok(safe.then_some((result[0] as usize, p)))
    }
}

impl Drop for DspDeviceGate {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

type DspQ4Launch = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    c_int,
    *mut f32,
    c_int,
    c_int,
    c_int,
    c_int,
    S,
) -> c_int;

struct DspQ4Kernel {
    handle: *mut c_void,
    launch: DspQ4Launch,
}

unsafe impl Send for DspQ4Kernel {}

impl DspQ4Kernel {
    /// The folded talus_dspark_q4_dense_ld in libtalus_kernels.so, or the legacy sidecar at
    /// TALUS_DS_DSPARK_Q4_KERNEL_LIB.
    fn load() -> Result<Self> {
        let (handle, symbol) = match std::env::var("TALUS_DS_DSPARK_Q4_KERNEL_LIB") {
            Ok(path) => {
                let path =
                    CString::new(path).map_err(|_| bad("NUL in Q4_K sidecar path".into()))?;
                let handle = unsafe { dlopen(path.as_ptr(), 2) };
                if handle.is_null() {
                    return Err(bad("could not open DSpark dense Q4_K sidecar".into()));
                }
                (handle, unsafe {
                    dlsym(handle, c"talus_dspark_q4_dense_ld".as_ptr())
                })
            }
            Err(_) => (
                std::ptr::null_mut(),
                crate::ds41::ffi::kernels_sym(c"talus_dspark_q4_dense_ld"),
            ),
        };
        if symbol.is_null() {
            if !handle.is_null() {
                unsafe { dlclose(handle) };
            }
            return Err(bad(
                "missing DSpark dense Q4_K symbol (talus_dspark_q4_dense_ld)".into(),
            ));
        }
        let launch = unsafe { std::mem::transmute::<*mut c_void, DspQ4Launch>(symbol) };
        Ok(Self { handle, launch })
    }
}

impl Drop for DspQ4Kernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

type DspQ2Launch = unsafe extern "C" fn(
    c_int,
    *const c_void,
    usize,
    *const i32,
    c_int,
    *const c_void,
    c_int,
    *mut f32,
    c_int,
    c_int,
    S,
    *const c_void,
    *mut f32,
    c_int,
) -> c_int;

struct DspQ2Kernel {
    handle: *mut c_void,
    launch: DspQ2Launch,
}

// The handle is an immutable reference to the sidecar's executable code.
unsafe impl Send for DspQ2Kernel {}

impl DspQ2Kernel {
    fn load() -> Result<Self> {
        let path = std::env::var("TALUS_DS_DSPARK_Q2_KERNEL_LIB")
            .map_err(|_| bad("Q2_K requires TALUS_DS_DSPARK_Q2_KERNEL_LIB".into()))?;
        let path = CString::new(path).map_err(|_| bad("NUL in Q2_K sidecar path".into()))?;
        let handle = unsafe { dlopen(path.as_ptr(), 2) };
        if handle.is_null() {
            return Err(bad("could not open DSpark Q2_K sidecar".into()));
        }
        let symbol = unsafe { dlsym(handle, c"talus_ds_mmvq_ids_g".as_ptr()) };
        if symbol.is_null() {
            unsafe { dlclose(handle) };
            return Err(bad("DSpark Q2_K sidecar lacks grouped dispatch".into()));
        }
        let launch = unsafe { std::mem::transmute::<*mut c_void, DspQ2Launch>(symbol) };
        eprintln!("ds41 dspark: experimental native Q2_K routed sidecar active");
        Ok(Self { handle, launch })
    }
}

impl Drop for DspQ2Kernel {
    fn drop(&mut self) {
        unsafe { dlclose(self.handle) };
    }
}

/// The drafter's weights and buffers.
pub(super) struct DsparkGpu {
    blk: Vec<DBlock>,
    fc: Dense,
    enc_norm: Dev,
    out_norm: Dev,
    mk_w2: Dev,
    mk_w1: Vec<u16>,
    exp_ty: c_int,
    q2: Option<DspQ2Kernel>,
    eb_gu: usize,
    eb_d: usize,
    /// target positions pushed (since the last reset) and the position each ring slot holds (-1 = empty)
    pushed: Cell<usize>,
    ring_pos: RefCell<Vec<i64>>,
    /// P1b live capture: hc-mean of the target's layer-input residual at the target layers (¼ weights via hc_pre):
    /// decode [3][n], verify rows [VERIFY_MAX_ROWS][3][n], the prompt's last DSP_WIN positions [DSP_WIN][3][n]
    pub(super) cap: DspCap,
    /// P2: top-1 gate threshold, ring entries needed, stats [passes, k = 0 passes, drafted, accepted, verifies]
    pub(super) tau: f32,
    /// TALUS_DS_DSPARK_CUM=<first>,<rest> (opt-in): cumulative-probability gate instead of tau (see `gate_need`)
    cum: Option<(f32, f32)>,
    min_ring: usize,
    st: Cell<[u64; 5]>,
    st_ms: Cell<f64>,
    khist: Cell<[u64; 6]>,
    /// TALUS_DS_DSPARK_EARLY=1 (opt-in; identical proposals): evaluate draft positions only up to the first below tau
    early: bool,
    /// [positions evaluated, positions skipped] with `early`; host scratch [row logits | markov row]
    early_n: Cell<[u64; 2]>,
    early_buf: RefCell<Vec<f32>>,
    decisions: Cell<u64>,
    device_gate: Option<DspDeviceGate>,
    q4: Option<DspQ4Kernel>,
    /// P4 back-off (TALUS_DS_DSPARK_BACKOFF=b, 0 = off): after b consecutive failures (a gate k = 0 pass or a DSpark
    /// verify accepting 0) the next 2^(fails - b) proposals (capped at TALUS_DS_DSPARK_BACKOFF_MAX, default 8) skip the
    /// drafter and go plain; any accepted draft token clears it. Only which steps draft changes, so outputs stay bitwise.
    backoff: u32,
    bo_max: u32,
    bo_fail: Cell<u32>,
    bo_skip: Cell<u32>,
    bo_skipped: Cell<u64>,
    // buffers
    xa: Dev,
    xb: Dev,
    xin: Dev,
    xq: Dev,
    hq: Dev,
    qa: Dev,
    qr: Dev,
    qb: Dev,
    kvb: Dev,
    kbuf: Dev,
    mask: Dev,
    fao: Dev,
    der: Dev,
    wo: Dev,
    ao: Dev,
    lg: Dev,
    ids6: Dev,
    w6: Dev,
    ids3: Dev,
    w3: Dev,
    yg: Dev,
    yu: Dev,
    hh: Dev,
    yd: Dev,
    sg: Dev,
    su: Dev,
    sh: Dev,
    so: Dev,
    moe: Dev,
    fo: Dev,
    amix: Vec<[Dev; 4]>,
    fmix: Vec<[Dev; 4]>,
    pre0: Dev,
    hpre: Dev,
    base: Dev,
    mkv: Dev,
    mko: Dev,
    mh: Dev,
    mx0: Dev,
    mx: Dev,
    kvp: Dev,
    scr: Dev,
}

fn q8b(n_in: usize, ncols: usize) -> usize {
    n_in / 32 * 36 * ncols
}

/// l += mk; (index, value) of the first largest entry.
fn argmax_sum(l: &mut [f32], mk: &[f32]) -> (usize, f32) {
    let (mut best, mut bi) = (f32::NEG_INFINITY, 0usize);
    for (j, (x, y)) in l.iter_mut().zip(mk).enumerate() {
        *x += *y;
        if *x > best {
            best = *x;
            bi = j;
        }
    }
    (bi, best)
}

/// Top-1 probability 1 / sum exp(l - best). With `stop` = tau the sum ends as soon as the result is certainly < tau: the
/// partial sum only grows, so `p >= tau` is exactly the full sum's answer (the value itself is then an upper bound).
fn top1_prob(l: &[f32], best: f32, stop: Option<f32>) -> f32 {
    let mut z = 0f64;
    for c in l.chunks(4096) {
        for &x in c {
            z += ((x - best) as f64).exp();
        }
        if stop.is_some_and(|t| ((1.0 / z) as f32) < t) {
            break;
        }
    }
    (1.0 / z) as f32
}

/// TALUS_DS_DSPARK_CUM: `<first>,<rest>`, both in (0, 1].
fn parse_cum(v: &str) -> Option<(f32, f32)> {
    let (a, b) = v.trim().split_once(',')?;
    let (a, b) = (a.trim().parse::<f32>().ok()?, b.trim().parse::<f32>().ok()?);
    let ok = |x: f32| x > 0.0 && x <= 1.0;
    (ok(a) && ok(b)).then_some((a, b))
}

/// The top-1 probability draft position `i` needs, `c` = the product of the positions kept before it. Default: tau at every
/// position. With `cum`: the first row (the cheapest to verify) needs `first`, later rows need a cumulative probability of `rest`.
fn gate_need(i: usize, c: f32, tau: f32, cum: Option<(f32, f32)>) -> f32 {
    match cum {
        None => tau,
        Some((a, _)) if i == 0 => a,
        Some((_, b)) => b / c,
    }
}

/// Leading draft positions the gate keeps.
fn gate_k(p: &[f32], tau: f32, cum: Option<(f32, f32)>) -> usize {
    let mut c = 1.0f32;
    for (i, &x) in p.iter().enumerate() {
        if x < gate_need(i, c, tau, cum) {
            return i;
        }
        c *= x;
    }
    p.len()
}

impl Ds41Engine {
    fn dsp_dense(
        &self,
        g: &DsparkGpu,
        d: &Dense,
        xq: *const c_void,
        y: *mut f32,
        ncols: usize,
    ) -> Result<()> {
        if d.ty == 12 {
            let kernel =
                g.q4.as_ref()
                    .ok_or_else(|| bad("missing DSpark dense Q4_K kernel".into()))?;
            return ck(
                unsafe {
                    (kernel.launch)(
                        d.w.p,
                        xq,
                        (d.n_in / 32) as c_int,
                        y,
                        d.n_out as c_int,
                        d.n_in as c_int,
                        d.n_out as c_int,
                        ncols as c_int,
                        self.s as _,
                    )
                },
                "talus_dspark_q4_dense_ld",
            );
        }
        // SAFETY: weight [n_out][n_in] of d, x ncols q8_1 columns, y [ncols][n_out].
        ck(
            unsafe {
                (self.lib.ds.dense_mmvq)(
                    d.ty,
                    d.w.p,
                    xq,
                    y,
                    d.n_in as c_int,
                    d.n_out as c_int,
                    ncols as c_int,
                    self.s as _,
                )
            },
            "talus_ds_dense_mmvq (dspark)",
        )
    }
    fn dsp_rms(&self, x: *const f32, w: &Dev, y: *mut f32, n: usize, rows: usize) -> Result<()> {
        // SAFETY: rows x n floats.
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
            "talus_ds_rms_mul (dspark)",
        )
    }

    /// Load the drafter (catalog checked by DsparkCatalog::open) onto the device.
    pub(super) fn dspark_load(&self, cat: &DsparkCatalog) -> Result<DsparkGpu> {
        let f = &cat.sidecar;
        let up = |name: &str| -> Result<Dev> {
            let b = f
                .tensor_bytes(name)
                .map_err(|e| bad(format!("DSpark {name}: {e}")))?;
            let d = Dev::new(b.len())?;
            h2d(d.p, b.as_ptr().cast(), b.len())?;
            Ok(d)
        };
        let q4 = cat
            .dense_q4
            .as_ref()
            .map(|_| DspQ4Kernel::load())
            .transpose()?;
        if let Some(overlay) = &cat.dense_q4 {
            eprintln!(
                "ds41 dspark: experimental Q4_K dense overlay, {} projections",
                overlay.tensors().len()
            );
        }
        let dense = |name: &str| -> Result<Dense> {
            let selected = cat
                .dense_q4
                .as_ref()
                .filter(|q4| q4.find_tensor(name).is_some())
                .unwrap_or(f);
            let t = selected
                .find_tensor(name)
                .ok_or_else(|| bad(format!("DSpark: no {name}")))?;
            let (n_in, n_out) = (t.dims[0] as usize, t.dims[1] as usize);
            let data = selected
                .tensor_bytes(name)
                .map_err(|e| bad(format!("DSpark {name}: {e}")))?;
            let w = Dev::new(data.len())?;
            h2d(w.p, data.as_ptr().cast(), data.len())?;
            Ok(Dense {
                w,
                ty: t.qtype as c_int,
                n_in,
                n_out,
                row_bytes: t.byte_size as usize / n_out,
                mmq: false,
            })
        };
        let bf16_to_f32 = |name: &str| -> Result<Dev> {
            let b = f
                .tensor_bytes(name)
                .map_err(|e| bad(format!("DSpark {name}: {e}")))?;
            let v: Vec<f32> = b
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect();
            let d = Dev::new(v.len() * 4)?;
            h2d(d.p, v.as_ptr().cast(), v.len() * 4)?;
            Ok(d)
        };
        let ef = std::fs::File::open(&cat.experts_path)
            .map_err(|e| bad(format!("DSpark experts: {e}")))?;
        let up_exp = |b: usize, k: usize| -> Result<(Dev, usize)> {
            let v = &cat.exp[b][k];
            let eb = (v[0].rows * v[0].row_bytes) as usize;
            for (e, s) in v.iter().enumerate() {
                if s.offset != v[0].offset + (e * eb) as u64 {
                    return Err(bad(format!(
                        "DSpark experts: block {b} kind {k} expert {e} not contiguous"
                    )));
                }
            }
            let keep = &cat.keep[b];
            let mut buf = vec![0u8; eb * keep.len()];
            if keep.len() == DSP_EXPERTS {
                ef.read_exact_at(&mut buf, v[0].offset)
                    .map_err(|e| bad(format!("DSpark experts read: {e}")))?;
            } else {
                for (c, &e) in buf.chunks_exact_mut(eb).zip(keep) {
                    ef.read_exact_at(c, v[e].offset)
                        .map_err(|e| bad(format!("DSpark experts read: {e}")))?;
                }
            }
            let d = Dev::new(buf.len())?;
            h2d(d.p, buf.as_ptr().cast(), buf.len())?;
            Ok((d, eb))
        };
        let mut blk = Vec::new();
        let (mut eb_gu, mut eb_d) = (0, 0);
        for b in 0..DSP_BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}");
            let (wg, e1) = up_exp(b, 0)?;
            let (wu, _) = up_exp(b, 1)?;
            let (wd, e2) = up_exp(b, 2)?;
            eb_gu = e1;
            eb_d = e2;
            blk.push(DBlock {
                attn_norm: up(&n("attn_norm.weight"))?,
                q_a: dense(&n("attn_q_a.weight"))?,
                q_a_norm: up(&n("attn_q_a_norm.weight"))?,
                q_b: dense(&n("attn_q_b.weight"))?,
                kv: dense(&n("attn_kv.weight"))?,
                kv_norm: up(&n("attn_kv_a_norm.weight"))?,
                sinks: up(&n("attn_sinks.weight"))?,
                out_a: dense(&n("attn_output_a.weight"))?,
                out_b: dense(&n("attn_output_b.weight"))?,
                ffn_norm: up(&n("ffn_norm.weight"))?,
                router: bf16_to_f32(&n("ffn_gate_inp.weight"))?,
                bias: {
                    // experts that are not loaded get -inf: the router (score + bias) never ranks them
                    let raw = f
                        .tensor_bytes(&n("exp_probs_b.bias"))
                        .map_err(|e| bad(format!("DSpark bias: {e}")))?;
                    let mut v: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    for (x, &s) in v
                        .iter_mut()
                        .zip(&super::super::dspark::keep_slots(&cat.keep[b]))
                    {
                        if s < 0 {
                            *x = f32::NEG_INFINITY;
                        }
                    }
                    let d = Dev::new(v.len() * 4)?;
                    h2d(d.p, v.as_ptr().cast(), v.len() * 4)?;
                    d
                },
                slot: super::super::dspark::keep_slots(&cat.keep[b]),
                shg: dense(&n("ffn_gate_shexp.weight"))?,
                shu: dense(&n("ffn_up_shexp.weight"))?,
                shd: dense(&n("ffn_down_shexp.weight"))?,
                // [fn, base, scale]: hc_mixes_p's order
                hc_attn: [
                    up(&n("hc_attn_fn.weight"))?,
                    up(&n("hc_attn_base.weight"))?,
                    up(&n("hc_attn_scale.weight"))?,
                ],
                hc_ffn: [
                    up(&n("hc_ffn_fn.weight"))?,
                    up(&n("hc_ffn_base.weight"))?,
                    up(&n("hc_ffn_scale.weight"))?,
                ],
                wg,
                wu,
                wd,
                ring: Dev::new(DSP_WIN * LAT * 2)?,
            });
        }
        let mk1 = f
            .tensor_bytes("markov_w1.weight")
            .map_err(|e| bad(format!("DSpark markov_w1: {e}")))?;
        let mk_w1: Vec<u16> = mk1
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let r = DSP_BS;
        let k = DSP_EXPERTS_USED;
        let mixes = || -> Result<[Dev; 4]> {
            Ok([
                Dev::new(24 * 4)?,
                Dev::new(HC * 4)?,
                Dev::new(HC * 4)?,
                Dev::new(HC * HC * 4)?,
            ])
        };
        let pre0 = Dev::new(HC * 4)?;
        h2d(pre0.p, [1.0f32, 0.0, 0.0, 0.0].as_ptr().cast(), HC * 4)?;
        // device confidence gate: the legacy sidecar path, or TALUS_DS_DSPARK_DEVICE_GATE=1 (the ds profiles) for the
        // folded entry
        let device_gate = match std::env::var("TALUS_DS_DSPARK_DEVICE_GATE_LIB") {
            Ok(path) => Some(DspDeviceGate::load(Some(path))?),
            Err(_)
                if std::env::var("TALUS_DS_DSPARK_DEVICE_GATE").is_ok_and(|v| v.trim() == "1") =>
            {
                Some(DspDeviceGate::load(None)?)
            }
            Err(_) => None,
        };
        let q2 = (cat.exp_ggml == 10).then(DspQ2Kernel::load).transpose()?;
        let g = DsparkGpu {
            blk,
            fc: dense("fc.weight")?,
            enc_norm: up("enc.output_norm.weight")?,
            out_norm: up("output_norm.weight")?,
            mk_w2: up("markov_w2.weight")?,
            mk_w1,
            exp_ty: cat.exp_ggml as c_int,
            q2,
            eb_gu,
            eb_d,
            pushed: Cell::new(0),
            ring_pos: RefCell::new(vec![-1; DSP_WIN]),
            cap: DspCap::new(cat.target_layers.clone())?,
            tau: std::env::var("TALUS_DS_DSPARK_TAU")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0.68),
            cum: std::env::var("TALUS_DS_DSPARK_CUM")
                .ok()
                .and_then(|v| parse_cum(&v)),
            min_ring: std::env::var("TALUS_DS_DSPARK_MIN_RING")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(16)
                .clamp(1, DSP_WIN),
            st: Cell::new([0; 5]),
            st_ms: Cell::new(0.0),
            khist: Cell::new([0; 6]),
            early: std::env::var("TALUS_DS_DSPARK_EARLY").ok().as_deref() == Some("1"),
            early_n: Cell::new([0; 2]),
            early_buf: RefCell::new(Vec::new()),
            decisions: Cell::new(0xcbf29ce484222325),
            device_gate,
            q4,
            backoff: std::env::var("TALUS_DS_DSPARK_BACKOFF")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0),
            bo_max: std::env::var("TALUS_DS_DSPARK_BACKOFF_MAX")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(8u32)
                .max(1),
            bo_fail: Cell::new(0),
            bo_skip: Cell::new(0),
            bo_skipped: Cell::new(0),
            xa: Dev::new(r * HC * N * 4)?,
            xb: Dev::new(r * HC * N * 4)?,
            xin: Dev::new(r * N * 4)?,
            xq: Dev::new(q8b(NH * LAT, r).max(q8b(15360, 1)))?,
            hq: Dev::new(q8b(FF, r * k))?,
            qa: Dev::new(r * QL * 4)?,
            qr: Dev::new(r * QL * 4)?,
            qb: Dev::new(r * NH * LAT * 4)?,
            kvb: Dev::new(r * LAT * 4)?,
            kbuf: Dev::new(NKV * LAT * 2)?,
            mask: Dev::new(NKV * 2)?,
            fao: Dev::new(r * NH * LAT * 4)?,
            der: Dev::new(r * NH * LAT * 4)?,
            wo: Dev::new(r * OG * OL * 4)?,
            ao: Dev::new(r * N * 4)?,
            lg: Dev::new(r * DSP_EXPERTS * 4)?,
            ids6: Dev::new(r * 6 * 4)?,
            w6: Dev::new(r * 6 * 4)?,
            ids3: Dev::new(r * k * 4)?,
            w3: Dev::new(r * k * 4)?,
            yg: Dev::new(r * k * FF * 4)?,
            yu: Dev::new(r * k * FF * 4)?,
            hh: Dev::new(r * k * FF * 4)?,
            yd: Dev::new(r * k * N * 4)?,
            sg: Dev::new(r * FF * 4)?,
            su: Dev::new(r * FF * 4)?,
            sh: Dev::new(r * FF * 4)?,
            so: Dev::new(r * N * 4)?,
            moe: Dev::new(r * N * 4)?,
            fo: Dev::new(r * N * 4)?,
            amix: (0..r).map(|_| mixes()).collect::<Result<_>>()?,
            fmix: (0..r).map(|_| mixes()).collect::<Result<_>>()?,
            pre0,
            hpre: Dev::new(r * N * 4)?,
            base: Dev::new(r * NV * 4)?,
            mkv: Dev::new(MK * 4)?,
            mko: Dev::new(NV * 4)?,
            mh: Dev::new(3 * N * 4)?,
            mx0: Dev::new(N * 4)?,
            mx: Dev::new(N * 4)?,
            kvp: Dev::new(LAT * 4)?,
            scr: Dev::new(NH * (LAT + 2) * 4 * 4 + 64)?,
        };
        sync(self.s)?;
        Ok(g)
    }

    /// Ring push of one target position: mh = the hc-mean input residual of target layers 37 / 38 / 39, [3][5120].
    pub(super) fn dspark_push(&self, g: &DsparkGpu, mh: &[f32], pos: usize) -> Result<()> {
        h2d(g.mh.p, mh.as_ptr().cast(), 3 * N * 4)?;
        self.dspark_push_dev(g, g.mh.f(), pos)
    }

    /// `dspark_push` from a device buffer [3][5120].
    pub(super) fn dspark_push_dev(&self, g: &DsparkGpu, mh: *const f32, pos: usize) -> Result<()> {
        self.q8(mh, g.xq.p, 3 * N, 1)?;
        self.dsp_dense(g, &g.fc, g.xq.p, g.mx0.f(), 1)?;
        self.dsp_rms(g.mx0.f(), &g.enc_norm, g.mx.f(), N, 1)?;
        self.q8(g.mx.f(), g.xq.p, N, 1)?;
        for b in &g.blk {
            self.dsp_dense(g, &b.kv, g.xq.p, g.kvp.f(), 1)?;
            self.dsp_rms(g.kvp.f(), &b.kv_norm, g.kvp.f(), LAT, 1)?;
            self.rope_bp(0, g.kvp.f(), g.kvp.f(), LAT, 1, LAT - NROT, pos, 1, 0, true)?;
            self.f16(g.kvp.f(), b.ring.at((pos % DSP_WIN) * LAT * 2), LAT)?;
        }
        g.pushed.set(g.pushed.get() + 1);
        g.ring_pos.borrow_mut()[pos % DSP_WIN] = pos as i64;
        Ok(())
    }

    /// Forget the ring (a new sequence, or the position moved backwards).
    pub(super) fn dspark_reset(&self, g: &DsparkGpu) {
        g.pushed.set(0);
        g.ring_pos.borrow_mut().iter_mut().for_each(|p| *p = -1);
        g.bo_fail.set(0);
        g.bo_skip.set(0);
    }

    /// P1b: capture the hc-mean of a target layer-input residual x [hc][n] into dst [n] (reads x only).
    pub(super) fn dspark_capture(&self, g: &DspCap, x: *const f32, dst: *mut f32) -> Result<()> {
        self.hc_pre(x, g.quarter.f(), dst)
    }

    /// The capture buffers this engine fills (its drafter's, or a worker stage's own).
    pub(super) fn dsp_cap(&self) -> Option<&DspCap> {
        self.dsp.as_ref().map(|g| &g.cap).or(self.cap_only.as_ref())
    }

    /// Captured decode row / verify rows 0..r / prefill positions (cap_pf ring) to (`up` false) or from the device.
    pub(super) fn dsp_cap_xfer(&self, at: CapAt, buf: &mut [f32], up: bool) -> Result<()> {
        let g = self
            .dsp_cap()
            .ok_or_else(|| bad("DSpark capture: no buffers".into()))?;
        sync(self.s)?;
        for (i, row) in buf.chunks_exact_mut(CAP_ROW).enumerate() {
            let d: *mut f32 = match at {
                CapAt::Dec => g.cap_dec.f(),
                CapAt::Ver => g.cap_ver.f().wrapping_add(i * CAP_ROW),
                CapAt::Pf(p) => g.cap_pf.f().wrapping_add(((p + i) % DSP_WIN) * CAP_ROW),
            };
            if up {
                h2d(d.cast(), row.as_ptr().cast(), CAP_ROW * 4)?;
            } else {
                d2h(row.as_mut_ptr().cast(), d.cast_const().cast(), CAP_ROW * 4)?;
            }
        }
        Ok(())
    }
    pub(super) fn dsp_cap_dec(g: &DspCap, j: usize) -> *mut f32 {
        g.cap_dec.f().wrapping_add(j * N)
    }
    pub(super) fn dsp_cap_ver(g: &DspCap, row: usize, j: usize) -> *mut f32 {
        g.cap_ver.f().wrapping_add((row * 3 + j) * N)
    }
    pub(super) fn dsp_cap_pf(g: &DspCap, pos: usize, j: usize) -> *mut f32 {
        g.cap_pf.f().wrapping_add(((pos % DSP_WIN) * 3 + j) * N)
    }
    pub(super) fn dsp_push_dec(&self, g: &DsparkGpu, pos: usize) -> Result<()> {
        if super::super::pld::DSP_PAUSE.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        self.dspark_push_dev(g, g.cap.cap_dec.f(), pos)
    }
    pub(super) fn dsp_push_ver(&self, g: &DsparkGpu, row: usize, pos: usize) -> Result<()> {
        if super::super::pld::DSP_PAUSE.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        self.dspark_push_dev(g, g.cap.cap_ver.f().wrapping_add(row * 3 * N), pos)
    }
    pub(super) fn dsp_push_pf(&self, g: &DsparkGpu, pos: usize) -> Result<()> {
        self.dspark_push_dev(
            g,
            g.cap.cap_pf.f().wrapping_add((pos % DSP_WIN) * 3 * N),
            pos,
        )
    }

    /// P2: up to `kmax` gated drafts after `tok` (the next input, at position self.pos): the leading draft tokens whose
    /// top-1 probability is >= tau. Empty when off, when the ring holds < min_ring in-window positions, or when the gate
    /// keeps 0. The drafter never touches the target's state, so the verify that follows decides every token as before.
    pub fn dspark_propose(&mut self, tok: u32, kmax: usize) -> Result<Vec<u32>> {
        let Some(g) = self.dsp.take() else {
            return Ok(Vec::new());
        };
        let r = (|| -> Result<Vec<u32>> {
            if kmax == 0 || self.pos == 0 {
                return Ok(Vec::new());
            }
            if g.bo_skip.get() > 0 {
                g.bo_skip.set(g.bo_skip.get() - 1);
                g.bo_skipped.set(g.bo_skipped.get() + 1);
                return Ok(Vec::new());
            }
            let start = self.pos - 1;
            let valid = g
                .ring_pos
                .borrow()
                .iter()
                .filter(|&&p| p >= 0 && p as usize <= start && start - (p as usize) < DSP_WIN)
                .count();
            if valid < g.min_ring {
                return Ok(Vec::new());
            }
            let t = Instant::now();
            let (d, p) = self.dspark_draft(&g, tok, start, g.early.then_some((g.tau, kmax)))?;
            let k = gate_k(&p, g.tau, g.cum).min(kmax);
            let mut st = g.st.get();
            st[0] += 1;
            st[1] += (k == 0) as u64;
            st[2] += k as u64;
            g.st.set(st);
            let mut kh = g.khist.get();
            kh[k.min(5)] += 1;
            g.khist.set(kh);
            g.st_ms.set(g.st_ms.get() + t.elapsed().as_secs_f64() * 1e3);
            if k == 0 {
                g.bo_failed();
            }
            Ok(d[..k].to_vec())
        })();
        self.dsp = Some(g);
        r
    }

    /// P2: the verify of a DSpark draft accepted `a` tokens.
    pub fn dspark_note(&self, a: usize) {
        if let Some(g) = &self.dsp {
            let mut st = g.st.get();
            st[3] += a as u64;
            st[4] += 1;
            g.st.set(st);
            if a == 0 {
                g.bo_failed();
            } else {
                g.bo_fail.set(0);
            }
        }
    }

    /// One stderr line of DSpark stats (None when off).
    pub fn dspark_line(&self) -> Option<String> {
        let g = self.dsp.as_ref()?;
        let st = g.st.get();
        Some(format!(
            "ds41 dspark: tau {} | {} passes ({:.2} ms each), k = 0 on {}, k hist {:?} | {} drafted, {} accepted in {} verifies ({:.2} / verify, {:.1} % of drafted) | ring {} pushed",
            g.tau,
            st[0],
            g.st_ms.get() / st[0].max(1) as f64,
            st[1],
            g.khist.get(),
            st[2],
            st[3],
            st[4],
            st[3] as f64 / st[4].max(1) as f64,
            100.0 * st[3] as f64 / st[2].max(1) as f64,
            g.pushed.get()
        ) + &if g.backoff > 0 {
            format!(
                " | backoff {} max {}: {} proposals skipped",
                g.backoff,
                g.bo_max,
                g.bo_skipped.get()
            )
        } else {
            String::new()
        } + &if g.early {
            let n = g.early_n.get();
            let device = g.device_gate.as_ref().map_or(String::new(), |gate| {
                let [device, fallback] = gate.reads.get();
                format!(" | device confidence {device} device, {fallback} exact host fallback")
            });
            format!(" | early: {} positions evaluated, {} skipped | draft-decision-fnv {:016x}{device}", n[0], n[1], g.decisions.get())
        } else {
            String::new()
        } + &g
            .cum
            .map_or(String::new(), |(a, b)| format!(" | cum {a},{b}")))
    }

    pub fn dspark_on(&self) -> bool {
        self.dsp.is_some()
    }

    fn dsp_embed(&self, toks: &[u32], dst: &Dev) -> Result<()> {
        let te = self.tok_embd.clone();
        let rb = te.row_bytes() as usize;
        let mut row = vec![0u8; rb];
        for (i, &tok) in toks.iter().enumerate() {
            read_loc(
                &self.files,
                &self.cat,
                &te,
                tok as u64 * rb as u64,
                &mut row,
            )?;
            let e = deq::dequant(te.ty, &row, N);
            let x: Vec<f32> = (0..HC).flat_map(|_| e.iter().copied()).collect();
            h2d(dst.at(i * HC * N * 4), x.as_ptr().cast(), x.len() * 4)?;
        }
        Ok(())
    }

    fn dsp_attn(&self, g: &DsparkGpu, b: &DBlock, start: usize) -> Result<()> {
        let r = DSP_BS;
        let xr = |d: &Dev, i: usize, w: usize| d.f().wrapping_add(i * w);
        self.q8(g.xin.f(), g.xq.p, N, r)?;
        self.dsp_dense(g, &b.q_a, g.xq.p, g.qa.f(), r)?;
        self.dsp_dense(g, &b.kv, g.xq.p, g.kvb.f(), r)?;
        self.dsp_rms(g.qa.f(), &b.q_a_norm, g.qr.f(), QL, r)?;
        self.dsp_rms(g.kvb.f(), &b.kv_norm, g.kvb.f(), LAT, r)?;
        self.q8(g.qr.f(), g.xq.p, QL, r)?;
        self.dsp_dense(g, &b.q_b, g.xq.p, g.qb.f(), r)?;
        self.rope_bp(
            0,
            g.qb.f(),
            g.qb.f(),
            LAT,
            r * NH,
            LAT - NROT,
            start + 1,
            NH,
            1,
            true,
        )?;
        self.rope_bp(
            0,
            g.kvb.f(),
            g.kvb.f(),
            LAT,
            r,
            LAT - NROT,
            start + 1,
            1,
            1,
            true,
        )?;
        // K = V = [ring (DSP_WIN) | block kv (5)], rows past that masked
        d2d_async(g.kbuf.p, b.ring.p, DSP_WIN * LAT * 2, self.s)?;
        self.f16(g.kvb.f(), g.kbuf.at(DSP_WIN * LAT * 2), r * LAT)?;
        let rp = g.ring_pos.borrow();
        let ok = |i: usize| {
            if i < DSP_WIN {
                let p = rp[i];
                p >= 0 && p as usize <= start && start - (p as usize) < DSP_WIN
            } else {
                i < DSP_WIN + r
            }
        };
        let m: Vec<u16> = (0..NKV).map(|i| if ok(i) { 0 } else { 0xFC00 }).collect();
        drop(rp);
        h2d(g.mask.p, m.as_ptr().cast(), NKV * 2)?;
        for i in 0..r {
            // SAFETY: q [64][512], K / V [192][512] f16, mask [192], out [64][512], scratch for pb 1.
            ck(
                unsafe {
                    (self.lib.ds.fa_decode)(
                        xr(&g.qb, i, NH * LAT),
                        g.kbuf.p,
                        g.mask.p,
                        b.sinks.f(),
                        xr(&g.fao, i, NH * LAT),
                        NH as c_int,
                        NKV as c_int,
                        1.0 / (LAT as f32).sqrt(),
                        1,
                        g.scr.f(),
                        self.s as _,
                    )
                },
                "talus_ds_fa_decode (dspark)",
            )?;
        }
        self.rope_bp(
            0,
            g.fao.f(),
            g.der.f(),
            LAT,
            r * NH,
            LAT - NROT,
            start + 1,
            NH,
            1,
            false,
        )?;
        self.q8(g.der.f(), g.xq.p, NH * LAT, r)?;
        let gin = NH * LAT / OG;
        for gi in 0..OG {
            if b.out_a.ty == 12 {
                let kernel =
                    g.q4.as_ref()
                        .ok_or_else(|| bad("missing DSpark dense Q4_K kernel".into()))?;
                ck(
                    unsafe {
                        (kernel.launch)(
                            b.out_a.w.at(gi * OL * b.out_a.row_bytes),
                            g.xq.at(gi * (gin / 32) * 36),
                            (NH * LAT / 32) as c_int,
                            g.wo.f().add(gi * OL),
                            (OG * OL) as c_int,
                            gin as c_int,
                            OL as c_int,
                            r as c_int,
                            self.s as _,
                        )
                    },
                    "talus_dspark_q4_dense_ld (out_a)",
                )?;
                continue;
            }
            // SAFETY: group gi's rows of out_a, x columns of nh lat / 32 blocks, y [r][OG OL].
            ck(
                unsafe {
                    (self.lib.ds.dense_mmvq_ld)(
                        b.out_a.ty,
                        b.out_a.w.at(gi * OL * b.out_a.row_bytes),
                        g.xq.at(gi * (gin / 32) * 36),
                        (NH * LAT / 32) as c_int,
                        g.wo.f().add(gi * OL),
                        (OG * OL) as c_int,
                        gin as c_int,
                        OL as c_int,
                        r as c_int,
                        self.s as _,
                    )
                },
                "talus_ds_dense_mmvq_ld (dspark out_a)",
            )?;
        }
        self.q8(g.wo.f(), g.xq.p, OG * OL, r)?;
        self.dsp_dense(g, &b.out_b, g.xq.p, g.ao.f(), r)
    }

    fn dsp_moe(&self, g: &DsparkGpu, b: &DBlock) -> Result<()> {
        let (r, k) = (DSP_BS, DSP_EXPERTS_USED);
        // SAFETY: router W f32 [128][5120], x [r][5120], outputs sized at load.
        ck(
            unsafe {
                (self.lib.ds.router)(
                    b.router.f(),
                    b.bias.f(),
                    g.xin.f(),
                    N as c_int,
                    DSP_EXPERTS as c_int,
                    r as c_int,
                    N as c_int,
                    6,
                    self.hp.w_scale,
                    g.lg.f(),
                    g.ids6.i(),
                    g.w6.f(),
                    self.s as _,
                )
            },
            "talus_ds_router (dspark)",
        )?;
        sync(self.s)?;
        let mut i6 = vec![0i32; r * 6];
        let mut w6 = vec![0f32; r * 6];
        d2h(i6.as_mut_ptr().cast(), g.ids6.p, r * 6 * 4)?;
        d2h(w6.as_mut_ptr().cast(), g.w6.p, r * 6 * 4)?;
        let mut i3 = vec![0i32; r * k];
        let mut w3 = vec![0f32; r * k];
        for t in 0..r {
            // the kernel's top 6 are in descending (score + bias) order: the first 3 are the drafter's top 3; its weights
            // are p / sum6 * scale, so p / sum3 * scale = w6 * scale / sum(w6[..3])
            let s3: f32 = w6[t * 6..t * 6 + k].iter().sum();
            for j in 0..k {
                // the router ranks only loaded experts (the others' bias is -inf)
                let e = i6[t * 6 + j];
                i3[t * k + j] = b.slot.get(e as usize).copied().unwrap_or(-1);
                if i3[t * k + j] < 0 {
                    return Err(bad(format!("DSpark: expert {e} routed but not loaded")));
                }
                w3[t * k + j] = w6[t * 6 + j] * self.hp.w_scale / s3;
            }
        }
        h2d(g.ids3.p, i3.as_ptr().cast(), r * k * 4)?;
        h2d(g.w3.p, w3.as_ptr().cast(), r * k * 4)?;
        self.q8(g.xin.f(), g.xq.p, N, r)?;
        // SAFETY: r k slots of ids3, x rows r (x_group k), outputs [r k][ff].
        unsafe {
            ck(
                (g.q2.as_ref().map_or(self.lib.ds.mmvq_ids_g, |q2| q2.launch))(
                    g.exp_ty,
                    b.wg.p,
                    g.eb_gu,
                    g.ids3.i(),
                    (r * k) as c_int,
                    g.xq.p,
                    k as c_int,
                    g.yg.f(),
                    N as c_int,
                    FF as c_int,
                    self.s as _,
                    b.wu.p,
                    g.yu.f(),
                    -1,
                ),
                "talus_ds_mmvq_ids_g (dspark)",
            )?;
            ck(
                (self.lib.ds.swiglu_clamp)(
                    g.yg.f(),
                    g.yu.f(),
                    g.hh.f(),
                    (r * k * FF) as c_int,
                    CLAMP,
                    self.s as _,
                ),
                "swiglu (dspark)",
            )?;
        }
        self.q8(g.hh.f(), g.hq.p, FF, r * k)?;
        // Q2_K uses the same grouped kernel with one distinct activation per slot.
        if let Some(q2) = &g.q2 {
            unsafe {
                ck(
                    (q2.launch)(
                        g.exp_ty,
                        b.wd.p,
                        g.eb_d,
                        g.ids3.i(),
                        (r * k) as c_int,
                        g.hq.p,
                        1,
                        g.yd.f(),
                        FF as c_int,
                        N as c_int,
                        self.s as _,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        -1,
                    ),
                    "DSpark Q2_K grouped down (one input per slot)",
                )?;
            }
        } else {
            // SAFETY: as above, x per slot.
            unsafe {
                ck(
                    (self.lib.ds.mmvq_ids)(
                        g.exp_ty,
                        b.wd.p,
                        g.eb_d,
                        g.ids3.i(),
                        (r * k) as c_int,
                        g.hq.p,
                        true,
                        g.yd.f(),
                        FF as c_int,
                        N as c_int,
                        self.s as _,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        -1,
                    ),
                    "talus_ds_mmvq_ids down (dspark)",
                )?;
            }
        }
        self.dsp_dense(g, &b.shg, g.xq.p, g.sg.f(), r)?;
        self.dsp_dense(g, &b.shu, g.xq.p, g.su.f(), r)?;
        // SAFETY: r ff floats each.
        unsafe {
            ck(
                (self.lib.ds.swiglu_clamp)(
                    g.sg.f(),
                    g.su.f(),
                    g.sh.f(),
                    (r * FF) as c_int,
                    CLAMP,
                    self.s as _,
                ),
                "swiglu sh (dspark)",
            )?;
        }
        self.q8(g.sh.f(), g.hq.p, FF, r)?;
        self.dsp_dense(g, &b.shd, g.hq.p, g.so.f(), r)?;
        // SAFETY: y [r k][n], w [r k], sh [r][n], out [r][n].
        ck(
            unsafe {
                (self.lib.ds.moe_combine)(
                    g.yd.f(),
                    g.w3.f(),
                    g.so.f(),
                    g.moe.f(),
                    g.fo.f(),
                    r as c_int,
                    N as c_int,
                    k as c_int,
                    self.s as _,
                )
            },
            "talus_ds_moe_combine (dspark)",
        )
    }

    /// One draft pass: 5 tokens after `tok_next` (the target's token at position start + 1) and each one's top-1
    /// probability. Needs >= DSP_WIN pushed positions.
    pub(super) fn dspark_draft(
        &self,
        g: &DsparkGpu,
        tok_next: u32,
        start: usize,
        early: Option<(f32, usize)>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let r = DSP_BS;
        let mut toks = vec![tok_next];
        toks.extend(std::iter::repeat_n(DSP_NOISE, r - 1));
        self.dsp_embed(&toks, &g.xa)?;
        let row = |d: &Dev, i: usize| d.f().wrapping_add(i * HC * N);
        let xr = |d: &Dev, i: usize, w: usize| d.f().wrapping_add(i * w);
        let (mut cur, mut nxt) = (&g.xa, &g.xb);
        for (s, b) in g.blk.iter().enumerate() {
            for i in 0..r {
                let m = &g.amix[i];
                self.hc_mixes_p(
                    row(cur, i),
                    &b.hc_attn,
                    [m[0].f(), m[1].f(), m[2].f(), m[3].f()],
                )?;
                let pre = if s == 0 { g.pre0.f() } else { g.fmix[i][1].f() };
                self.hc_pre(row(cur, i), pre, xr(&g.hpre, i, N))?;
            }
            self.dsp_rms(g.hpre.f(), &b.attn_norm, g.xin.f(), N, r)?;
            self.dsp_attn(g, b, start)?;
            for i in 0..r {
                self.hc_post_p(
                    xr(&g.ao, i, N),
                    row(cur, i),
                    g.amix[i][2].f(),
                    g.amix[i][3].f(),
                    row(nxt, i),
                )?;
            }
            std::mem::swap(&mut cur, &mut nxt);
            for i in 0..r {
                let m = &g.fmix[i];
                self.hc_mixes_p(
                    row(cur, i),
                    &b.hc_ffn,
                    [m[0].f(), m[1].f(), m[2].f(), m[3].f()],
                )?;
                self.hc_pre(row(cur, i), g.amix[i][1].f(), xr(&g.hpre, i, N))?;
            }
            self.dsp_rms(g.hpre.f(), &b.ffn_norm, g.xin.f(), N, r)?;
            self.dsp_moe(g, b)?;
            for i in 0..r {
                self.hc_post_p(
                    xr(&g.fo, i, N),
                    row(cur, i),
                    g.fmix[i][2].f(),
                    g.fmix[i][3].f(),
                    row(nxt, i),
                )?;
            }
            std::mem::swap(&mut cur, &mut nxt);
        }
        for i in 0..r {
            self.hc_pre(row(cur, i), g.fmix[i][1].f(), xr(&g.hpre, i, N))?;
        }
        self.dsp_rms(g.hpre.f(), &g.out_norm, g.xin.f(), N, r)?;
        self.q8(g.xin.f(), g.xq.p, N, r)?;
        self.dsp_dense(g, &self.output, g.xq.p, g.base.f(), r)?;
        sync(self.s)?;
        let mut out = vec![tok_next];
        let mut prob = Vec::with_capacity(r);
        if let Some((tau, kmax)) = early {
            // the gate keeps the leading positions with p >= tau (at most kmax): nothing after the first failure is used
            let mut buf = g.early_buf.borrow_mut();
            buf.resize(2 * NV, 0.0);
            let (l, mk) = buf.split_at_mut(NV);
            let mut c = 1.0f32;
            for i in 0..r.min(kmax) {
                let need = gate_need(i, c, tau, g.cum);
                let base = g.base.at(i * NV * 4);
                let (bi, p) =
                    if let Some(device) = g.device_gate.as_ref().filter(|_| g.cum.is_none()) {
                        self.dsp_markov_device(g, out[i])?;
                        match device.read(base, g.mko.p, self.s as _, need)? {
                            Some(result) => result,
                            None => {
                                d2h(l.as_mut_ptr().cast(), base, NV * 4)?;
                                d2h(mk.as_mut_ptr().cast(), g.mko.p, NV * 4)?;
                                let (bi, best) = argmax_sum(l, mk);
                                (bi, top1_prob(l, best, Some(need)))
                            }
                        }
                    } else {
                        d2h(l.as_mut_ptr().cast(), base, NV * 4)?;
                        self.dsp_markov(g, out[i], mk)?;
                        let (bi, best) = argmax_sum(l, mk);
                        (bi, top1_prob(l, best, Some(need)))
                    };
                let decision = ((bi as u64) << 1) | u64::from(p >= need);
                g.decisions
                    .set((g.decisions.get() ^ decision).wrapping_mul(0x100000001b3));
                prob.push(p);
                out.push(bi as u32);
                if p < need {
                    break;
                }
                c *= p;
            }
            let n = g.early_n.get();
            g.early_n
                .set([n[0] + prob.len() as u64, n[1] + (r - prob.len()) as u64]);
            return Ok((out[1..].to_vec(), prob));
        }
        let mut base = vec![0f32; r * NV];
        d2h(base.as_mut_ptr().cast(), g.base.p, r * NV * 4)?;
        let mut mk = vec![0f32; NV];
        for i in 0..r {
            self.dsp_markov(g, out[i], &mut mk)?;
            let l = &mut base[i * NV..(i + 1) * NV];
            let (bi, best) = argmax_sum(l, &mk);
            prob.push(top1_prob(l, best, None));
            out.push(bi as u32);
        }
        Ok((out[1..].to_vec(), prob))
    }

    /// The Markov row of token `t` (markov_w2 x markov_w1[t]) into the host row `mk` [NV].
    fn dsp_markov(&self, g: &DsparkGpu, t: u32, mk: &mut [f32]) -> Result<()> {
        self.dsp_markov_device(g, t)?;
        sync(self.s)?;
        d2h(mk.as_mut_ptr().cast(), g.mko.p, NV * 4)
    }

    fn dsp_markov_device(&self, g: &DsparkGpu, t: u32) -> Result<()> {
        let e = t as usize * MK;
        let m: Vec<f32> = g.mk_w1[e..e + MK]
            .iter()
            .map(|&h| f32::from_bits((h as u32) << 16))
            .collect();
        h2d(g.mkv.p, m.as_ptr().cast(), MK * 4)?;
        self.bf(&g.mk_w2, g.mkv.f(), g.mko.f(), MK, NV)
    }

    /// `--dspark-replay`: drafts over recorded target hiddens (TALUS_DS_MTP_TRACE `<p>.f32` + `<p>.json` pairs),
    /// dspark_probe2.py's loop (ring push of every traced position, a draft once the ring holds DSP_WIN, compared with the
    /// traced next 5 tokens). Writes `out` in dspark_probe2's JSON (passes = [accepted, [[top1 prob, 0, 0] x 5]]) plus
    /// drafts and timings, for dspark_gate.py and the parity compare. `max` caps passes per trace (0 = all).
    pub fn dspark_replay(
        &mut self,
        sidecar: &Path,
        experts: &Path,
        traces: &[PathBuf],
        out: &Path,
        max: usize,
    ) -> Result<()> {
        let cat = DsparkCatalog::open(sidecar, experts)?;
        eprintln!("ds41 dspark: {}", cat.summary());
        let t0 = Instant::now();
        let g = self.dspark_load(&cat)?;
        eprintln!("ds41 dspark: loaded in {:.1} s", t0.elapsed().as_secs_f64());
        let mut res = serde_json::Map::new();
        for tp in traces {
            let mut jp = tp.as_os_str().to_owned();
            jp.push(".json");
            let mut fp = tp.as_os_str().to_owned();
            fp.push(".f32");
            let meta: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&jp)
                    .map_err(|e| bad(format!("{}: {e}", Path::new(&jp).display())))?,
            )
            .map_err(|e| bad(format!("trace json: {e}")))?;
            let pos: Vec<usize> = meta["pos"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default();
            let tok: Vec<u32> = meta["tok"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as u32)
                        .collect()
                })
                .unwrap_or_default();
            let raw = std::fs::read(&fp)
                .map_err(|e| bad(format!("{}: {e}", Path::new(&fp).display())))?;
            let h: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if h.len() != tok.len() * 3 * N || pos.len() != tok.len() {
                return Err(bad(format!(
                    "trace {}: {} floats for {} tokens",
                    tp.display(),
                    h.len(),
                    tok.len()
                )));
            }
            for b in &g.blk {
                memset(b.ring.p, 0, DSP_WIN * LAT * 2)?;
            }
            self.dspark_reset(&g);
            let (mut passes, mut drafts, mut tdraft, mut tpush) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for t in 0..tok.len() {
                let tp0 = Instant::now();
                self.dspark_push(&g, &h[t * 3 * N..(t + 1) * 3 * N], pos[t])?;
                sync(self.s)?;
                tpush.push(tp0.elapsed().as_secs_f64() * 1e3);
                if g.pushed.get() < DSP_WIN || t + 1 >= tok.len() {
                    continue;
                }
                if max > 0 && passes.len() >= max {
                    break;
                }
                let refs = &tok[(t + 2).min(tok.len())..(t + 2 + DSP_BS).min(tok.len())];
                let td = Instant::now();
                let (d, p) = self.dspark_draft(&g, tok[t + 1], pos[t], None)?;
                tdraft.push(td.elapsed().as_secs_f64() * 1e3);
                if refs.len() == DSP_BS {
                    let m = d.iter().zip(refs).take_while(|(a, b)| a == b).count();
                    passes.push(serde_json::json!([
                        m,
                        p.iter()
                            .map(|&x| serde_json::json!([x, 0.0, 0.0]))
                            .collect::<Vec<_>>()
                    ]));
                    drafts.push(serde_json::json!([t, d]));
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
            };
            let name = tp
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let acc: f64 = passes.iter().filter_map(|p| p[0].as_u64()).sum::<u64>() as f64
                / passes.len().max(1) as f64;
            let (md, mp) = (med(&mut tdraft), med(&mut tpush));
            eprintln!("ds41 dspark replay {name}: {} passes, mean accepted {acc:.3}, draft {md:.2} ms / pass (median), push {mp:.3} ms / position", passes.len());
            res.insert(name, serde_json::json!({"passes": passes, "drafts": drafts, "ms_draft_median": md, "ms_push_median": mp}));
        }
        std::fs::write(
            out,
            serde_json::to_string(&serde_json::Value::Object(res)).unwrap(),
        )
        .map_err(|e| bad(format!("{}: {e}", out.display())))?;
        eprintln!("ds41 dspark: wrote {}", out.display());
        Ok(())
    }
}

impl DsparkGpu {
    /// P4: one failed DSpark attempt (gate k = 0, or a verify that accepted 0); arms the skip window once the streak
    /// reaches `backoff` (no-op when the back-off is off).
    fn bo_failed(&self) {
        if self.backoff == 0 {
            return;
        }
        let f = self.bo_fail.get().saturating_add(1);
        self.bo_fail.set(f);
        if f >= self.backoff {
            let sh = (f - self.backoff).min(16);
            self.bo_skip.set((1u32 << sh).min(self.bo_max));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{argmax_sum, top1_prob, NV};

    /// Deterministic logits: noise, with the top entry raised by `gap`.
    fn logits(seed: u64, gap: f32) -> Vec<f32> {
        let mut r = seed | 1;
        let mut l: Vec<f32> = (0..NV)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                ((r >> 40) as f32 / 16_777_216.0 - 0.5) * 8.0
            })
            .collect();
        l[(seed as usize * 7919) % NV] = 4.0 + gap;
        l
    }

    #[test]
    fn cap_pf_range_is_the_window_tail_of_the_chunk() {
        use super::cap_pf_range;
        let w = super::DSP_WIN;
        // one chunk: the last DSP_WIN positions; short prompts: all of them
        assert_eq!(cap_pf_range(0, 2048, 2048), 2048 - w..2048);
        assert_eq!(cap_pf_range(0, 20, 20), 0..20);
        // a chunk wholly before the window, one straddling it, a chunk inside it
        assert!(cap_pf_range(0, 1000, 5000).is_empty());
        assert_eq!(cap_pf_range(0, 2000, 2050), 2050 - w..2000);
        assert_eq!(cap_pf_range(2000, 50, 2050), 2000..2050);
    }

    #[test]
    fn cumulative_gate() {
        use super::{gate_k, parse_cum};
        assert_eq!(parse_cum("0.35,0.75"), Some((0.35, 0.75)));
        for bad in ["", "0.3", "0,0.5", "0.5,1.5", "a,b"] {
            assert_eq!(parse_cum(bad), None, "{bad}");
        }
        // default gate unchanged: leading positions >= tau
        assert_eq!(gate_k(&[0.9, 0.7, 0.6, 0.9, 0.9], 0.68, None), 2);
        assert_eq!(gate_k(&[0.5, 0.9], 0.68, None), 0);
        let c = Some((0.35, 0.75));
        // a lone uncertain first row is kept, a second one needs joint 0.75
        assert_eq!(gate_k(&[0.4, 0.99, 0.99, 0.99, 0.99], 0.68, c), 1);
        assert_eq!(gate_k(&[0.34, 0.99], 0.68, c), 0);
        // 0.9 * 0.9 = 0.81 kept, * 0.9 = 0.729 not
        assert_eq!(gate_k(&[0.9, 0.9, 0.9, 0.99, 0.99], 0.68, c), 2);
        assert_eq!(gate_k(&[0.99; 5], 0.68, c), 5);
        assert_eq!(gate_k(&[], 0.68, c), 0);
        // an early break leaves an upper bound below the need as the last value: same k
        assert_eq!(gate_k(&[0.9, 0.9, 0.5], 0.68, c), 2);
    }

    #[test]
    fn early_gate_decides_exactly_as_the_full_sum() {
        let mut passed = 0;
        for (s, gap) in (0..40).map(|i| (i as u64 * 31 + 1, i as f32 * 0.4)) {
            let l = logits(s, gap);
            let best = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            // the previous expression
            let z: f64 = l.iter().map(|&x| ((x - best) as f64).exp()).sum();
            let full = (1.0 / z) as f32;
            assert_eq!(
                top1_prob(&l, best, None).to_bits(),
                full.to_bits(),
                "seed {s}"
            );
            for tau in [0.05f32, 0.3, 0.6, 0.68, 0.75, 0.95, full] {
                let e = top1_prob(&l, best, Some(tau));
                assert_eq!(
                    e >= tau,
                    full >= tau,
                    "seed {s} gap {gap} tau {tau} {e} {full}"
                );
                if full >= tau {
                    passed += 1;
                    assert_eq!(
                        e.to_bits(),
                        full.to_bits(),
                        "a passing value is the full sum"
                    );
                }
            }
        }
        assert!(passed > 60, "both outcomes exercised ({passed} passes)");
    }

    #[test]
    fn argmax_sum_first_largest() {
        let mut l = vec![1.0f32, 3.0, 2.0, 3.0];
        assert_eq!(argmax_sum(&mut l, &[0.0, 0.0, 1.0, 0.0]), (1, 3.0));
        assert_eq!(l[2], 3.0);
    }

    /// Host cost per draft position (release; `cargo test --release -- --ignored --nocapture host_cost`).
    #[test]
    #[ignore]
    fn host_cost() {
        let mk = vec![0f32; NV];
        for (name, gap, stop) in [
            ("full sum", 14.0, None),
            ("early, passes tau", 14.0, Some(0.68f32)),
            ("early, fails tau", 0.0, Some(0.68)),
        ] {
            let l0 = logits(5, gap);
            let mut t = Vec::new();
            for _ in 0..40 {
                let mut l = l0.clone();
                let a = std::time::Instant::now();
                let (_, best) = argmax_sum(&mut l, &mk);
                std::hint::black_box(top1_prob(&l, best, stop));
                t.push(a.elapsed().as_secs_f64() * 1e3);
            }
            t.sort_by(f64::total_cmp);
            println!("{name}: {:.3} ms / position (median)", t[20]);
        }
    }
}
