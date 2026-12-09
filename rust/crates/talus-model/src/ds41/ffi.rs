//! DeepSeek V4.1 kernel FFI: every `talus_ds_*` entry point of libtalus_kernels.so, resolved by dlsym like the GLM
//! `tkg_*` table (`glm::ffi`), whose loader, error checks, device memory and stream helpers are reused (re-exported).
//! Signatures are the C definitions in src/kernels/cuda/ds41_moe.cu and src/kernels/cuda/mimo_kernels.cu  
//! 671a87e9); a symbol that is missing makes `DsLib::load` fail with its name. Shared by M2 (attention) and M3 (MoE,
//! Engram): one table, declared once.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

use std::ffi::{c_int, c_void, CString};
use std::path::Path;

use talus_core_api::Result;

pub use crate::glm::ffi::{
    capture, ck, ckh, d2d_async, d2h, dbg_sync, dev_alloc, dev_free, graph_destroy, graph_launch,
    h2d, h2d_async, hipStream_t, host_alloc_pinned, host_free, kernel_lib_candidates, kerr,
    mem_get_info, memset, memset_async, stream_create, sync,
};

/// hipStream_t as `void*` (the C ABI's last argument).
pub type S = *mut c_void;

unsafe extern "C" {
    fn dlopen(filename: *const std::ffi::c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
    fn dlerror() -> *const std::ffi::c_char;
}
const RTLD_NOW: c_int = 2;

/// `talus_ds_*` entry points. Return 0 on success (a launch error or bad argument is nonzero; check with `ck`).
#[derive(Clone, Copy)]
pub struct Tds {
    /// talus_ds_router(W, bias, x, n_in, n_exp, T, ld_x, k, scale, logits, ids, w, stream): F32 router logits of T
    /// tokens + sqrt-softplus top-k (bias picks, raw scores weigh, normalised, x scale).
    pub router: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        *mut f32,
        *mut i32,
        *mut f32,
        S,
    ) -> c_int,
    /// talus_ds_router_topk(logits, bias, n_exp, T, k, scale, ids, w, stream): the top-k half on given logits.
    pub router_topk: unsafe extern "C" fn(
        *const f32,
        *const f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut i32,
        *mut f32,
        S,
    ) -> c_int,
    /// talus_ds_swiglu_clamp(g, u, o, n, limit, stream)
    pub swiglu_clamp:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, f32, S) -> c_int,
    /// talus_ds_moe_sort(ids, nr, ne, bounds[ne + 2], ent, smap, work, stream): the stable counting sort on the GPU
    /// (bounds[ne + 1] = 1 on an id outside [0, ne)); work ceil(nr / 256) * ne ints.
    pub moe_sort: unsafe extern "C" fn(
        *const i32,
        c_int,
        c_int,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
        S,
    ) -> c_int,
    /// talus_ds_moe_f16(w, ggml_type, expert_bytes, n, k, n_experts, x, x_half, ldx, div, bounds, ids, max_rows, dst,
    /// ld_dst, variant, stream): the FP16-WMMA routed product (TALUS_DS_MOE_F16) from FP32 (x_half 0) or FP16 rows
    /// x[ids[r] / div]; variant 0 = first prototype, 1 = bench-tuned; 1 = not supported.
    pub moe_f16: unsafe extern "C" fn(
        *const c_void,
        c_int,
        usize,
        c_int,
        c_int,
        c_int,
        *const c_void,
        c_int,
        i64,
        c_int,
        *const i32,
        *const i32,
        i64,
        *mut f32,
        i64,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_pf_moe_gu(gate, w_up, swiglu_limit, down_qtype, xq_out, xq_rows, stream): the fused gate/up + clamped
    /// SwiGLU (TALUS_DS_PF_GU) into gate.dst (xq_out null) or the down's MMQ q8_1 rows; 0 ok, 1 not covered, -1 error.
    pub moe_gu: unsafe extern "C" fn(
        *const MoeProduct,
        *const c_void,
        f32,
        c_int,
        *mut c_void,
        i64,
        S,
    ) -> c_int,
    /// talus_ds_ffn_v(): TALUS_DS_FFN_V (default 4, 0 = kill switch; bit 2 GPU sort, 4 float4 combine without moe_out)
    pub ffn_v: unsafe extern "C" fn() -> c_int,
    /// talus_ds_moe_combine(y, w, sh, moe, out, T, D, k, stream)
    pub moe_combine: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_dense_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, stream): y[ncols][n_out] for Q8_0 (8) /
    /// Q5_K (13) / Q6_K (14), bitwise llama.cpp b11972 ROCm mul_mat_vec_q (ncols 1..=8).
    pub dense_mmvq: unsafe extern "C" fn(
        c_int,
        *const c_void,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_dense_mmvq_ld(ggml_type, w, x_q8_1, ldx, y, ldy, n_in, n_out, ncols, stream): dense_mmvq with column
    /// strides (x in q8_1 blocks, y in floats); the same arithmetic per column
    pub dense_mmvq_ld: unsafe extern "C" fn(
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_engram_rows(table, ids, n_rows, head_dim, out, stream)
    pub engram_rows:
        unsafe extern "C" fn(*const c_void, *const i32, c_int, c_int, *mut f32, S) -> c_int,
    /// talus_ds_engram_gate(x, kv, kv_ld, egate, T, hc, n, eps, scratch, gate_out, stream)
    pub engram_gate: unsafe extern "C" fn(
        *mut f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        c_int,
        c_int,
        f32,
        *mut f32,
        *mut f32,
        S,
    ) -> c_int,
    /// talus_ds_mmvq_ids(ggml_type, weights, expert_bytes, ids, n_ids, x_q8_1, x_per_id, y, n_in, n_out, stream,
    /// weights2, y2, ver): routed-expert GEMV (weights2/y2 = optional fused second matrix, e.g. up with gate).
    pub mmvq_ids: unsafe extern "C" fn(
        c_int,
        *const c_void,
        usize,
        *const i32,
        c_int,
        *const c_void,
        bool,
        *mut f32,
        c_int,
        c_int,
        S,
        *const c_void,
        *mut f32,
        c_int,
    ) -> c_int,
    /// talus_ds_mmvq_ids_g(ggml_type, weights, expert_bytes, ids, n_ids, x_q8_1, x_group, y, n_in, n_out, stream,
    /// weights2, y2, ver): mmvq_ids with slot s on x column s / x_group (per slot the 1-token arithmetic)
    pub mmvq_ids_g: unsafe extern "C" fn(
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
    ) -> c_int,
    /// talus_ds_repack_r4(src, dst, expert_bytes, n_experts, n_out, n_in, stream): IQ1_S expert rows -> the variant-5
    /// R4 layout (device to device, no overlap; n_out % 4 == 0)
    pub repack_r4:
        unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, c_int, c_int, S) -> c_int,
    /// talus_ds_unpack_r4: the inverse of repack_r4 (same arguments)
    pub unpack_r4:
        unsafe extern "C" fn(*const c_void, *mut c_void, usize, c_int, c_int, c_int, S) -> c_int,
    // ---- attention (src/kernels/cuda/ds41_attn.cu) ----
    /// talus_ds_rms_mul(x, w, y, rows, n, eps, stream): y = rms(x) * w (llama.cpp fused order)
    pub rms_mul:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, f32, S) -> c_int,
    /// talus_ds_rope(x, y, ne0, rows, n_dims, n_offs, pos, theta_scale, mscale, fwd, stream): plain rope (ratio 0)
    pub rope: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_rope_yarn(x, y, ne0, rows, n_dims, n_offs, pos, theta_scale, freq_scale, ext, attn_factor, corr0,
    /// corr1, fwd, stream)
    pub rope_yarn: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_bf16_mv(w, x, y, ncols = n_in, nrows = n_out, stream)
    pub bf16_mv:
        unsafe extern "C" fn(*const c_void, *const f32, *mut f32, c_int, c_int, S) -> c_int,
    /// talus_ds_bf16_mm(w, x, ldx, y, ldy, ncols = n_in, nrows = n_out, ntok, stream): bf16_mv per x row, bitwise
    pub bf16_mm: unsafe extern "C" fn(
        *const c_void,
        *const f32,
        i64,
        *mut f32,
        i64,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_comp_pool(v, score | null, out, n, ratio, row_stride, stream)
    pub comp_pool:
        unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, c_int, S) -> c_int,
    /// talus_ds_comp_pool_b(v, score | null, out, n, ratio, row_stride, nb, block_stride, ldo, stream)
    pub comp_pool_b: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        i64,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_f2h_2d(x, ldx, y, ldy, rows, n, stream)
    pub f2h_2d:
        unsafe extern "C" fn(*const f32, c_int, *mut c_void, c_int, c_int, c_int, S) -> c_int,
    /// talus_ds_f32_to_f16(x, y, n, stream)
    pub f32_to_f16: unsafe extern "C" fn(*const f32, *mut c_void, c_int, S) -> c_int,
    /// talus_ds_fa_decode(q, kc f16, mask f16, sinks, out, n_head, n_kv, scale, pb, scratch, stream)
    pub fa_decode: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        *const c_void,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        f32,
        c_int,
        *mut f32,
        S,
    ) -> c_int,
    /// talus_ds_fa_batch(q, out, q_stride, kraw, nraw, ksel, ksel_stride, mask, mask_stride, sinks, n_head, scale,
    /// nkv[g], pb[g], g, scratch, scr_stride, stream): prefill FA of g tokens in one launch (TALUS_DS_PF_FAB)
    pub fa_batch: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i64,
        *const c_void,
        c_int,
        *const c_void,
        i64,
        *const c_void,
        i64,
        *const f32,
        c_int,
        f32,
        *const c_int,
        *const c_int,
        c_int,
        *mut f32,
        i64,
        S,
    ) -> c_int,
    /// talus_ds_lidx(q, K f16, k_stride, w, wscale, mask f16, dst, n_head, n_kv, stream): lightning indexer scores
    pub lidx: unsafe extern "C" fn(
        *const f32,
        *const c_void,
        c_int,
        *const f32,
        f32,
        *const c_void,
        *mut f32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_topk_sorted(scores, n, k, ids, stream): top-k ids, ascending (n <= 15360)
    pub topk_sorted: unsafe extern "C" fn(*const f32, c_int, c_int, *mut c_int, S) -> c_int,
    /// talus_ds_gather_sel(C f16, row_stride, ids, k, n_vis, K_dst, M_dst, stream)
    pub gather_sel: unsafe extern "C" fn(
        *const c_void,
        c_int,
        *const c_int,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
        S,
    ) -> c_int,
    /// talus_ds_rope_b(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, mscale, fwd, stream): rope with
    /// row r at pos + (r / rpp) pstep (bitwise the per-position calls; x == y allowed)
    pub rope_b: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_rope_yarn_b(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, freq_scale, ext,
    /// attn_factor, corr0, corr1, fwd, stream)
    pub rope_yarn_b: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_rope_bwd_h(x, y, yh, ne0, rows, n_dims, n_offs, pos, rpp, pstep, yarn, theta_scale, freq_scale, ext,
    /// attn_factor, corr0, corr1, stream): inverse rope_b / rope_yarn_b that also writes y in FP16 to yh
    pub rope_bwd_h: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        S,
    ) -> c_int,
    /// talus_ds_lidx_b(q, q_stride, K, k_stride, w, w_stride, wscale, mask, moff[g], dst, dst_stride, n_head,
    /// nkv[g], g, stream): g tokens of lidx in one launch
    pub lidx_b: unsafe extern "C" fn(
        *const f32,
        i64,
        *const c_void,
        c_int,
        *const f32,
        i64,
        f32,
        *const c_void,
        *const c_int,
        *mut f32,
        i64,
        c_int,
        *const c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_topk_b(scores, s_stride, ids, ids_stride, n[g], k[g], g, stream): g tokens of topk_sorted
    pub topk_b: unsafe extern "C" fn(
        *const f32,
        i64,
        *mut c_int,
        i64,
        *const c_int,
        *const c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_gather_sel_b(C, row_stride, ids, ids_stride, Kd, kd_stride, Md, md_stride, k[g], nv[g], g, stream)
    pub gather_sel_b: unsafe extern "C" fn(
        *const c_void,
        c_int,
        *const c_int,
        i64,
        *mut c_void,
        i64,
        *mut c_void,
        i64,
        *const c_int,
        *const c_int,
        c_int,
        S,
    ) -> c_int,
    // ---- mHC (src/kernels/cuda/ds41_moe.cu) ----
    /// talus_ds_hc_mixes(x, fn, scale, base, hc, n, rms_eps, hc_eps, n_iter, xn, mix, pre, post, comb, stream)
    pub hc_mixes: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        *mut f32,
        S,
    ) -> c_int,
    /// talus_ds_hc_pre(x, w, y, hc, n, stream)
    pub hc_pre: unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, S) -> c_int,
    /// talus_ds_hc_post(x, res, post, comb, y, hc, n, stream); y must not alias res
    pub hc_post: unsafe extern "C" fn(
        *const f32,
        *const f32,
        *const f32,
        *const f32,
        *mut f32,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_mixes_rows(x, ldx, fn, scale, base, hc, n, rms_eps, hc_eps, n_iter, xn, mix, ld_m, T, stream)
    pub hc_mixes_rows: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        *mut f32,
        *mut f32,
        usize,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_pre_rows(x, ldx, mix, ld_m, w_off, y, hc, n, T, stream)
    pub hc_pre_rows: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        usize,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_post_rows(x, ldx, res, mix, ld_m, p_off, y, hc, n, T, stream); y must not alias res
    pub hc_post_rows: unsafe extern "C" fn(
        *const f32,
        usize,
        *const f32,
        *const f32,
        usize,
        c_int,
        *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_final(x, w, y, hc, n, stream)
    pub hc_final: unsafe extern "C" fn(*const f32, *const f32, *mut f32, c_int, c_int, S) -> c_int,
    // ---- tk (include/talus_kernels.h) ----
    /// tk_ctx_create(device, cfg | null, out)
    pub tk_ctx_create: unsafe extern "C" fn(i32, *const c_void, *mut *mut c_void) -> c_int,
    /// tk_quantize_q8_1(ctx, x, x_q8_1, n_in, ncols, stream): the quantizer of every bitwise DS bench
    pub tk_quantize_q8_1:
        unsafe extern "C" fn(*mut c_void, *const f32, *mut c_void, i32, i32, S) -> c_int,
    // ---- prefill (M4 item 5): llama.cpp MMQ tiles through the tk prefill exports ----
    /// talus_ds_topk_radix(sc, n, k, ids, stream): the radix top-k of talus_ds_topk_sorted at n > 15360 (test hook)
    pub topk_radix: unsafe extern "C" fn(*const f32, c_int, c_int, *mut i32, S) -> c_int,
    /// tk_q36_mmq_supported_fits(ggml_type, w_rows)
    pub mmq_fits: unsafe extern "C" fn(i32, i64) -> bool,
    /// tk_q36_mmq_q8_bytes(rows, cols): bytes of an MMQ-layout q8_1 activation buffer
    pub mmq_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    /// tk_q36_mmq_quantize(ctx, x, ids | null, xq, ggml_type, cols, ld, rows, stream): row r <- x[ids[r] | r]
    pub mmq_quantize: unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        *const i32,
        *mut c_void,
        i32,
        i64,
        i64,
        i64,
        S,
    ) -> c_int,
    /// tk_q36_mmq_quantize_scatter(ctx, x, smap, xq, ggml_type, cols, n_tok, n_rows, k, stream)
    pub mmq_quantize_scatter: unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        *const i32,
        *mut c_void,
        i32,
        i64,
        i64,
        i64,
        i32,
        S,
    ) -> c_int,
    /// tk_prefill_mmq(ctx, qtype, w, xq, y, n_tok, n_out, n_in, ldy, stream)
    pub prefill_mmq: unsafe extern "C" fn(
        *mut c_void,
        i32,
        *const c_void,
        *const c_void,
        *mut f32,
        i64,
        i64,
        i64,
        i64,
        S,
    ) -> c_int,
    /// talus_ds_pf_dense_f16(ctx, qtype, w, x, ldx, y, ldy, rows, n_out, n_in, xh, mode, stream): TALUS_DS_PF_F16 dense
    /// product with FP16 operands (x to FP16 in xh, W dequantized); 0 ok, 1 not covered, else error.
    pub dense_f16: unsafe extern "C" fn(
        *mut c_void,
        i32,
        *const c_void,
        *const f32,
        i64,
        *mut f32,
        i64,
        i64,
        i64,
        i64,
        *mut c_void,
        i32,
        S,
    ) -> c_int,
    /// tk_prefill_moe_mmq_l(ctx, product, x_layout, stream)
    pub prefill_moe_mmq_l: unsafe extern "C" fn(*mut c_void, *const MoeProduct, i32, S) -> c_int,
}

/// `tk_moe_mmq_product` (include/talus_kernels.h): bounds are absolute rows of `x_q8_1` (`[n_experts + 1]`, read as
/// bounds[e] .. bounds[e + 1]), so a contiguous run of experts is a product at `bounds + e0` over `w + e0 * stride`.
#[repr(C)]
pub struct MoeProduct {
    pub w: *const c_void,
    pub qtype: i32,
    pub w_rows: i64,
    pub w_cols: i64,
    pub expert_bytes: usize,
    pub n_experts: i32,
    pub x_q8_1: *const c_void,
    pub bounds_dev: *const i32,
    pub ids_dev: *const i32,
    pub total_rows: i64,
    pub max_rows: i64,
    pub dst: *mut f32,
    pub ld_dst: i64,
    pub y_scale_dev: *const f32,
}

/// The DS kernel table bound to one loaded libtalus_kernels.so (the library stays loaded for the process).
pub type VSlotMask =
    unsafe extern "C" fn(*const i32, c_int, *const i32, c_int, *mut i32, *mut c_void) -> c_int;

#[derive(Clone, Copy)]
pub struct DsLib {
    pub ds: Tds,
    /// verify stage 2 kernels (TALUS_DS_VFA / TALUS_DS_VHC); None with an older .so (the flags then stay off)
    pub v: Option<TdsV>,
    /// talus_ds_fa_decode_b4 (verify rank 0, TALUS_DS_VFA4; opt-in): talus_ds_fa_decode_b's arguments and per-row result, heads-per-lane
    /// tile kernel (4 heads x 2 keys per lane); None with a .so without the entry (the flag then stays off)
    pub fa_decode_b4: Option<FaDecodeB>,
    /// talus_ds_fa_decode_b5 (Phase A1 OP, TALUS_DS_VFA5; opt-in): b4's arguments and per-row result, 16 heads a block with
    /// half the LDS and register prefetch; None with a .so without the entry (the flag then stays off)
    pub fa_decode_b5: Option<FaDecodeB>,
    /// talus_ds_mmvq_ids_u (verify rank 2, TALUS_DS_VUNION; opt-in): routed experts grouped by distinct slot on the
    /// device; None with a .so without the entry (the flag then stays off)
    pub mmvq_ids_u: Option<MmvqIdsU>,
    /// Optional sidecar with space for up to 96 routed positions.
    pub mmvq_ids_u96: Option<MmvqIdsU>,
    /// Optional dispatch using the table from the preceding u96 call on the same stream.
    pub mmvq_ids_u96_reuse: Option<MmvqIdsU>,
    pub mmvq_ids_u144: Option<MmvqIdsU>,
    pub mmvq_ids_u144_reuse: Option<MmvqIdsU>,
    pub vslot_mask: Option<VSlotMask>,
}

/// talus_ds_mmvq_ids_u(ggml_type, weights, expert_bytes, ids, n_ids, x_q8_1, x_per_id, x_group, y, n_in, n_out, stream,
/// weights2, y2, scratch [64 + 64 x 8 i32]): 0 = launched, -1 = not supported (plain layout only, n_ids <= 64).
pub type MmvqIdsU = unsafe extern "C" fn(
    c_int,
    *const c_void,
    usize,
    *const i32,
    c_int,
    *const c_void,
    bool,
    c_int,
    *mut f32,
    c_int,
    c_int,
    S,
    *const c_void,
    *mut f32,
    *mut i32,
) -> c_int;

/// Signature of talus_ds_fa_decode_b / talus_ds_fa_decode_b4.
pub type FaDecodeB = unsafe extern "C" fn(
    *const f32,
    *mut f32,
    i64,
    *const c_void,
    c_int,
    *const c_void,
    i64,
    *const c_void,
    i64,
    *const f32,
    c_int,
    f32,
    *const c_int,
    *const c_int,
    c_int,
    *mut f32,
    i64,
    S,
) -> c_int;

/// Optional verify stage-2 entries (libtalus_kernels.so from 2026-11-21 on).
#[derive(Clone, Copy)]
pub struct TdsV {
    /// talus_ds_fa_decode_b: talus_ds_fa_batch's arguments, always the tile kernel (row i bitwise talus_ds_fa_decode)
    pub fa_decode_b: unsafe extern "C" fn(
        *const f32,
        *mut f32,
        i64,
        *const c_void,
        c_int,
        *const c_void,
        i64,
        *const c_void,
        i64,
        *const f32,
        c_int,
        f32,
        *const c_int,
        *const c_int,
        c_int,
        *mut f32,
        i64,
        S,
    ) -> c_int,
    /// talus_ds_hc_mixes_v(x[T], fn, scale, base, hc, n, rms_eps, hc_eps, n_iter, xn, mix[T], pre[T], post[T],
    /// comb[T], T, stream): host pointer arrays; row t bitwise talus_ds_hc_mixes (separate-kernel path)
    pub hc_mixes_v: unsafe extern "C" fn(
        *const *const f32,
        *const f32,
        *const f32,
        *const f32,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        *mut f32,
        *const *mut f32,
        *const *mut f32,
        *const *mut f32,
        *const *mut f32,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_pre_v(x[T], w[T], y[T], hc, n, T, stream)
    pub hc_pre_v: unsafe extern "C" fn(
        *const *const f32,
        *const *const f32,
        *const *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_post_v(x[T], res[T], post[T], comb[T], y[T], hc, n, T, stream)
    pub hc_post_v: unsafe extern "C" fn(
        *const *const f32,
        *const *const f32,
        *const *const f32,
        *const *const f32,
        *const *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
    /// talus_ds_hc_final_v(x[T], w[T], y[T], hc, n, T, stream)
    pub hc_final_v: unsafe extern "C" fn(
        *const *const f32,
        *const *const f32,
        *const *mut f32,
        c_int,
        c_int,
        c_int,
        S,
    ) -> c_int,
}

unsafe impl Send for DsLib {}
unsafe impl Sync for DsLib {}

/// The loaded libtalus_kernels.so (DsLib::load_path), for the folded Talus 2.0 entries looked up outside DsLib.
static KERNELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `name` from the loaded libtalus_kernels.so (null before the engine has loaded it, or when the library lacks it).
pub(super) fn kernels_sym(name: &std::ffi::CStr) -> *mut c_void {
    let h = KERNELS.load(std::sync::atomic::Ordering::Acquire) as *mut c_void;
    if h.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: a live dlopen handle (never closed) and a NUL-terminated name.
    unsafe { dlsym(h, name.as_ptr()) }
}

/// Wide verify union (u96 / u144, folded from the former sidecars): on with TALUS_DS_VUNION_WIDE=1 (the ds profiles set
/// it) or a legacy TALUS_DS_VUNION96_LIB sidecar path.
pub(super) fn wide_union_requested() -> bool {
    std::env::var_os("TALUS_DS_VUNION96_LIB").is_some()
        || std::env::var("TALUS_DS_VUNION_WIDE").is_ok_and(|v| v.trim() == "1")
}

/// A union entry and its optional _reuse twin: from the sidecar at `env` if set (legacy), else from libtalus_kernels.so
/// when the wide union is requested.
fn wide_union_syms(
    h: *mut c_void,
    env: &str,
    name: &std::ffi::CStr,
    reuse: &std::ffi::CStr,
    label: &str,
) -> std::result::Result<(Option<MmvqIdsU>, Option<MmvqIdsU>), String> {
    let lib = match std::env::var_os(env) {
        Some(path) => {
            let file = CString::new(path.as_encoded_bytes()).map_err(|e| e.to_string())?;
            // SAFETY: NUL-terminated filename; the sidecar stays loaded for the process lifetime.
            let sidecar = unsafe { dlopen(file.as_ptr(), RTLD_NOW) };
            if sidecar.is_null() {
                return Err(format!("cannot load {label} sidecar {:?}", path));
            }
            sidecar
        }
        None if wide_union_requested() => h,
        None => return Ok((None, None)),
    };
    // SAFETY: valid handle and C string; the versioned export uses MmvqIdsU's ABI.
    let func = unsafe { dlsym(lib, name.as_ptr()) };
    if func.is_null() {
        if lib == h {
            eprintln!(
                "ds41: warning: libtalus_kernels.so lacks {}; the wide verify union is off",
                name.to_string_lossy()
            );
            return Ok((None, None));
        }
        return Err(format!("{label} sidecar lacks {}", name.to_string_lossy()));
    }
    // SAFETY: valid handle and name. The optional entry uses MmvqIdsU's ABI.
    let again = unsafe { dlsym(lib, reuse.as_ptr()) };
    Ok((
        Some(unsafe { std::mem::transmute::<*mut c_void, MmvqIdsU>(func) }),
        (!again.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, MmvqIdsU>(again) }),
    ))
}

impl DsLib {
    /// Load from `explicit` or the usual candidates (TALUS_KERNELS_LIB, next to the binary, ..., as `GlmLib`).
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut cands = Vec::new();
        if let Some(p) = explicit {
            cands.push(p.to_path_buf());
        }
        cands.extend(kernel_lib_candidates());
        let mut last = String::new();
        for p in cands {
            if !p.exists() && p.components().count() > 1 {
                continue;
            }
            match Self::load_path(&p) {
                Ok(l) => return Ok(l),
                Err(e) => last = format!("{}: {e}", p.display()),
            }
        }
        Err(kerr(format!(
            "cannot load libtalus_kernels.so with the DeepSeek kernels ({last})"
        )))
    }

    fn load_path(p: &Path) -> std::result::Result<Self, String> {
        let c = CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: valid NUL-terminated path.
        let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if h.is_null() {
            // SAFETY: dlerror returns a thread-local string or NULL.
            let e = unsafe { dlerror() };
            return Err(if e.is_null() {
                "dlopen failed".into()
            } else {
                // SAFETY: non-null C string from dlerror.
                unsafe { std::ffi::CStr::from_ptr(e) }
                    .to_string_lossy()
                    .into_owned()
            });
        }
        macro_rules! sym {
            ($n:literal) => {{
                let cn = CString::new($n).unwrap();
                // SAFETY: handle valid, name NUL-terminated.
                let f = unsafe { dlsym(h, cn.as_ptr()) };
                if f.is_null() {
                    return Err(format!("missing symbol {}", $n));
                }
                // SAFETY: the field type is the C definition's signature (see the field docs).
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(f)
                }
            }};
        }
        let v = (|| -> Option<TdsV> {
            macro_rules! osym {
                ($n:literal) => {{
                    let cn = CString::new($n).unwrap();
                    // SAFETY: handle valid, name NUL-terminated.
                    let f = unsafe { dlsym(h, cn.as_ptr()) };
                    if f.is_null() {
                        return None;
                    }
                    // SAFETY: the field type is the C definition's signature (see the field docs).
                    #[allow(clippy::missing_transmute_annotations)]
                    unsafe {
                        std::mem::transmute::<*mut c_void, _>(f)
                    }
                }};
            }
            Some(TdsV {
                fa_decode_b: osym!("talus_ds_fa_decode_b"),
                hc_mixes_v: osym!("talus_ds_hc_mixes_v"),
                hc_pre_v: osym!("talus_ds_hc_pre_v"),
                hc_post_v: osym!("talus_ds_hc_post_v"),
                hc_final_v: osym!("talus_ds_hc_final_v"),
            })
        })();
        let fa_decode_b4 = {
            let cn = CString::new("talus_ds_fa_decode_b4").unwrap();
            // SAFETY: handle valid, name NUL-terminated.
            let f = unsafe { dlsym(h, cn.as_ptr()) };
            // SAFETY: the C definition has talus_ds_fa_decode_b's signature.
            (!f.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FaDecodeB>(f) })
        };
        let fa_decode_b5 = {
            let cn = CString::new("talus_ds_fa_decode_b5").unwrap();
            // SAFETY: handle valid, name NUL-terminated.
            let f = unsafe { dlsym(h, cn.as_ptr()) };
            // SAFETY: the C definition has talus_ds_fa_decode_b's signature.
            (!f.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, FaDecodeB>(f) })
        };
        let mmvq_ids_u = {
            let cn = CString::new("talus_ds_mmvq_ids_u").unwrap();
            // SAFETY: handle valid, name NUL-terminated.
            let f = unsafe { dlsym(h, cn.as_ptr()) };
            // SAFETY: the C definition has MmvqIdsU's signature.
            (!f.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, MmvqIdsU>(f) })
        };
        let (mmvq_ids_u96, mmvq_ids_u96_reuse) = wide_union_syms(
            h,
            "TALUS_DS_VUNION96_LIB",
            c"talus_ds_mmvq_ids_u96",
            c"talus_ds_mmvq_ids_u96_reuse",
            "R16",
        )?;
        let (mmvq_ids_u144, mmvq_ids_u144_reuse) = if mmvq_ids_u96.is_some()
            && (std::env::var_os("TALUS_DS_VUNION144_LIB").is_some()
                || std::env::var_os("TALUS_DS_VUNION96_LIB").is_none())
        {
            wide_union_syms(
                h,
                "TALUS_DS_VUNION144_LIB",
                c"talus_ds_mmvq_ids_u144",
                c"talus_ds_mmvq_ids_u144_reuse",
                "R24",
            )?
        } else {
            (None, None)
        };
        KERNELS.store(h as usize, std::sync::atomic::Ordering::Release);
        Ok(Self {
            v,
            fa_decode_b4,
            fa_decode_b5,
            mmvq_ids_u,
            mmvq_ids_u96,
            mmvq_ids_u96_reuse,
            mmvq_ids_u144,
            mmvq_ids_u144_reuse,
            vslot_mask: if let Some(path) = std::env::var_os("TALUS_DS_VSLOT_MASK_LIB") {
                let file = CString::new(path.as_encoded_bytes()).map_err(|e| e.to_string())?;
                // SAFETY: the NUL-terminated library path and symbol have the versioned mask ABI.
                let library = unsafe { dlopen(file.as_ptr(), RTLD_NOW) };
                if library.is_null() {
                    return Err(format!("cannot load VSLOT mask sidecar {:?}", path));
                }
                let address = unsafe { dlsym(library, c"talus_ds_vslot_mask".as_ptr()) };
                if address.is_null() {
                    return Err(format!("VSLOT mask sidecar {:?} lacks its entry", path));
                }
                Some(unsafe { std::mem::transmute::<*mut c_void, VSlotMask>(address) })
            } else {
                None
            },
            ds: Tds {
                router: sym!("talus_ds_router"),
                router_topk: sym!("talus_ds_router_topk"),
                swiglu_clamp: sym!("talus_ds_swiglu_clamp"),
                moe_combine: sym!("talus_ds_moe_combine"),
                moe_sort: sym!("talus_ds_moe_sort"),
                ffn_v: sym!("talus_ds_ffn_v"),
                moe_f16: sym!("talus_ds_moe_f16"),
                moe_gu: sym!("talus_ds_pf_moe_gu"),
                dense_mmvq: sym!("talus_ds_dense_mmvq"),
                dense_mmvq_ld: sym!("talus_ds_dense_mmvq_ld"),
                engram_rows: sym!("talus_ds_engram_rows"),
                engram_gate: sym!("talus_ds_engram_gate"),
                mmvq_ids: sym!("talus_ds_mmvq_ids"),
                mmvq_ids_g: sym!("talus_ds_mmvq_ids_g"),
                repack_r4: sym!("talus_ds_repack_r4"),
                unpack_r4: sym!("talus_ds_unpack_r4"),
                rms_mul: sym!("talus_ds_rms_mul"),
                rope: sym!("talus_ds_rope"),
                rope_yarn: sym!("talus_ds_rope_yarn"),
                bf16_mv: sym!("talus_ds_bf16_mv"),
                bf16_mm: sym!("talus_ds_bf16_mm"),
                comp_pool: sym!("talus_ds_comp_pool"),
                comp_pool_b: sym!("talus_ds_comp_pool_b"),
                f2h_2d: sym!("talus_ds_f2h_2d"),
                f32_to_f16: sym!("talus_ds_f32_to_f16"),
                fa_decode: sym!("talus_ds_fa_decode"),
                fa_batch: sym!("talus_ds_fa_batch"),
                lidx: sym!("talus_ds_lidx"),
                topk_sorted: sym!("talus_ds_topk_sorted"),
                gather_sel: sym!("talus_ds_gather_sel"),
                rope_b: sym!("talus_ds_rope_b"),
                rope_yarn_b: sym!("talus_ds_rope_yarn_b"),
                rope_bwd_h: sym!("talus_ds_rope_bwd_h"),
                lidx_b: sym!("talus_ds_lidx_b"),
                topk_b: sym!("talus_ds_topk_b"),
                gather_sel_b: sym!("talus_ds_gather_sel_b"),
                hc_mixes: sym!("talus_ds_hc_mixes"),
                hc_pre: sym!("talus_ds_hc_pre"),
                hc_post: sym!("talus_ds_hc_post"),
                hc_mixes_rows: sym!("talus_ds_hc_mixes_rows"),
                hc_pre_rows: sym!("talus_ds_hc_pre_rows"),
                hc_post_rows: sym!("talus_ds_hc_post_rows"),
                hc_final: sym!("talus_ds_hc_final"),
                tk_ctx_create: sym!("tk_ctx_create"),
                tk_quantize_q8_1: sym!("tk_quantize_q8_1"),
                topk_radix: sym!("talus_ds_topk_radix"),
                mmq_fits: sym!("tk_q36_mmq_supported_fits"),
                mmq_q8_bytes: sym!("tk_q36_mmq_q8_bytes"),
                mmq_quantize: sym!("tk_q36_mmq_quantize"),
                mmq_quantize_scatter: sym!("tk_q36_mmq_quantize_scatter"),
                prefill_mmq: sym!("tk_prefill_mmq"),
                dense_f16: sym!("talus_ds_pf_dense_f16"),
                prefill_moe_mmq_l: sym!("tk_prefill_moe_mmq_l"),
            },
        })
    }
}

/// ggml type ids the DS dense GEMV takes.
pub fn dense_mmvq_supports(ggml_type: u32) -> bool {
    matches!(ggml_type, 8 | 13 | 14)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `talus_ds_*` symbol resolves in the built library (TALUS_KERNELS_LIB, else skipped).
    #[test]
    fn all_ds_symbols_resolve() {
        let Ok(p) = std::env::var("TALUS_KERNELS_LIB") else {
            eprintln!("skip: TALUS_KERNELS_LIB not set");
            return;
        };
        let l = DsLib::load(Some(Path::new(&p))).expect("all talus_ds_* symbols");
        assert!(dense_mmvq_supports(14) && !dense_mmvq_supports(16));
        let _ = l.ds.dense_mmvq;
        // the stage-2 verify kernels (TALUS_DS_VFA / VHC) are in every .so built from this tree
        assert!(
            l.v.is_some(),
            "talus_ds_fa_decode_b / talus_ds_hc_*_v missing"
        );
        // the Talus 2.0 folds (P*): zero sidecars
        for name in [
            c"talus_ds_mmvq_ids_u96",
            c"talus_ds_mmvq_ids_u96_reuse",
            c"talus_ds_mmvq_ids_u144",
            c"talus_ds_mmvq_ids_u144_reuse",
            c"talus_ds_argmax_rows",
            c"talus_dsp_gate_v1",
            c"talus_dspark_q4_dense_ld",
        ] {
            assert!(
                !kernels_sym(name).is_null(),
                "{} missing",
                name.to_string_lossy()
            );
        }
    }
}
