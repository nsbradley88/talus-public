// src/kernels/cuda/ds41_moe_f16.cu - DeepSeek V4.1 prompt path (talus#103 M6): FP16-WMMA routed-expert GEMM, opt-in
// (TALUS_DS_MOE_F16), NOT bitwise the MMQ path.
//
// The int8 MMQ product (tp_moe k_moe5) pays a per-32-value-block scale epilogue on every output element and quantizes
// the activations to q8_1. Here a block decodes its expert's IQ1_S weights straight to FP16 with the block scales
// folded in (d (2 s + 1) (q + delta), one rounding to FP16), converts its token rows to FP16, both into LDS (double
// buffered, one 64-value K step ahead), and the waves accumulate the whole K in FP32 WMMA accumulators with no
// epilogue. Idea (FP16 decode with scales folded into the B fragment, per-expert token tiles) from gufo feat/ds41
// (MIT) routed_f16; see THIRD_PARTY_NOTICES. Nothing copied.
//
// Block 256 threads (8 waves) = 128 weight rows x 64 sorted token rows of one expert; wave w multiplies weight rows
// (w & 3) * 32.. against tokens (w >> 2) * 32.. (2 x 2 WMMA tiles). Activations come from FP32 rows x[ids[r] / div]
// (gate/up: the normed token rows, div = k used experts; down: the SwiGLU rows in (token, slot) order, div = 1);
// outputs go to dst[ids[r]][row] as tk_prefill_moe_mmq_l writes them.
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "../../../third_party/ggml/ggml-common.h"

namespace {

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 f16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

constexpr int kBM = 128;   // weight rows per block (production)
constexpr int kBT = 64;    // token rows per block
constexpr int kIq1sBytes = 50;
static_assert(sizeof(block_iq1_s) == kIq1sBytes, "iq1_s block");

__device__ __forceinline__ f16x16 lds16(const _Float16* p) {
    const f16x8 lo = *(const f16x8*) p, hi = *(const f16x8*) (p + 8);
    return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

__device__ __forceinline__ f32x8 wmma16(f16x16 a, f16x16 b, f32x8 c) {
#if defined(__gfx11__) || defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;   // (gfx11 only; the host refuses other targets)
#endif
}

// Template knobs (tools/ds41_moe_f16_bench.cu times them): BM weight rows per block, KS K values per step; MW x NW = 16 x 16 WMMA tiles per wave
// (MW weight-row tiles, NW token tiles; the block is BM rows x 64 tokens, so the wave count is
// (BM / 16 MW) x (64 / 16 NW)); DEC 0 = FP32 fma then one FP16 rounding, 1 = packed FP16 (v_pk_*: nibble | 0x6400
// = 1024 + q, minus 1024, fma with the FP16 scale pair); XH 1 = activations are FP16 rows (no convert, half the
// bytes); ABL bits ablate for the bench only: 1 no weight decode, 2 no activation staging, 4 no WMMA.
// BM weight rows per block, KS K values per LDS step (row stride KS + 8 halves, rows start on different banks).
template <int BM, int KS, int MW, int NW>
struct Cfg {
    static constexpr int RW = BM / (16 * MW), TW = kBT / (16 * NW), NWV = RW * TW, NTH = 32 * NWV, LD = KS + 8;
    static constexpr int SUBS = KS / 32, PARTS = KS / 16;   // units: (row, 32-value sub) and (token, 16-value part)
    static constexpr int NUW = BM * SUBS, NUA = kBT * PARTS;
    static constexpr int UW = (NUW + NTH - 1) / NTH, UA = (NUA + NTH - 1) / NTH;
};

constexpr int cfg_nth(int bm, int mw, int nw) { return 32 * (bm / (16 * mw)) * (kBT / (16 * nw)); }

template <int BM, int KS, int MW, int NW, int DEC, int XH, int ABL>
__global__ __launch_bounds__(cfg_nth(BM, MW, NW)) void k_ds_moe_f16_iq1s(
    const uint8_t* __restrict__ w, size_t expert_bytes, int k, const void* __restrict__ xv, int64_t ldx, int div,
    const int32_t* __restrict__ bounds, const int32_t* __restrict__ ids, float* __restrict__ dst, int64_t ld_dst) {
    using C = Cfg<BM, KS, MW, NW>;
    constexpr int UW = C::UW, UA = C::UA, NTH = C::NTH, kLd = C::LD, SUBS = C::SUBS, PARTS = C::PARTS;
    __shared__ __attribute__((aligned(16))) _Float16 Wl[2][BM * kLd];
    __shared__ __attribute__((aligned(16))) _Float16 Xl[2][kBT * kLd];
    __shared__ uint32_t grid[NGRID_IQ1S];
    const int e = blockIdx.z;
    const int r0 = bounds[e] + blockIdx.x * kBT, r1 = bounds[e + 1];
    if (r0 >= r1) return;
    const int cnt = min(r1 - r0, kBT);
    const int row0 = blockIdx.y * BM;
    const int t = threadIdx.y * 32 + threadIdx.x;
    for (int i = t; i < NGRID_IQ1S; i += NTH) grid[i] = iq1s_grid_gpu[i];

    const size_t row_bytes = (size_t) (k / QK_K) * kIq1sBytes;
    const uint8_t* wr[UW];
#pragma unroll
    for (int i = 0; i < UW; ++i)
        wr[i] = w + (size_t) e * expert_bytes + (size_t) (row0 + min(t + i * NTH, C::NUW - 1) / SUBS) * row_bytes;
    const char* xr[UA];
#pragma unroll
    for (int i = 0; i < UA; ++i) {
        const int u = t + i * NTH, tok = u / PARTS, part = u % PARTS;
        xr[i] = tok < cnt && u < C::NUA ? (const char*) xv + ((int64_t) (ids[r0 + tok] / div) * ldx + part * 16) * (XH ? 2 : 4)
                          : nullptr;
    }

    struct Raw {
        uint16_t d[UW], qh[UW];
        uint32_t qs[UW];
        uint4 x[UA][XH ? 2 : 4];
    };
    auto load = [&](int s, Raw& o) {
        const int kk = s * KS;
        if (!(ABL & 1)) {
#pragma unroll
            for (int i = 0; i < UW; ++i) {
                const uint8_t* b = wr[i] + (size_t) (kk / QK_K) * kIq1sBytes;
                const int ib = (kk % QK_K) / 32 + (t + i * NTH) % SUBS;
                o.d[i] = *(const uint16_t*) b;
                o.qh[i] = *(const uint16_t*) (b + 34 + 2 * ib);
                const uint16_t* q = (const uint16_t*) (b + 2 + 4 * ib);
                o.qs[i] = (uint32_t) q[0] | ((uint32_t) q[1] << 16);
            }
        }
        if (!(ABL & 2)) {
#pragma unroll
            for (int i = 0; i < UA; ++i)
#pragma unroll
                for (int j = 0; j < (XH ? 2 : 4); ++j)
                    o.x[i][j] = xr[i] ? *(const uint4*) (xr[i] + (int64_t) kk * (XH ? 2 : 4) + 16 * j)
                                      : make_uint4(0, 0, 0, 0);
        }
    };
    auto store = [&](const Raw& o, int buf) {
#pragma unroll
        for (int i = 0; i < UW; ++i) {
            const int u = t + i * NTH;
            if (C::NUW % NTH != 0 && u >= C::NUW) continue;
            _Float16* wd = &Wl[buf][(u / SUBS) * kLd + (u % SUBS) * 32];
            if (ABL & 1) {
#pragma unroll
                for (int l = 0; l < 4; ++l) *(f16x8*) (wd + 8 * l) = f16x8{};
                continue;
            }
            const float d = __half2float(__ushort_as_half(o.d[i])) * (float) (2 * ((o.qh[i] >> 12) & 7) + 1);
            const float dd = d * ((o.qh[i] & 0x8000) ? -1.f - IQ1S_DELTA : -1.f + IQ1S_DELTA);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t g = grid[((o.qs[i] >> (8 * l)) & 0xff) | (((o.qh[i] >> (3 * l)) & 7) << 8)];
                f16x8 v;
                if (DEC == 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (g >> (8 * (j & 3) + 4 * (j >> 2))) & 0xf;
                        v[j] = (_Float16) __builtin_fmaf((float) q, d, dd);
                    }
                } else {
                    // nibble j sits at bit 8 (j & 3) + 4 (j >> 2): lo bytes = q0..q3, hi bytes = q4..q7
                    const uint32_t lo = g & 0x0f0f0f0fu, hi = (g >> 4) & 0x0f0f0f0fu;
                    const uint32_t p[4] = {__builtin_amdgcn_perm(0u, lo, 0x0c010c00u) | 0x64006400u,
                                           __builtin_amdgcn_perm(0u, lo, 0x0c030c02u) | 0x64006400u,
                                           __builtin_amdgcn_perm(0u, hi, 0x0c010c00u) | 0x64006400u,
                                           __builtin_amdgcn_perm(0u, hi, 0x0c030c02u) | 0x64006400u};
                    const f16x2 dh = {(_Float16) d, (_Float16) d}, ddh = {(_Float16) dd, (_Float16) dd};
                    const f16x2 m = {(_Float16) -1024.f, (_Float16) -1024.f};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const f16x2 q = __builtin_bit_cast(f16x2, p[j]) + m;
                        const f16x2 r = __builtin_elementwise_fma(q, dh, ddh);
                        v[2 * j] = r[0];
                        v[2 * j + 1] = r[1];
                    }
                }
                *(f16x8*) (wd + 8 * l) = v;
            }
        }
#pragma unroll
        for (int i = 0; i < UA; ++i) {
            const int u = t + i * NTH;
            if (C::NUA % NTH != 0 && u >= C::NUA) continue;
            _Float16* xd = &Xl[buf][(u / PARTS) * kLd + (u % PARTS) * 16];
            if (ABL & 2) {
                *(f16x8*) xd = f16x8{};
                *(f16x8*) (xd + 8) = f16x8{};
            } else if (XH) {
                *(uint4*) xd = o.x[i][0];
                *(uint4*) (xd + 8) = o.x[i][1];
            } else {
                f16x8 a, c;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] = (_Float16) __builtin_bit_cast(float, ((const uint32_t*) &o.x[i][0])[j]);
                    c[j] = (_Float16) __builtin_bit_cast(float, ((const uint32_t*) &o.x[i][2])[j]);
                }
                *(f16x8*) xd = a;
                *(f16x8*) (xd + 8) = c;
            }
        }
    };

    const int lane = threadIdx.x, l16 = lane & 15, hi = lane >> 4, wv = threadIdx.y;
    const int wrw = (wv % C::RW) * 16 * MW, wt = (wv / C::RW) * 16 * NW;
    const int nb = max(0, min(NW, (cnt - wt + 15) / 16));   // this wave's live token tiles
    f32x8 acc[MW][NW];
#pragma unroll
    for (int a = 0; a < MW; ++a)
#pragma unroll
        for (int b = 0; b < NW; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][b][i] = 0.f;

    const int S = k / KS;
    Raw raw;
    load(0, raw);
    __syncthreads();   // grid table
    store(raw, 0);
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        const int buf = s & 1;
        if (s + 1 < S) load(s + 1, raw);
        if (!(ABL & 4) && nb > 0) {
#pragma unroll
            for (int kq = 0; kq < KS / 16; ++kq) {
                f16x16 A[MW], B[NW];
#pragma unroll
                for (int a = 0; a < MW; ++a) A[a] = lds16(&Wl[buf][(wrw + a * 16 + l16) * kLd + kq * 16]);
#pragma unroll
                for (int b = 0; b < NW; ++b) B[b] = lds16(&Xl[buf][(wt + b * 16 + l16) * kLd + kq * 16]);
#pragma unroll
                for (int b = 0; b < NW; ++b)
                    if (b < nb)
#pragma unroll
                        for (int a = 0; a < MW; ++a) acc[a][b] = wmma16(A[a], B[b], acc[a][b]);
            }
        }
        if (ABL & 4)   // keep the staging live without the products
            acc[0][0][0] += (float) Wl[buf][(wrw + l16) * kLd + (s % KS)] * (float) Xl[buf][(wt + l16) * kLd + hi];
        if (s + 1 < S) store(raw, buf ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < NW; ++b) {
        const int tr = wt + b * 16 + l16;
        if (b >= nb || tr >= cnt) continue;
        float* o = dst + (int64_t) ids[r0 + tr] * ld_dst + row0 + wrw + hi;
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[a * 16 + 2 * i] = acc[a][b][i];
    }
}

template <int BM, int KS, int MW, int NW, int DEC, int XH, int ABL>
int launch_iq1s(const void* w, size_t expert_bytes, int n, int k, int n_experts, const void* x, int64_t ldx, int div,
                const int32_t* bounds, const int32_t* ids, int64_t max_rows, float* dst, int64_t ld_dst,
                hipStream_t stream) {
    using C = Cfg<BM, KS, MW, NW>;
    if (n % BM != 0 || k % KS != 0) return 1;
    const dim3 grid((unsigned) ((max_rows + kBT - 1) / kBT), (unsigned) (n / BM), (unsigned) n_experts);
    hipLaunchKernelGGL((k_ds_moe_f16_iq1s<BM, KS, MW, NW, DEC, XH, ABL>), grid, dim3(32, C::NWV), 0, stream,
                       (const uint8_t*) w, expert_bytes, k, x, ldx, div, bounds, ids, dst, ld_dst);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}


}  // namespace

/// talus_ds_moe_f16: one routed product (as tk_prefill_moe_mmq_l: experts [n_experts] of expert_bytes each, rows
/// sorted by expert with absolute bounds[n_experts + 1], output rows ids[r] of dst) from activation rows x[ids[r] / div]
/// (row stride ldx elements; x_half 0 = FP32, 1 = FP16). variant 0 = the first prototype (128 x 64 blocks, FP32 decode
/// math, FP32 rows only); 1 = the bench-tuned set (tools/ds41_moe_f16_bench.cu): FP16 rows 128 x 64 /
/// 2 x 2 waves, FP32 rows 256 x 32 / 4 x 2 waves, packed FP16 decode. 0 = done, 1 = not supported (type / shape; the
/// caller takes MMQ), -1 = error.
extern "C" int talus_ds_moe_f16(const void* w, int ggml_type, size_t expert_bytes, int n, int k, int n_experts,
                                const void* x, int x_half, int64_t ldx, int div, const int32_t* bounds,
                                const int32_t* ids, int64_t max_rows, float* dst, int64_t ld_dst, int variant,
                                void* stream) {
    if (ggml_type != 19 /* GGML_TYPE_IQ1_S */ || n % kBM != 0 || k % QK_K != 0 || ldx % 8 != 0 || div < 1 ||
        (x_half && variant == 0))
        return 1;
    if (max_rows <= 0 || n_experts <= 0) return 0;
    const hipStream_t st = (hipStream_t) stream;
    if (variant == 0)
        return launch_iq1s<128, 64, 2, 2, 0, 0, 0>(w, expert_bytes, n, k, n_experts, x, ldx, div, bounds, ids, max_rows,
                                                   dst, ld_dst, st);
    if (x_half)
        return launch_iq1s<128, 64, 2, 2, 1, 1, 0>(w, expert_bytes, n, k, n_experts, x, ldx, div, bounds, ids, max_rows,
                                                   dst, ld_dst, st);
    if (n % 256 == 0)
        return launch_iq1s<256, 32, 4, 2, 1, 0, 0>(w, expert_bytes, n, k, n_experts, x, ldx, div, bounds, ids, max_rows,
                                                   dst, ld_dst, st);
    return launch_iq1s<128, 64, 2, 2, 1, 0, 0>(w, expert_bytes, n, k, n_experts, x, ldx, div, bounds, ids, max_rows,
                                               dst, ld_dst, st);
}
