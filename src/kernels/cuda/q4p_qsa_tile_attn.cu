// src/kernels/cuda/q4p_qsa_tile_attn.cu - see include/strata/kernels/q4p_qsa_tile_attn.hpp.
// q4-prefill  ): the QSA prompt attention over tiles of TQ = 4 neighbouring queries for FP16 K/V pools
// (the engine's default --kv fp16), gfx11 matrix cores.  The structure of fnp_qsa_tile_attn.cu (int8 K/V, FN's 12 query
// heads per KV head) with the compiled GQA (Qwen4-35B: 8) and the K/V rows staged as they are stored (FP16):
//   1. the union of the tile's 4 ascending selections (merge path in LDS), entries cell << 4 | query mask;
//   2. per chunk of 32 union cells: K and V staged once in LDS for all TQ * G rows; q.k with an FP16 image of q (the
//      PA_FAST arithmetic: scaled by a power of two per query so its largest |q| sits at 2^13..2^14), FP32 sums; online
//      softmax per row in FP32 (exp2); p.v with FP16 p, FP32 sums.
// Rounding-level against the default path (qsa_decode_attn_batch, FP32 throughout): opt-in, quality-gated.
#include "strata/kernels/q4p_qsa_tile_attn.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#if !defined(STRATA_GEOMETRY_QWEN4_35B)
// The tile kernel stages each chunk's K/V rows in registers as whole 16-byte pieces per thread, which the Qwen4
// geometry's GQA satisfies and the other compiled geometries do not; there the entry points decline, so the QSA
// prompt attention keeps its previous kernel.
namespace strata::kernels {

bool q4p_tile_attn_requested() { return false; }

uint64_t q4p_qsa_tile_scratch_bytes(int64_t, int64_t) { return 0; }

bool q4p_qsa_tile_attn_f16(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                           float*, int64_t, void*, void*) {
    return false;
}

}  // namespace strata::kernels
#else
namespace strata::kernels {
namespace {

constexpr int HD = 256, G = (int) strata::core::kCompiledGqa, TQ = 4, ROWS = TQ * G, MT = ROWS / 16, NGRP = HD / 64;
static_assert(ROWS % 16 == 0, "the tile's rows are whole WMMA tiles");
static_assert(TQ == 4, "the union kernel merges 4 lists");
static_assert(TQ == kQ4pTileQ, "the header's tile size (the Qwen4 prompt cuts snap to it)");
constexpr int CH = 32;                  // union cells per chunk
constexpr int THREADS = 32 * MT * NGRP; // a wave per (row tile, 64-dim group)
static_assert(THREADS == ROWS * 8, "the softmax step takes 8 threads per row");
constexpr int KLD = HD + 8;             // staged K / V row stride (halves; 16-byte rows, offset banks)
constexpr int UT = 256;                 // union kernel threads

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define Q4P_TA_GFX11 1
#else
#define Q4P_TA_GFX11 0
#endif
typedef _Float16 th16 __attribute__((ext_vector_type(16)));
typedef float tf8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ tf8 twmma(th16 a, th16 b, tf8 c) {
#if Q4P_TA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

// ---- 1. the union of a tile's selections (as fnp_qsa_tile_attn.cu): key = cell * 16 + (1 << query)
__device__ __forceinline__ int lkey(const int32_t* ids, int i, int x) { return ids[x] * 16 + (1 << i); }
template <typename FA, typename FB>
__device__ __forceinline__ int merge_split(int d, int la, int lb, FA a, FB b) {
    int lo = d - lb > 0 ? d - lb : 0, hi = d < la ? d : la;
    while (lo < hi) {
        const int i = (lo + hi) >> 1;
        if (a(i) < b(d - 1 - i)) lo = i + 1; else hi = i;
    }
    return lo;
}
__global__ void __launch_bounds__(UT) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                   int64_t cap, int64_t n_q, int32_t* __restrict__ uni,
                                                   int32_t* __restrict__ ucount) {
    extern __shared__ int32_t sm[];   // ab [2 cap] | cd [2 cap] | scan [UT]
    const int64_t tile = blockIdx.x;
    const int t = threadIdx.x;
    int len[TQ];
    const int32_t* lst[TQ];
#pragma unroll
    for (int i = 0; i < TQ; ++i) {
        const int64_t qi = tile * TQ + i;
        len[i] = qi < n_q ? steps[qi * kStepCount + kStepWidth] : 0;
        lst[i] = ids + (qi < n_q ? qi : 0) * cap;
    }
    int32_t* ab = sm;
    int32_t* cd = sm + 2 * cap;
    int* scan = (int*) (sm + 4 * cap);
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int ia = 2 * pr, ib = 2 * pr + 1, la = len[ia], lb = len[ib], L = la + lb;
        const int32_t *A = lst[ia], *B = lst[ib];
        int32_t* out = pr ? cd : ab;
        const int seg = (L + UT - 1) / UT, d0 = min(L, t * seg), d1 = min(L, d0 + seg);
        int i = merge_split(d0, la, lb, [&](int x) { return lkey(A, ia, x); }, [&](int x) { return lkey(B, ib, x); });
        int j = d0 - i;
        for (int d = d0; d < d1; ++d) {
            const bool takea = j >= lb || (i < la && lkey(A, ia, i) < lkey(B, ib, j));
            out[d] = takea ? lkey(A, ia, i++) : lkey(B, ib, j++);
        }
    }
    __syncthreads();
    const int la = len[0] + len[1], lb = len[2] + len[3], L = la + lb;
    const int seg = (L + UT - 1) / UT, d0 = min(L, t * seg), d1 = min(L, d0 + seg);
    auto A = [&](int x) { return ab[x]; };
    auto B = [&](int x) { return cd[x]; };
    const int i0 = merge_split(d0, la, lb, A, B), j0 = d0 - i0;
    int prev = -1;
    if (d0 > 0) {
        const int pa = i0 > 0 ? ab[i0 - 1] : -1, pb = j0 > 0 ? cd[j0 - 1] : -1;
        prev = (pa > pb ? pa : pb) >> 4;
    }
    int heads = 0;
    {
        int i = i0, j = j0, pc = prev;
        for (int d = d0; d < d1; ++d) {
            const bool takea = j >= lb || (i < la && ab[i] < cd[j]);
            const int k = takea ? ab[i++] : cd[j++];
            heads += (k >> 4) != pc;
            pc = k >> 4;
        }
    }
    scan[t] = heads;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int x = 0; x < UT; ++x) { const int c = scan[x]; scan[x] = a; a += c; }
        ucount[tile] = a;
    }
    __syncthreads();
    int w = scan[t];
    int32_t* u = uni + tile * (int64_t) TQ * cap;
    {
        int i = i0, j = j0, pc = prev, cur = -1, mask = 0;
        bool open = false;
        auto take = [&]() { const bool ta = j >= lb || (i < la && ab[i] < cd[j]); return ta ? ab[i++] : cd[j++]; };
        for (int d = d0; d < d1; ++d) {
            const int k = take();
            if ((k >> 4) != pc) {
                if (open) u[w++] = cur * 16 | mask;
                open = true;
                cur = k >> 4;
                mask = k & 15;
            } else if (open) {
                mask |= k & 15;
            }
            pc = k >> 4;
        }
        if (open) {
            for (int d = d1; d < L && d < d1 + TQ; ++d) {
                const int k = take();
                if ((k >> 4) != cur) break;
                mask |= k & 15;
            }
            u[w++] = cur * 16 | mask;
        }
    }
}

// ---- 2. the attention over the union, FP16 K/V
struct alignas(16) TileSmem {
    _Float16 k[CH][KLD];
    _Float16 v[CH][KLD];
    float part[NGRP][ROWS][CH + 1];       // q.k per dim group; p aliases part[0]
    int mask[CH];
    float alpha[ROWS];
    float lsum[ROWS];
    float mrow[ROWS];
    unsigned qmax[TQ];
};

__global__ void __launch_bounds__(THREADS) tile_attn_f16_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                const int32_t* __restrict__ uni,
                                                                const int32_t* __restrict__ ucount, int64_t cap,
                                                                int64_t n_q, int n_kv_heads, int page_size,
                                                                float scale_log2, float* __restrict__ attn) {
#if Q4P_TA_GFX11
    __shared__ TileSmem S;
    float(*PS)[CH + 1] = S.part[0];
    const int64_t tile = blockIdx.x;
    const int kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int mt = wave / NGRP, g = wave % NGRP, col = lane & 15, half = lane >> 4;
    const int64_t q0 = tile * TQ;
    if (t < TQ) S.qmax[t] = 0u;
    if (t < ROWS) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    for (int i = t; i < ROWS * HD; i += THREADS) {
        const int r = i / HD, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float x = fabsf(q[(q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + i % HD]);
        atomicMax(&S.qmax[qq], __float_as_uint(x));
    }
    __syncthreads();
    th16 qh[4];
    {
        const int r = 16 * mt + col, qq = r / G;
        const bool ok = q0 + qq < n_q;
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        const float* src = q + (ok ? (q0 + qq) : 0) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < 16; ++i) qh[kk][i] = (_Float16) (ok ? src[16 * kk + i] * qup : 0.0f);
    }
    float qdown[TQ];
#pragma unroll
    for (int qq = 0; qq < TQ; ++qq) {
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        qdown[qq] = ldexpf(scale_log2, qe - 14);
    }
    tf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nu = ucount[tile];
    const int32_t* u = uni + tile * (int64_t) TQ * cap;
    // the K / V rows of a chunk into registers (each thread NL 16-byte pieces, the same pieces every chunk), so the next
    // chunk's loads are in flight while this one computes; the staged values are the same as a load at use (bitwise)
    constexpr int NL = 2 * CH * (HD / 8) / THREADS;
    static_assert(NL * THREADS == 2 * CH * (HD / 8), "whole pieces per thread");
    auto cell_row = [&](int c) -> long long {
        if (c >= nu) return -1;
        const int cell = u[c] >> 4;
        const long long page = (long long) p.page_table[cell / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    uint4 pre[NL];
    auto fetch = [&](int c0) {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * THREADS;
            const int which = i / (CH * (HD / 8)), r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            const long long row = cell_row(c0 + r);
            pre[j] = row >= 0 ? *reinterpret_cast<const uint4*>((which ? p.v_pool : p.k_pool) + row * HD + 8 * q8)
                              : make_uint4(0, 0, 0, 0);
        }
    };
    if (nu > 0) fetch(0);
    for (int c0 = 0; c0 < nu; c0 += CH) {
        __syncthreads();   // every wave is done with the previous chunk's K, V, p and masks
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * THREADS;
            const int which = i / (CH * (HD / 8)), r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            *reinterpret_cast<uint4*>(which ? &S.v[r][8 * q8] : &S.k[r][8 * q8]) = pre[j];
        }
        if (t < CH) {
            int mask = 0;
            if (c0 + t < nu) mask = cell_row(c0 + t) >= 0 ? (u[c0 + t] & 15) : 0;   // a non-resident block: masked
            S.mask[t] = mask;
        }
        __syncthreads();
        if (c0 + CH < nu) fetch(c0 + CH);
        // q.k over this wave's 64 dims for its 16 rows and the chunk's two 16-cell tiles
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            tf8 s = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const th16 b = *reinterpret_cast<const th16*>(&S.k[nt * 16 + col][64 * g + 16 * kk]);
                s = twmma(qh[kk], b, s);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) S.part[g][16 * mt + 2 * i + half][nt * 16 + col] = s[i];
        }
        __syncthreads();
        {
            const int r = t >> 3, sub = t & 7, qq = r / G;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (S.mask[c] >> qq) & 1
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown[qq]
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                PS[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? (m_new == -INFINITY ? 1.0f : 0.0f) : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this wave's 64 dims for its 16 rows: 4 tiles of 16 dims, 2 k-steps of 16 cells
        {
            tf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;
                th16 ah;
#pragma unroll
                for (int i = 0; i < 16; ++i) ah[i] = (_Float16) PS[16 * mt + col][cb + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    th16 b;
#pragma unroll
                    for (int i = 0; i < 16; ++i) b[i] = S.v[cb + i][64 * g + 16 * j + col];
                    tmp[j] = twmma(ah, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[16 * mt + 2 * i + half];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 16 * mt + 2 * i + half, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float l = S.lsum[r];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float* o = attn + (q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[16 * j] = acc[j][i] * inv;
    }
#else
    __builtin_trap();
#endif
}

// ---- 3. merge12 P1: the DENSE rows of a prompt chunk (n_kv <= the selection width: the selection is the identity, cells
// 0..pos in order). The same per-row arithmetic as tile_attn_f16_kernel - the same FP16 image of q (power of two per
// query), the same 64-dim WMMA partials summed in the same order, the same 32-cell chunks of the (now implicit) cell list
// 0..max pos, the same online softmax and p.v - so every row's output is the same bits; what changes is DQ = 8 queries
// per block (each chunk's K / V staged once for 8 queries instead of 4) and no union / selection lists. A row's extra
// chunks past its own position are fully masked: e = 0, alpha = 1, its sums unchanged. K and V share one LDS buffer
// (K for q.k, then V for p.v) so the 64-row block fits.
constexpr int DQ = 8, DROWS = DQ * G, DMT = DROWS / 16, DTHREADS = 32 * DMT * NGRP;
static_assert(DTHREADS == DROWS * 8, "the softmax step takes 8 threads per row");
static_assert(DTHREADS <= 1024, "one block");
struct alignas(16) DenseSmem {
    _Float16 kv[CH][KLD];                   // K for q.k, then V for p.v
    float part[NGRP][DROWS][CH + 1];         // q.k per dim group; p aliases part[0]
    int mask[CH];
    float alpha[DROWS];
    float lsum[DROWS];
    float mrow[DROWS];
    unsigned qmax[DQ];
};
// GATE (merge12 P1b): the output gate in the epilogue - out16[t][h][d] = fp16(a * (1 / (1 + exp(-gate)))) with gate the
// second half of the head's 512 values in qf - the expression gate_attn evaluates on the same FP32 a (the same bits), so the
// FP32 attention rows and the separate gate pass are not needed for these rows
template <bool GATE>
__global__ void __launch_bounds__(DTHREADS) dense_attn_f16_kernel(const float* __restrict__ q, QsaAttnPools p, int64_t n_q,
                                                                  int64_t pos0, int n_kv_heads, int page_size,
                                                                  float scale_log2, float* __restrict__ attn,
                                                                  const float* __restrict__ qf, uint16_t* __restrict__ out16,
                                                                  int64_t ld16) {
#if Q4P_TA_GFX11
    __shared__ DenseSmem S;
    float(*PS)[CH + 1] = S.part[0];
    const int64_t tile = blockIdx.x;
    const int kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int mt = wave / NGRP, g = wave % NGRP, col = lane & 15, half = lane >> 4;
    const int64_t q0 = tile * DQ;
    const int64_t nqt = n_q - q0 < DQ ? n_q - q0 : DQ;             // the block's queries
    const int nu = (int) (pos0 + q0 + nqt);                         // cells 0 .. the last query's position
    if (t < DQ) S.qmax[t] = 0u;
    if (t < DROWS) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    for (int i = t; i < DROWS * HD; i += DTHREADS) {
        const int r = i / HD, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float x = fabsf(q[(q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + i % HD]);
        atomicMax(&S.qmax[qq], __float_as_uint(x));
    }
    __syncthreads();
    th16 qh[4];
    {
        const int r = 16 * mt + col, qq = r / G;
        const bool ok = q0 + qq < n_q;
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        const float* src = q + (ok ? (q0 + qq) : 0) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < 16; ++i) qh[kk][i] = (_Float16) (ok ? src[16 * kk + i] * qup : 0.0f);
    }
    float qdown[DQ];
#pragma unroll
    for (int qq = 0; qq < DQ; ++qq) {
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        qdown[qq] = ldexpf(scale_log2, qe - 14);
    }
    tf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    constexpr int NL = 2 * CH * (HD / 8) / DTHREADS;   // K pieces then V pieces
    static_assert(NL * DTHREADS == 2 * CH * (HD / 8), "whole pieces per thread");
    static_assert(NL % 2 == 0, "pieces 0..NL/2-1 are K, NL/2.. are V");
    auto cell_row = [&](int c) -> long long {
        if (c >= nu) return -1;
        const long long page = (long long) p.page_table[c / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (c % page_size) : -1;
    };
    uint4 pre[NL];
    auto fetch = [&](int c0) {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * DTHREADS;
            const int which = i / (CH * (HD / 8)), r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            const long long row = cell_row(c0 + r);
            pre[j] = row >= 0 ? *reinterpret_cast<const uint4*>((which ? p.v_pool : p.k_pool) + row * HD + 8 * q8)
                              : make_uint4(0, 0, 0, 0);
        }
    };
    auto stage = [&](int which) {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * DTHREADS;
            if (i / (CH * (HD / 8)) != which) continue;
            const int r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            *reinterpret_cast<uint4*>(&S.kv[r][8 * q8]) = pre[j];
        }
    };
    if (nu > 0) fetch(0);
    for (int c0 = 0; c0 < nu; c0 += CH) {
        __syncthreads();   // every wave is done with the previous chunk's V, p and masks
        stage(0);          // K
        if (t < CH) {
            int mask = 0;
            const int c = c0 + t;
            if (c < nu && cell_row(c) >= 0)
                for (int qq = 0; qq < DQ; ++qq)
                    if (q0 + qq < n_q && c <= pos0 + q0 + qq) mask |= 1 << qq;
            S.mask[t] = mask;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            tf8 sc = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const th16 b = *reinterpret_cast<const th16*>(&S.kv[nt * 16 + col][64 * g + 16 * kk]);
                sc = twmma(qh[kk], b, sc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) S.part[g][16 * mt + 2 * i + half][nt * 16 + col] = sc[i];
        }
        __syncthreads();   // q.k done: the buffer takes V, the next chunk's pieces may load
        stage(1);          // V
        if (c0 + CH < nu) fetch(c0 + CH);
        {
            const int r = t >> 3, sub = t & 7, qq = r / G;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (S.mask[c] >> qq) & 1
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown[qq]
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                PS[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? (m_new == -INFINITY ? 1.0f : 0.0f) : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        {
            tf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;
                th16 ah;
#pragma unroll
                for (int i = 0; i < 16; ++i) ah[i] = (_Float16) PS[16 * mt + col][cb + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    th16 b;
#pragma unroll
                    for (int i = 0; i < 16; ++i) b[i] = S.kv[cb + i][64 * g + 16 * j + col];
                    tmp[j] = twmma(ah, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[16 * mt + 2 * i + half];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 16 * mt + 2 * i + half, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float l = S.lsum[r];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        if constexpr (GATE) {
            const int h = kvh * G + r % G;
            const float* gt = qf + (q0 + qq) * n_head * 512 + (size_t) h * 512 + 256 + 64 * g + col;
            uint16_t* o16 = out16 + (q0 + qq) * ld16 + (size_t) h * HD + 64 * g + col;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                o16[16 * j] = __half_as_ushort(__float2half_rn((acc[j][i] * inv) * (1.0f / (1.0f + expf(-gt[16 * j])))));
        } else {
            float* o = attn + (q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[16 * j] = acc[j][i] * inv;
        }
    }
#else
    __builtin_trap();
#endif
}

// ---- 4. Phase 1 Lever 3: 8-query sparse attention (extends P1 dense_attn_f16 to sparse rows >= 2048).
// Merges pairs of 4-query unions (cell << 4 | mask4) into 8-query unions (cell << 8 | mask8), then runs the exact
// 8-query (64-row, 512-thread) WMMA kernel with fused output gate.
__global__ void __launch_bounds__(UT) union8_merge_kernel(const int32_t* __restrict__ uni4,
                                                          const int32_t* __restrict__ ucount4, int64_t tiles4,
                                                          int64_t cap, int32_t* __restrict__ uni8,
                                                          int32_t* __restrict__ ucount8) {
    __shared__ int scan[UT];
    const int64_t t8 = blockIdx.x;
    const int t = threadIdx.x;
    const int64_t t4a = 2 * t8, t4b = t4a + 1;
    const int la = ucount4[t4a];
    const int lb = t4b < tiles4 ? ucount4[t4b] : 0;
    const int32_t* A = uni4 + t4a * (int64_t) TQ * cap;
    const int32_t* B = lb > 0 ? (uni4 + t4b * (int64_t) TQ * cap) : nullptr;
    const int L = la + lb;
    const int seg = (L + UT - 1) / UT, d0 = min(L, t * seg), d1 = min(L, d0 + seg);
    auto ak = [&](int x) -> uint32_t { return ((uint32_t) (A[x] >> 4)) << 1; };
    auto bk = [&](int x) -> uint32_t { return (((uint32_t) (B[x] >> 4)) << 1) | 1u; };
    const int i0 = merge_split(d0, la, lb, ak, bk), j0 = d0 - i0;
    int prev = -1;
    if (d0 > 0) {
        const int pa = i0 > 0 ? (A[i0 - 1] >> 4) : -1;
        const int pb = j0 > 0 ? (B[j0 - 1] >> 4) : -1;
        prev = pa > pb ? pa : pb;
    }
    int heads = 0;
    {
        int i = i0, j = j0, pc = prev;
        for (int d = d0; d < d1; ++d) {
            const bool ta = j >= lb || (i < la && ak(i) < bk(j));
            const int cell = ta ? (A[i++] >> 4) : (B[j++] >> 4);
            heads += (cell != pc);
            pc = cell;
        }
    }
    scan[t] = heads;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int x = 0; x < UT; ++x) { const int c = scan[x]; scan[x] = a; a += c; }
        ucount8[t8] = a;
    }
    __syncthreads();
    int w = scan[t];
    int32_t* out = uni8 + t8 * (int64_t) DQ * cap;
    {
        int i = i0, j = j0, pc = prev, cur = -1, mask = 0;
        bool open = false;
        for (int d = d0; d < d1; ++d) {
            const bool ta = j >= lb || (i < la && ak(i) < bk(j));
            const int raw = ta ? A[i++] : B[j++];
            const int cell = raw >> 4;
            const int m = ta ? (raw & 15) : ((raw & 15) << 4);
            if (cell != pc) {
                if (open) out[w++] = (cur << 8) | mask;
                open = true;
                cur = cell;
                mask = m;
            } else if (open) {
                mask |= m;
            }
            pc = cell;
        }
        if (open) {
            if (d1 < L) {
                const bool ta = j >= lb || (i < la && ak(i) < bk(j));
                const int raw = ta ? A[i] : B[j];
                if ((raw >> 4) == cur) mask |= ta ? (raw & 15) : ((raw & 15) << 4);
            }
            out[w++] = (cur << 8) | mask;
        }
    }
}

template <bool GATE>
__global__ void __launch_bounds__(DTHREADS) sparse8_attn_f16_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ uni,
                                                                    const int32_t* __restrict__ ucount, int64_t cap,
                                                                    int64_t n_q, int n_kv_heads, int page_size,
                                                                    float scale_log2, float* __restrict__ attn,
                                                                    const float* __restrict__ qf,
                                                                    uint16_t* __restrict__ out16, int64_t ld16) {
#if Q4P_TA_GFX11
    __shared__ DenseSmem S;
    float(*PS)[CH + 1] = S.part[0];
    const int64_t tile = blockIdx.x;
    const int kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int mt = wave / NGRP, g = wave % NGRP, col = lane & 15, half = lane >> 4;
    const int64_t q0 = tile * DQ;
    const int32_t* u = uni + tile * (int64_t) DQ * cap;
    const int nu = ucount[tile];
    if (t < DQ) S.qmax[t] = 0u;
    if (t < DROWS) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    for (int i = t; i < DROWS * HD; i += DTHREADS) {
        const int r = i / HD, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float x = fabsf(q[(q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + i % HD]);
        atomicMax(&S.qmax[qq], __float_as_uint(x));
    }
    __syncthreads();
    th16 qh[4];
    {
        const int r = 16 * mt + col, qq = r / G;
        const bool ok = q0 + qq < n_q;
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        const float* src = q + (ok ? (q0 + qq) : 0) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < 16; ++i) qh[kk][i] = (_Float16) (ok ? src[16 * kk + i] * qup : 0.0f);
    }
    float qdown[DQ];
#pragma unroll
    for (int qq = 0; qq < DQ; ++qq) {
        int qe = 0;
        const float qm = __uint_as_float(S.qmax[qq]);
        if (qm > 0.0f) frexpf(qm, &qe);
        qdown[qq] = ldexpf(scale_log2, qe - 14);
    }
    tf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    constexpr int NL = 2 * CH * (HD / 8) / DTHREADS;
    auto cell_row = [&](int c) -> long long {
        if (c >= nu) return -1;
        const int cell = u[c] >> 8;
        const long long page = (long long) p.page_table[cell / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    uint4 pre[NL];
    auto fetch = [&](int c0) {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * DTHREADS;
            const int which = i / (CH * (HD / 8)), r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            const long long row = cell_row(c0 + r);
            pre[j] = row >= 0 ? *reinterpret_cast<const uint4*>((which ? p.v_pool : p.k_pool) + row * HD + 8 * q8)
                              : make_uint4(0, 0, 0, 0);
        }
    };
    auto stage = [&](int which) {
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int i = t + j * DTHREADS;
            if (i / (CH * (HD / 8)) != which) continue;
            const int r = (i / (HD / 8)) % CH, q8 = i % (HD / 8);
            *reinterpret_cast<uint4*>(&S.kv[r][8 * q8]) = pre[j];
        }
    };
    if (nu > 0) fetch(0);
    for (int c0 = 0; c0 < nu; c0 += CH) {
        __syncthreads();
        stage(0);
        if (t < CH) {
            const int c = c0 + t;
            S.mask[t] = (c < nu && cell_row(c) >= 0) ? (u[c] & 0xff) : 0;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            tf8 sc = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const th16 b = *reinterpret_cast<const th16*>(&S.kv[nt * 16 + col][64 * g + 16 * kk]);
                sc = twmma(qh[kk], b, sc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) S.part[g][16 * mt + 2 * i + half][nt * 16 + col] = sc[i];
        }
        __syncthreads();
        stage(1);
        if (c0 + CH < nu) fetch(c0 + CH);
        {
            const int r = t >> 3, sub = t & 7, qq = r / G;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = (S.mask[c] >> qq) & 1
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown[qq]
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (x[j] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(x[j] - m_new);
                PS[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? (m_new == -INFINITY ? 1.0f : 0.0f) : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        {
            tf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = tf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;
                th16 ah;
#pragma unroll
                for (int i = 0; i < 16; ++i) ah[i] = (_Float16) PS[16 * mt + col][cb + i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    th16 b;
#pragma unroll
                    for (int i = 0; i < 16; ++i) b[i] = S.kv[cb + i][64 * g + 16 * j + col];
                    tmp[j] = twmma(ah, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[16 * mt + 2 * i + half];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 16 * mt + 2 * i + half, qq = r / G;
        if (q0 + qq >= n_q) continue;
        const float l = S.lsum[r];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        if constexpr (GATE) {
            const int h = kvh * G + r % G;
            const float* gt = qf + (q0 + qq) * n_head * 512 + (size_t) h * 512 + 256 + 64 * g + col;
            uint16_t* o16 = out16 + (q0 + qq) * ld16 + (size_t) h * HD + 64 * g + col;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                o16[16 * j] = __half_as_ushort(__float2half_rn((acc[j][i] * inv) * (1.0f / (1.0f + expf(-gt[16 * j])))));
        } else {
            float* o = attn + (q0 + qq) * n_head * HD + (size_t) (kvh * G + r % G) * HD + 64 * g + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) o[16 * j] = acc[j][i] * inv;
        }
    }
#else
    __builtin_trap();
#endif
}

bool gfx11_device() {
    static int known[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        cudaDeviceProp prop;
        known[dev] = cudaGetDeviceProperties(&prop, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(prop.gcnArchName) ? 1 : 2;
        cudaGetLastError();
    }
    return known[dev] == 1;
}

}  // namespace

bool q4p_tile_attn_requested() {
    static const bool on = [] { const char* e = std::getenv("STRATA_Q4P_TILE_ATTN"); return e != nullptr && e[0] == '1'; }();
    return on;
}

bool q4p_dense_attn_requested() {
    static const bool on = [] { const char* e = std::getenv("STRATA_Q4P_DENSE_ATTN"); return e != nullptr && e[0] == '1'; }();
    return on;
}

int64_t q4p_dense_rows(int64_t pos0, int64_t n_q, const QsaShapes& s) {
    // a query at position pos has n_kv = pos + 1 cells; the selection is the identity while n_kv <= its width
    const int64_t w = s.idx_top_k + s.idx_block - 1;
    int64_t n = w - pos0;                 // rows 0 .. n - 1 have pos0 + row + 1 <= w
    if (n <= 0) return 0;
    if (n > n_q) n = n_q;
    if (n < n_q) n -= n % kQ4pTileQ;      // the rows after keep the tile path's grouping from the chunk start
    return n;
}

bool q4p_qsa_dense_attn_f16(const float* q, const QsaAttnPools& pools, const QsaShapes& s, float* attn, int64_t n_q,
                            int64_t pos0, void* stream, const float* qf, uint16_t* out16, int64_t ld16) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || pools.k_pool == nullptr || pools.v_pool == nullptr ||
        pools.page_table == nullptr || !gfx11_device())
        return false;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "talus: STRATA_Q4P_DENSE_ATTN=1: the prompt rows within the selection width on the dense %d-query kernel (merge12 P1)\n", DQ);
    }
    const int64_t tiles = (n_q + DQ - 1) / DQ;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t t0 = 0; t0 < tiles; t0 += 65535) {
        const int64_t nb = tiles - t0 < 65535 ? tiles - t0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const int64_t r0 = t0 * DQ;
        if (out16 != nullptr) {
            const int64_t ld = ld16 > 0 ? ld16 : s.n_head * HD;
            dense_attn_f16_kernel<true><<<grid, DTHREADS, 0, (cudaStream_t) stream>>>(
                q + r0 * s.n_head * HD, pools, n_q - r0, pos0 + r0, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr,
                qf + r0 * s.n_head * 512, out16 + r0 * ld, ld);
        } else {
            dense_attn_f16_kernel<false><<<grid, DTHREADS, 0, (cudaStream_t) stream>>>(
                q + r0 * s.n_head * HD, pools, n_q - r0, pos0 + r0, (int) s.n_head_kv, (int) s.page_size, scale_log2,
                attn + r0 * s.n_head * HD, nullptr, nullptr, 0);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4p_qsa_dense_attn_f16: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

uint64_t q4p_qsa_tile_scratch_bytes(int64_t n_q, int64_t cap) {
    const int64_t tiles = (n_q + TQ - 1) / TQ;
    return (uint64_t) tiles * (uint64_t) (TQ * cap + 1) * 4 + 256;
}

bool q4p_qsa_tile_attn_f16(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* scratch, void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || pools.k_pool == nullptr || pools.v_pool == nullptr ||
        pools.page_table == nullptr || scratch == nullptr || cap <= 0 || cap > (1 << 20) || !gfx11_device())
        return false;
    const int64_t tiles = (n_q + TQ - 1) / TQ;
    int32_t* uni = (int32_t*) scratch;
    int32_t* ucount = uni + tiles * TQ * cap;
    const cudaStream_t st = (cudaStream_t) stream;
    const size_t usm = (size_t) (4 * cap + UT) * 4;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(union_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) 65536);
        attr = true;
    }
    if (usm > 65536) return false;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "talus: STRATA_Q4P_TILE_ATTN=1: the QSA prompt attention over %d-query tiles on FP16 K/V (q4-prefill)\n", TQ);
    }
    union_kernel<<<(unsigned) tiles, UT, usm, st>>>(ids, steps, cap, n_q, uni, ucount);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t t0 = 0; t0 < tiles; t0 += 65535) {
        const int64_t nb = tiles - t0 < 65535 ? tiles - t0 : 65535;
        tile_attn_f16_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, 0, st>>>(
            q + t0 * TQ * s.n_head * HD, pools, uni + t0 * TQ * cap, ucount + t0, cap, n_q - t0 * TQ, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + t0 * TQ * s.n_head * HD);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4p_qsa_tile_attn_f16: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool q4p_sparse8_attn_requested() {
    static const bool on = [] { const char* e = std::getenv("STRATA_Q4P_SPARSE8_ATTN"); return e && e[0] == '1'; }();
    return on;
}

uint64_t q4p_qsa_sparse8_scratch_bytes(int64_t n_q, int64_t cap) {
    const int64_t tiles4 = (n_q + TQ - 1) / TQ;
    const int64_t tiles8 = (n_q + DQ - 1) / DQ;
    return ((uint64_t) tiles4 * (uint64_t) (TQ * cap + 1) + (uint64_t) tiles8 * (uint64_t) (DQ * cap + 1)) * 4 + 512;
}

bool q4p_qsa_sparse8_attn_f16(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* scratch, void* stream,
                              const float* qf, uint16_t* out16, int64_t ld16) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || pools.k_pool == nullptr || pools.v_pool == nullptr ||
        pools.page_table == nullptr || scratch == nullptr || cap <= 0 || cap > (1 << 20) || !gfx11_device())
        return false;
    const int64_t tiles4 = (n_q + TQ - 1) / TQ;
    const int64_t tiles8 = (n_q + DQ - 1) / DQ;
    int32_t* uni4 = (int32_t*) scratch;
    int32_t* ucount4 = uni4 + tiles4 * TQ * cap;
    int32_t* uni8 = ucount4 + tiles4;
    int32_t* ucount8 = uni8 + tiles8 * DQ * cap;
    const cudaStream_t st = (cudaStream_t) stream;
    const size_t usm = (size_t) (4 * cap + UT) * 4;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(union_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) 65536);
        attr = true;
    }
    if (usm > 65536) return false;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "talus: STRATA_Q4P_SPARSE8_ATTN=1: sparse QSA prompt attention over %d-query tiles with fused gate (Phase 1 Lever 3)\n", DQ);
    }
    union_kernel<<<(unsigned) tiles4, UT, usm, st>>>(ids, steps, cap, n_q, uni4, ucount4);
    union8_merge_kernel<<<(unsigned) tiles8, UT, 0, st>>>(uni4, ucount4, tiles4, cap, uni8, ucount8);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t t0 = 0; t0 < tiles8; t0 += 65535) {
        const int64_t nb = tiles8 - t0 < 65535 ? tiles8 - t0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const int64_t r0 = t0 * DQ;
        if (out16 != nullptr) {
            const int64_t ld = ld16 > 0 ? ld16 : s.n_head * HD;
            sparse8_attn_f16_kernel<true><<<grid, DTHREADS, 0, st>>>(
                q + r0 * s.n_head * HD, pools, uni8 + t0 * DQ * cap, ucount8 + t0, cap, n_q - r0, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, nullptr, qf + r0 * s.n_head * 512, out16 + r0 * ld, ld);
        } else {
            sparse8_attn_f16_kernel<false><<<grid, DTHREADS, 0, st>>>(
                q + r0 * s.n_head * HD, pools, uni8 + t0 * DQ * cap, ucount8 + t0, cap, n_q - r0, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, attn + r0 * s.n_head * HD, nullptr, nullptr, 0);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4p_qsa_sparse8_attn_f16: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

}  // namespace strata::kernels
#endif  // STRATA_GEOMETRY_QWEN4_35B
