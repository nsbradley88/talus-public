// src/kernels/cuda/ds41_moe.cu - DeepSeek V4.1 MoE host-side kernels (talus#103 M3): the sqrt-softplus router.
//
// Router of one MoE block: logits = W x (F32 W [n_exp][n_in], x [T][n_in]); probs = sqrt(softplus(logits));
// top-k of probs + bias (the bias picks experts, it does not weigh them); weights = the chosen probs normalised to sum 1
// (+1e-20) and scaled (x1.5 for V4.1). The arithmetic follows the order llama.cpp b11972 runs on gfx1151 for decode
// (read for method; nothing copied), so decode routing is bitwise the reference's:
//   - logits: the F32 mat-vec of ggml-cuda mmvf with 256 threads per row (the block size its launcher picks for
//     n_in = 5120): thread t accumulates the float2 columns t, t + 256, .. with fused multiply-adds, then a xor
//     16 -> 1 butterfly per wave and the same butterfly over the 8 wave sums (lanes 8..31 zero). One block per row,
//     up to 8 tokens per launch (the reference's ncols_dst <= 8 path; each token's arithmetic is independent of T).
//   - routing: one wave per token, lane l holding experts l, l + 32, ..; the reference's fused top-k expression
//     sqrtf(v > 20 ? v : log1pf(expf(v))), NaN -> -FLT_MAX, k argmax rounds on probs + bias with the lowest expert
//     on ties; the weight sum as the row-sum kernel adds 6 values (((w0 + w4) + w2) + ((w1 + w5) + w3)); w / (s +
//     1e-20) then x scale, each a separate rounding.
// Prompt chunks (T > 8) take the same kernels; there the reference's logits come from hipBLAS, so prompt routing
// matches it to tolerance only (near-ties may pick a different expert).
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <mutex>

namespace {

constexpr int kWS = 32;

__device__ __forceinline__ float ds_wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, kWS);
    return v;
}

// logits for NT tokens (1..8): grid n_exp blocks of 256 threads. n_in even. ld_x: floats between token rows.
template <int NT>
__global__ __launch_bounds__(256) void k_ds_router_logits(const float* __restrict__ W, const float* __restrict__ x,
                                                          float* __restrict__ logits, int n_in, int n_exp, int ld_x) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2* w2 = reinterpret_cast<const float2*>(W + (size_t) row * n_in);
    const int n2 = n_in / 2;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[j] = 0.0f;
    for (int c = tid; c < n2; c += 256) {
        const float2 a = w2[c];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float2 b = reinterpret_cast<const float2*>(x + (size_t) j * ld_x)[c];
            acc[j] = __builtin_fmaf(a.x, b.x, acc[j]);
            acc[j] = __builtin_fmaf(a.y, b.y, acc[j]);
        }
    }
    __shared__ float part[NT][8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const float s = ds_wave_sum(acc[j]);
        if (lane == 0) part[j][warp] = s;
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        float v = lane < 8 ? part[j][lane] : 0.0f;
        v = ds_wave_sum(v);
        if (lane == 0) logits[(size_t) j * n_exp + row] = v;
    }
}

// k_ds_router_logits<1> with the loads of U consecutive column steps issued before their fmas: thread tid still
// accumulates the float2 columns tid, tid + 256, .. in the same order with the same fma x-then-y chain, and the wave and
// partial trees are unchanged, so the result is bitwise k_ds_router_logits<1>'s. Decode router (384 x 5120) U = 2,
// mHC mixes (24 x 20480) U = 4 (the faster settings in a micro-bench). TALUS_DS_LOGITS_U=0: the plain kernel.
template <int U>
__global__ __launch_bounds__(256) void k_ds_router_logits1u(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int n_in) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2* w2 = reinterpret_cast<const float2*>(W + (size_t) row * n_in);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    const int n2 = n_in / 2;
    float acc = 0.0f;
    int c = tid;
    for (; c + (U - 1) * 256 < n2; c += U * 256) {
        float2 a[U], b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            a[u] = w2[c + u * 256];
            b[u] = x2[c + u * 256];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            acc = __builtin_fmaf(a[u].x, b[u].x, acc);
            acc = __builtin_fmaf(a[u].y, b[u].y, acc);
        }
    }
    for (; c < n2; c += 256) {
        const float2 a = w2[c], b = x2[c];
        acc = __builtin_fmaf(a.x, b.x, acc);
        acc = __builtin_fmaf(a.y, b.y, acc);
    }
    __shared__ float part[8];
    const float sm = ds_wave_sum(acc);
    if (lane == 0) part[warp] = sm;
    __syncthreads();
    if (warp != 0) return;
    float v = lane < 8 ? part[lane] : 0.0f;
    v = ds_wave_sum(v);
    if (lane == 0) logits[row] = v;
}

static int ds_logits_u() {
    static const int v = [] {
        const char* e = getenv("TALUS_DS_LOGITS_U");
        return e != nullptr && atoi(e) == 0 ? 0 : 1;
    }();
    return v;
}

// k_ds_router_logits on a tile of NE experts x NT tokens per block, one launch for all T tokens: grid (n_exp / NE,
// ceil(T / NT)). Every (token, expert) dot keeps k_ds_router_logits' order (thread tid: columns tid, tid + 256, ..,
// fma x then y; wave xor tree 16..1; the 8 wave partials through the same tree), so bitwise equal. The old kernel
// re-reads all of its tokens' rows for every expert block (n_exp x the activation bytes from L2); this reads them
// n_exp / NE times. Tail tokens (>= T) read the last row and store nothing.
// SC: x row t is first scaled by sc[t] (one rounded multiply per element, as k_ds_rms_plain_rows' y = scale * x), so
// the mix reads the raw rows instead of a stored normalized copy; bitwise equal.
template <int NE, int NT, bool SC = false>
__global__ __launch_bounds__(256) void k_ds_router_logits_t(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int n_in, int ld_x, int T,
                                                            int ld_o, const float* __restrict__ sc = nullptr) {
    const int e0 = blockIdx.x * NE, t0 = blockIdx.y * NT, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n2 = n_in / 2;
    const float2* wr[NE];
    const float2* xr[NT];
#pragma unroll
    for (int i = 0; i < NE; ++i) wr[i] = reinterpret_cast<const float2*>(W + (size_t) (e0 + i) * n_in);
#pragma unroll
    for (int j = 0; j < NT; ++j) xr[j] = reinterpret_cast<const float2*>(x + (size_t) min(t0 + j, T - 1) * ld_x);
    float scj[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) scj[j] = SC ? sc[min(t0 + j, T - 1)] : 1.0f;
    float acc[NE][NT];
#pragma unroll
    for (int i = 0; i < NE; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j] = 0.0f;
    for (int c = tid; c < n2; c += 256) {
        float2 b[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            b[j] = xr[j][c];
            if (SC) {
                b[j].x = __fmul_rn(scj[j], b[j].x);
                b[j].y = __fmul_rn(scj[j], b[j].y);
            }
        }
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            const float2 a = wr[i][c];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[i][j] = __builtin_fmaf(a.x, b[j].x, acc[i][j]);
                acc[i][j] = __builtin_fmaf(a.y, b[j].y, acc[i][j]);
            }
        }
    }
    __shared__ float part[NE * NT][8];
#pragma unroll
    for (int i = 0; i < NE; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float s = ds_wave_sum(acc[i][j]);
            if (lane == 0) part[i * NT + j][warp] = s;
        }
    __syncthreads();
    for (int o = warp; o < NE * NT; o += 8) {
        float v = lane < 8 ? part[o][lane] : 0.0f;
        v = ds_wave_sum(v);
        const int i = o / NT, j = o % NT;
        if (lane == 0 && t0 + j < T) logits[(size_t) (t0 + j) * ld_o + e0 + i] = v;
    }
}

// TALUS_DS_ROUTER_T (bitwise; default 5, 0 = kill switch, the 8-token launch loop): tiled router logits, one launch
// per call for T >= 16. 1 = 8 experts x 8 tokens, 2 = 16 x 8, 3 = 8 x 16, 4 = 4 x 8, 5 = 4 x 16 (5: the fastest router
// kernel at 120K, all fnv equal).
static int ds_router_t() {
    static const int v = [] { const char* e = getenv("TALUS_DS_ROUTER_T"); return e ? atoi(e) : 5; }();
    return v;
}

template <int NE, int NT>
static bool ds_router_t_launch(const float* W, const float* x, float* lg, int n_in, int n_exp, int ld_x, int T,
                               hipStream_t s) {
    if (n_exp % NE) return false;
    k_ds_router_logits_t<NE, NT><<<dim3(n_exp / NE, (T + NT - 1) / NT), 256, 0, s>>>(W, x, lg, n_in, ld_x, T, n_exp);
    return true;
}

static bool ds_router_tiled(int v, const float* W, const float* x, float* lg, int n_in, int n_exp, int ld_x, int T,
                            hipStream_t s) {
    switch (v) {
        case 1: return ds_router_t_launch<8, 8>(W, x, lg, n_in, n_exp, ld_x, T, s);
        case 2: return ds_router_t_launch<16, 8>(W, x, lg, n_in, n_exp, ld_x, T, s);
        case 3: return ds_router_t_launch<8, 16>(W, x, lg, n_in, n_exp, ld_x, T, s);
        case 4: return ds_router_t_launch<4, 8>(W, x, lg, n_in, n_exp, ld_x, T, s);
        case 5: return ds_router_t_launch<4, 16>(W, x, lg, n_in, n_exp, ld_x, T, s);
        default: return false;
    }
}

// TALUS_DS_FFN_V (default 4; 0 = kill switch): bit 2 GPU sort (opt-in, neutral), bit 4 float4 combine
// without moe_out. (bit 1, a batched router, measured slower and was removed.)
static int ds_ffn_v() {
    static const int v = [] { const char* e = getenv("TALUS_DS_FFN_V"); return e ? atoi(e) : 4; }();
    return v;
}

// routing: one wave per token. n_exp <= 32 * EPL, k == 6 (the weight-sum order is the 6-value one).
template <int EPL>
__device__ __forceinline__ void ds_router_topk_one(const float* __restrict__ lg, const float* __restrict__ bias,
                                                   int32_t* __restrict__ ids, float* __restrict__ wout, int n_exp,
                                                   float scale, int t, int lane) {
    constexpr int K = 6;
    float p[EPL], sel[EPL];
#pragma unroll
    for (int i = 0; i < EPL; ++i) {
        const int e = lane + i * kWS;
        if (e < n_exp) {
            const float v = lg[e];
            float q = sqrtf(v > 20.0f ? v : log1pf(expf(v)));
            if (__builtin_isnan(q)) q = -FLT_MAX;
            p[i] = q;
            sel[i] = q + bias[e];
        } else {
            p[i] = -INFINITY;
            sel[i] = -INFINITY;
        }
    }
    float wk = 0.0f;   // lane k (< K) keeps the k-th chosen weight
    int ik = 0;
    for (int k = 0; k < K; ++k) {
        float mv = p[0], ms = sel[0];
        int me = lane;
#pragma unroll
        for (int i = 1; i < EPL; ++i) {
            const int e = lane + i * kWS;
            if (e < n_exp && sel[i] > ms) { mv = p[i]; ms = sel[i]; me = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_xor(mv, o, kWS), vs = __shfl_xor(ms, o, kWS);
            const int ex = __shfl_xor(me, o, kWS);
            if (vs > ms || (vs == ms && ex < me)) { mv = v; ms = vs; me = ex; }
        }
        if ((me & 31) == lane) sel[me >> 5] = -INFINITY;
        if (lane == k) { wk = mv; ik = me; }
    }
    // the row sum of 6 values: lanes 0..5 hold w0..w5, xor 4 / 2 / 1 (the 16 / 8 steps add zeros)
    float s = lane < K ? wk : 0.0f;
    s += __shfl_xor(s, 4, kWS);
    s += __shfl_xor(s, 2, kWS);
    s += __shfl_xor(s, 1, kWS);
    if (lane < K) {
        const float d = s + 1e-20f;
        const float wn = wk / d;
        ids[(size_t) t * K + lane] = ik;
        wout[(size_t) t * K + lane] = __fmul_rn(wn, scale);
    }
}

template <int EPL>
__global__ __launch_bounds__(32) void k_ds_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                                       int32_t* __restrict__ ids, float* __restrict__ wout, int n_exp,
                                                       float scale) {
    const int t = blockIdx.x;
    ds_router_topk_one<EPL>(logits + (size_t) t * n_exp, bias, ids, wout, n_exp, scale, t, threadIdx.x);
}

// TALUS_DS_GPU_FUSE (opt-in, bitwise): 1 = one-token decode router and mHC mixes in one launch each (see
// k_ds_router_dec, k_ds_hc_mix_dec); 2 = only the mHC mixes (k_ds_router_dec's single-block top-k tail costs more
// than the launch it saves). Unset / 0 / other: the separate kernels.
static int ds_gpu_fuse() {
    static const int v = [] {
        const char* e = getenv("TALUS_DS_GPU_FUSE");
        const int m = e != nullptr ? atoi(e) : 0;
        return m == 1 || m == 2 ? m : 0;
    }();
    return v;
}

// last-block counters of the fused kernels ([0] router, [1] hc mix); the last block resets its counter to 0
__device__ unsigned int g_ds_fuse_cnt[2];

// a value another block of this launch wrote (after its __threadfence): L2, not a possibly stale L1 line
__device__ __forceinline__ float ds_ld_agent(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// acc += the float2 columns tid, tid + 256, .. of w . x in k_ds_router_logits' order (fma x then y, column by column);
// the loads of 8 columns are issued before their 16 fmas (the fma chain is unchanged, so bitwise). SC: x scaled by sc
// first (one rounded multiply, as k_ds_rms_plain's stored y = scale * x).
template <bool SC>
__device__ __forceinline__ float ds_dot256(const float2* __restrict__ w2, const float2* __restrict__ x2, int n2, int tid,
                                           float sc) {
    float acc = 0.0f;
    int c = tid;
    for (; c + 7 * 256 < n2; c += 8 * 256) {
        float2 a[8], b[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            a[u] = w2[c + u * 256];
            b[u] = x2[c + u * 256];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float bx = SC ? __fmul_rn(sc, b[u].x) : b[u].x;
            const float by = SC ? __fmul_rn(sc, b[u].y) : b[u].y;
            acc = __builtin_fmaf(a[u].x, bx, acc);
            acc = __builtin_fmaf(a[u].y, by, acc);
        }
    }
    for (; c < n2; c += 256) {
        const float2 a = w2[c];
        const float2 b = x2[c];
        const float bx = SC ? __fmul_rn(sc, b.x) : b.x;
        const float by = SC ? __fmul_rn(sc, b.y) : b.y;
        acc = __builtin_fmaf(a.x, bx, acc);
        acc = __builtin_fmaf(a.y, by, acc);
    }
    return acc;
}

// TALUS_DS_GPU_FUSE: k_ds_router_logits<1> (row = blockIdx.x, same per-dot order) + k_ds_router_topk on the last block
// to finish (its first wave, from the logits copied to LDS). One launch per decode router instead of two.
template <int EPL>
__global__ __launch_bounds__(256) void k_ds_router_dec(const float* __restrict__ W, const float* __restrict__ bias,
                                                       const float* __restrict__ x, int n_in, int n_exp,
                                                       float* __restrict__ logits, int32_t* __restrict__ ids,
                                                       float* __restrict__ wout, float scale) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float acc = ds_dot256<false>(reinterpret_cast<const float2*>(W + (size_t) row * n_in),
                                       reinterpret_cast<const float2*>(x), n_in / 2, tid, 1.0f);
    __shared__ float part[8];
    __shared__ float lg[32 * EPL];
    __shared__ bool last;
    const float s = ds_wave_sum(acc);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? part[lane] : 0.0f;
        v = ds_wave_sum(v);
        if (lane == 0) {
            logits[row] = v;
            __threadfence();
            last = atomicAdd(&g_ds_fuse_cnt[0], 1u) == (unsigned) n_exp - 1;
        }
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int e = tid; e < n_exp; e += 256) lg[e] = ds_ld_agent(logits + e);
    __syncthreads();
    if (warp == 0) ds_router_topk_one<EPL>(lg, bias, ids, wout, n_exp, scale, 0, lane);
    if (tid == 0) g_ds_fuse_cnt[0] = 0;
}

}  // namespace

// T tokens of n_in floats at x (ld_x apart); writes logits [T][n_exp], ids / weights [T][6]. 0 = launched.
extern "C" int talus_ds_router(const float* W, const float* bias, const float* x, int n_in, int n_exp, int T, int ld_x,
                               int k, float scale, float* logits, int32_t* ids, float* w, void* stream) {
    if (T <= 0 || n_in <= 0 || (n_in & 1) || n_exp <= 0 || n_exp > 512 || k != 6 || n_exp < k) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    if (T == 1 && ds_gpu_fuse() == 1) {
        if (n_exp <= 384) k_ds_router_dec<12><<<n_exp, 256, 0, s>>>(W, bias, x, n_in, n_exp, logits, ids, w, scale);
        else k_ds_router_dec<16><<<n_exp, 256, 0, s>>>(W, bias, x, n_in, n_exp, logits, ids, w, scale);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    const int rv = T >= 16 ? ds_router_t() : 0;
    for (int t0 = rv && ds_router_tiled(rv, W, x, logits, n_in, n_exp, ld_x, T, s) ? T : 0; t0 < T; t0 += 8) {
        const int nt = T - t0 < 8 ? T - t0 : 8;
        const float* xt = x + (size_t) t0 * ld_x;
        float* lt = logits + (size_t) t0 * n_exp;
        switch (nt) {
            case 1:
                if (ds_logits_u()) k_ds_router_logits1u<2><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in);
                else k_ds_router_logits<1><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x);
                break;
            case 2: k_ds_router_logits<2><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            case 3: k_ds_router_logits<3><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            case 4: k_ds_router_logits<4><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            case 5: k_ds_router_logits<5><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            case 6: k_ds_router_logits<6><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            case 7: k_ds_router_logits<7><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
            default: k_ds_router_logits<8><<<n_exp, 256, 0, s>>>(W, xt, lt, n_in, n_exp, ld_x); break;
        }
    }
    if (n_exp <= 384) k_ds_router_topk<12><<<T, 32, 0, s>>>(logits, bias, ids, w, n_exp, scale);
    else k_ds_router_topk<16><<<T, 32, 0, s>>>(logits, bias, ids, w, n_exp, scale);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// routing only, on given logits (prompt chunks whose logits come from elsewhere; parity vs a reference's logits)
extern "C" int talus_ds_router_topk(const float* logits, const float* bias, int n_exp, int T, int k, float scale,
                                    int32_t* ids, float* w, void* stream) {
    if (T <= 0 || n_exp <= 0 || n_exp > 512 || k != 6) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    if (n_exp <= 384) k_ds_router_topk<12><<<T, 32, 0, s>>>(logits, bias, ids, w, n_exp, scale);
    else k_ds_router_topk<16><<<T, 32, 0, s>>>(logits, bias, ids, w, n_exp, scale);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

namespace {
// llama.cpp's swiglu_clamp_single: fminf(gate, L); fmaxf(fminf(up, L), -L); gate / (1 + expf(-gate)) * up
__global__ void k_ds_swiglu_clamp(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n,
                                  float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = fminf(g[i], limit);
    const float uv = fmaxf(fminf(u[i], limit), -limit);
    o[i] = gv / (1.0f + expf(-gv)) * uv;
}

// moe_out[t] = ((y0 * w0) + y1 * w1) + .. (slot order, llama.cpp's fused weighted reduction expression), then + shared
// (its separate ggml_add): out = moe + sh. moe_out written too (for parity).
__global__ void k_ds_moe_combine(const float* __restrict__ y, const float* __restrict__ w, const float* __restrict__ sh,
                                 float* __restrict__ moe, float* __restrict__ out, int D, int k) {
    const int t = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const size_t r0 = (size_t) t * k;
    float sum = y[r0 * D + c] * w[r0];
    for (int j = 1; j < k; ++j) sum += y[(r0 + j) * D + c] * w[r0 + j];
    if (moe) moe[(size_t) t * D + c] = sum;
    out[(size_t) t * D + c] = sum + (sh ? sh[(size_t) t * D + c] : 0.0f);
}

// k_ds_moe_combine on 4 columns per thread (D % 4 == 0): per column the same expression, so bitwise equal.
__global__ void k_ds_moe_combine4(const float4* __restrict__ y, const float* __restrict__ w, const float4* __restrict__ sh,
                                  float4* __restrict__ moe, float4* __restrict__ out, int D4, int k) {
    const int t = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= D4) return;
    const size_t r0 = (size_t) t * k;
    const float w0 = w[r0];
    const float4 y0 = y[r0 * D4 + c];
    float s0 = y0.x * w0, s1 = y0.y * w0, s2 = y0.z * w0, s3 = y0.w * w0;
    for (int j = 1; j < k; ++j) {
        const float wj = w[r0 + j];
        const float4 yj = y[(r0 + j) * D4 + c];
        s0 += yj.x * wj;
        s1 += yj.y * wj;
        s2 += yj.z * wj;
        s3 += yj.w * wj;
    }
    if (moe) moe[(size_t) t * D4 + c] = make_float4(s0, s1, s2, s3);
    const float4 h = sh ? sh[(size_t) t * D4 + c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    out[(size_t) t * D4 + c] = make_float4(s0 + h.x, s1 + h.y, s2 + h.z, s3 + h.w);
}

// GPU stable counting sort of nr expert ids (TALUS_DS_FFN_V bit 2), the host sort's exact output: chunks of 256 ids.
// 1: per chunk, per expert counts -> cnt[chunk][e]; bad ids set flag.
__global__ __launch_bounds__(256) void k_ds_sort_count(const int32_t* __restrict__ ids, int nr, int ne,
                                                       int32_t* __restrict__ cnt, int32_t* __restrict__ flag) {
    extern __shared__ int32_t lc[];
    for (int e = threadIdx.x; e < ne; e += 256) lc[e] = 0;
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < nr) {
        const int e = ids[i];
        if (e < 0 || e >= ne) atomicMax(flag, 1);
        else atomicAdd(&lc[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += 256) cnt[(size_t) blockIdx.x * ne + e] = lc[e];
}
// 2: one block: per expert exclusive prefix over chunks (cnt -> offsets within the expert), bounds = prefix over experts,
// then the offsets made absolute.
__global__ __launch_bounds__(512) void k_ds_sort_scan(int32_t* __restrict__ cnt, int nch, int ne, int32_t* __restrict__ bounds) {
    __shared__ int32_t tot[513];
    const int e = threadIdx.x;
    int run = 0;
    if (e < ne)
        for (int c = 0; c < nch; ++c) {
            const int v = cnt[(size_t) c * ne + e];
            cnt[(size_t) c * ne + e] = run;
            run += v;
        }
    tot[e] = e < ne ? run : 0;
    __syncthreads();
    if (e == 0) {
        int a = 0;
        for (int i = 0; i < ne; ++i) {
            const int v = tot[i];
            tot[i] = a;
            bounds[i] = a;
            a += v;
        }
        bounds[ne] = a;
    }
    __syncthreads();
    if (e < ne) {
        const int b = tot[e];
        for (int c = 0; c < nch; ++c) cnt[(size_t) c * ne + e] += b;
    }
}
// 3: per chunk: rank among the chunk's earlier ids of the same expert -> ent[r] = i, smap[i] = r.
__global__ __launch_bounds__(256) void k_ds_sort_scatter(const int32_t* __restrict__ ids, int nr, int ne,
                                                         const int32_t* __restrict__ off, int32_t* __restrict__ ent,
                                                         int32_t* __restrict__ smap) {
    __shared__ int32_t li[256];
    const int i0 = blockIdx.x * 256, i = i0 + threadIdx.x;
    const int e = i < nr ? ids[i] : -1;
    li[threadIdx.x] = e;
    __syncthreads();
    if (i >= nr || e < 0 || e >= ne) return;
    int r = 0;
    for (int j = 0; j < (int) threadIdx.x; ++j) r += li[j] == e;
    const int rr = off[(size_t) blockIdx.x * ne + e] + r;
    ent[rr] = i;
    smap[i] = rr;
}
}  // namespace

extern "C" int talus_ds_swiglu_clamp(const float* g, const float* u, float* o, int n, float limit, void* stream) {
    if (n <= 0) return 0;
    k_ds_swiglu_clamp<<<(n + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(g, u, o, n, limit);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int talus_ds_moe_combine(const float* y, const float* w, const float* sh, float* moe, float* out, int T, int D,
                                    int k, void* stream) {
    if (T <= 0 || D <= 0 || k <= 0) return 0;
    if ((ds_ffn_v() & 4) && D % 4 == 0) {
        const int D4 = D / 4;
        k_ds_moe_combine4<<<dim3(T, (D4 + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
            reinterpret_cast<const float4*>(y), w, reinterpret_cast<const float4*>(sh), reinterpret_cast<float4*>(moe),
            reinterpret_cast<float4*>(out), D4, k);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    k_ds_moe_combine<<<dim3(T, (D + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(y, w, sh, moe, out, D, k);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// TALUS_DS_FFN_V bit (for the Rust side's choices): the env value
extern "C" int talus_ds_ffn_v() { return ds_ffn_v(); }

// stable counting sort of ids[nr] (each in [0, ne)) by expert, as the host loop: bounds[ne + 1] (bounds[ne + 1] = 1 on a bad
// id), ent[r] = the source index of sorted row r, smap[i] = the sorted row of source i. work: ceil(nr / 256) * ne ints.
extern "C" int talus_ds_moe_sort(const int32_t* ids, int nr, int ne, int32_t* bounds, int32_t* ent, int32_t* smap,
                                 int32_t* work, void* stream) {
    if (nr <= 0 || ne <= 0 || ne > 512) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int nch = (nr + 255) / 256;
    if (hipMemsetAsync(bounds + ne + 1, 0, sizeof(int32_t), s) != hipSuccess) return -1;
    k_ds_sort_count<<<nch, 256, ne * sizeof(int32_t), s>>>(ids, nr, ne, work, bounds + ne + 1);
    k_ds_sort_scan<<<1, 512, 0, s>>>(work, nch, ne, bounds);
    k_ds_sort_scatter<<<nch, 256, 0, s>>>(ids, nr, ne, work, ent, smap);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------------------------------------------
// Dense decode GEMVs (Q8_0 / Q5_K / Q6_K) in the arithmetic order llama.cpp b11972's mul_mat_vec_q runs on gfx1151
// (gfx1151 uses its RDNA2 parameter table: one wave per row, no cross-wave sum): lane l takes blocks
// kbx = l / (qi / vdr) + i * (32 vdr / qi) at quant offset iqs = vdr (l % (qi / vdr)); per block the type's vec_dot
// expression; the 32 partials summed by the xor 16 -> 1 butterfly. Per column the same sequence (ncols 1..8 each
// bitwise its 1-column result). Written for DeepSeek V4.1's dense decode (attention / head Q6_K, shared expert
// Q8_0 / Q5_K) so G1 decode can be bitwise; the formulas are the block formats' dot products (method only).
namespace {
struct DsQ81 { __half2 ds; int8_t qs[32]; };
struct DsQ80 { __half d; int8_t qs[32]; };
struct DsQ5K { __half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct DsQ6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; __half d; };
static_assert(sizeof(DsQ81) == 36 && sizeof(DsQ80) == 34 && sizeof(DsQ5K) == 176 && sizeof(DsQ6K) == 210, "block sizes");

__device__ __forceinline__ int ds_ld_b2(const void* p, int i) {   // int i of a 2-byte aligned array
    const uint16_t* q = static_cast<const uint16_t*>(p) + 2 * i;
    return int(uint32_t(q[0]) | (uint32_t(q[1]) << 16));
}
__device__ __forceinline__ int ds_ld_b4(const void* p, int i) { return static_cast<const int*>(p)[i]; }
__device__ __forceinline__ int ds_dp4a(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }

// Q8_0: qi 8, vdr 2
struct DsDotQ80 {
    using B = DsQ80;
    static constexpr int QK = 32, QI = 8, VDR = 2;
    __device__ static float dot(const B* b, const DsQ81* y, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumi = ds_dp4a(ds_ld_b2(b->qs, iqs + i), ds_ld_b4(y->qs, iqs + i), sumi);
        const float d0 = __half2float(b->d), d1 = __low2float(y->ds);
        return d0 * d1 * float(sumi);
    }
};

// Q5_K: qi 32, vdr 2; y = the q8_1 blocks of this 256-value block
struct DsDotQ5K {
    using B = DsQ5K;
    static constexpr int QK = 256, QI = 32, VDR = 2;
    __device__ static float dot(const B* b, const DsQ81* y, int iqs) {
        const int off = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * off + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * ((iqs / 2) % 4));
        const int vl[2] = {ql[0], ql[4]};
        const int vh[2] = {qh[0] >> off, qh[4] >> off};
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(b->scales);
        const int j = off / 2, jm = j & 1;
        const uint32_t s0 = sc16[jm], s2 = sc16[jm + 2], s4 = sc16[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        uint16_t aux[2];
        aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        float sd = 0.0f, sm = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const DsQ81* yi = y + off + i;
            const float d8 = __low2float(yi->ds);
            const int u0 = ds_ld_b4(yi->qs, (iqs / 2) % 4), u1 = ds_ld_b4(yi->qs, (iqs / 2) % 4 + 4);
            const int v0 = ((vl[0] >> (4 * i)) & 0x0f0f0f0f) | (((vh[0] >> i) << 4) & 0x10101010);
            const int v1 = ((vl[1] >> (4 * i)) & 0x0f0f0f0f) | (((vh[1] >> i) << 4) & 0x10101010);
            const int dot1 = ds_dp4a(v0, u0, ds_dp4a(v1, u1, 0));
            const int dot2 = ds_dp4a(0x01010101, u0, ds_dp4a(0x01010101, u1, 0));
            sd += d8 * (dot1 * sc[i]);
            sm += d8 * (dot2 * m[i]);
        }
        const float2 dm = __half22float2(b->dm);
        return dm.x * sd - dm.y * sm;
    }
};

// Q6_K: qi 32, vdr 2
struct DsDotQ6K {
    using B = DsQ6K;
    static constexpr int QK = 256, QI = 32, VDR = 2;
    __device__ static float dot(const B* b, const DsQ81* y, int iqs) {
        const int y_off = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int s_off = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int sh = 2 * ((iqs % 16) / 8);
        int vl[2], vh[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            vl[j] = ds_ld_b2(b->ql, iqs + j);
            vh[j] = ds_ld_b2(b->qh, 8 * (iqs / 16) + iqs % 8 + j) >> sh;
        }
        const int8_t* scales = b->scales + s_off;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const DsQ81* yi = y + y_off + 2 * i;
            const float d8 = __low2float(yi->ds);
            const int sc = scales[4 * i];
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u = ds_ld_b4(yi->qs, iqs % 8 + j);
                const int vil = (vl[j] >> (4 * i)) & 0x0f0f0f0f;
                const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
                sumi = ds_dp4a(vil | vih, u, sumi);
                sumi = ds_dp4a(int(0xE0E0E0E0u), u, sumi);
            }
            sumf += d8 * (sumi * sc);
        }
        return __half2float(b->d) * sumf;
    }
};

// grid ceil(n_out / 4) blocks of 128 threads: wave w = row 4 blockIdx.x + w. x: NC columns of n_in / 32 q8_1 blocks.
template <class F, int NC>
__global__ __launch_bounds__(128) void k_ds_dense_mmvq(const typename F::B* __restrict__ w, const DsQ81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out, int ldx, int ldy) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    constexpr int BPI = F::VDR * 32 / F::QI;   // blocks per iteration
    const int bpr = n_in / F::QK;
    const typename F::B* wr = w + (size_t) row * bpr;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const int iqs = F::VDR * (lane % (F::QI / F::VDR));
    for (int kbx = lane / (F::QI / F::VDR); kbx < bpr; kbx += BPI) {
        const int kby = kbx * (F::QK / 32);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] += F::dot(wr + kbx, x + (size_t) c * ldx + kby, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) y[(size_t) c * ldy + row] = v;
    }
}

template <class F>
bool ds_dense_launch(const void* w, const void* x, int ldx, float* y, int ldy, int n_in, int n_out, int ncols, hipStream_t s) {
    const dim3 g((n_out + 3) / 4), b(128);
    const auto* W = static_cast<const typename F::B*>(w);
    const auto* X = static_cast<const DsQ81*>(x);
    switch (ncols) {
        case 1: k_ds_dense_mmvq<F, 1><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 2: k_ds_dense_mmvq<F, 2><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 3: k_ds_dense_mmvq<F, 3><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 4: k_ds_dense_mmvq<F, 4><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 5: k_ds_dense_mmvq<F, 5><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 6: k_ds_dense_mmvq<F, 6><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 7: k_ds_dense_mmvq<F, 7><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        case 8: k_ds_dense_mmvq<F, 8><<<g, b, 0, s>>>(W, X, y, n_in, n_out, ldx, ldy); break;
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}

// ---- Talus 2.0 folds (P*): compact Q6_K NC8 dense and the Q4_K dot (DSpark dense overlay) ----
// x's 8 q8_1 columns repacked into 12-byte packets (8 quants + d) so ds_q6_packed reads one packet per dot;
// the per-block arithmetic is DsDotQ6K's (bitwise).
struct DsPacket { int words[3]; };
static_assert(sizeof(DsPacket) == 12);
using DsPacketV = int __attribute__((ext_vector_type(3)));

// Column c's blocks qb < nb from x + c * ldx into the compact layout (column stride nb blocks, four packets per block).
__global__ void ds_pack_columns(const DsQ81* input, DsPacket* output, int ldx, int nb, int packets) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= packets) return;
    const int block = index / 4, column = block / nb, qb = block % nb;
    const DsQ81& source = input[size_t(column) * ldx + qb];
    DsPacket record;
    __builtin_memcpy(record.words, source.qs + 8 * (index % 4), 8);
    record.words[2] = __float_as_int(__low2float(source.ds));
    output[index] = record;
}

// DsDotPackedQ6K and ds_q6_packed, unchanged.
struct DsDotPackedQ6K {
    __device__ static float dot(const DsQ6K* b, const DsPacket* y, int iqs) {
        const int y_off = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int s_off = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int sh = 2 * ((iqs % 16) / 8);
        int vl[2], vh[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            vl[j] = ds_ld_b2(b->ql, iqs + j);
            vh[j] = ds_ld_b2(b->qh, 8 * (iqs / 16) + iqs % 8 + j) >> sh;
        }
        const int8_t* scales = b->scales + s_off;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const DsPacket* address = y + 4 * (y_off + 2 * i) + iqs % 8 / 2;
            DsPacketV packet{};
            __builtin_memcpy(&packet, address, sizeof(DsPacket));
            const float d8 = __int_as_float(packet[2]);
            const int sc = scales[4 * i];
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u = packet[j];
                const int vil = (vl[j] >> (4 * i)) & 0x0f0f0f0f;
                const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
                sumi = ds_dp4a(vil | vih, u, sumi);
                sumi = ds_dp4a(int(0xE0E0E0E0u), u, sumi);
            }
            sumf += d8 * (sumi * sc);
        }
        return __half2float(b->d) * sumf;
    }
};

template <int Columns>
__global__ __launch_bounds__(128) void ds_q6_packed(
    const DsQ6K* __restrict__ weights, const DsPacket* __restrict__ input,
    float* __restrict__ output, int n_in, int n_out, int ldx, int ldy) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int blocks = n_in / 256;
    const DsQ6K* wr = weights + size_t(row) * blocks;
    float acc[Columns] = {};
    for (int block = lane / 16; block < blocks; block += 2) {
#pragma unroll
        for (int c = 0; c < Columns; ++c)
            acc[c] += DsDotPackedQ6K::dot(wr + block, input + 4 * (size_t(c) * ldx + 8 * block), 2 * (lane % 16));
    }
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
        float sum = acc[c];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset, 32);
        if (lane == 0) output[size_t(c) * ldy + row] = sum;
    }
}

struct DsQ4K { __half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
static_assert(sizeof(DsQ4K) == 144);

// Q4_K (DSpark drafter's dense overlay): Q5_K's dot without the high bits
struct DsDotQ4K {
    using B = DsQ4K;
    static constexpr int QK = 256, QI = 32, VDR = 2;
    __device__ static float dot(const B* b, const DsQ81* y, int iqs) {
        const int off = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * off + 4 * ((iqs / 2) % 4));
        const int vl[2] = {ql[0], ql[4]};
        const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(b->scales);
        const int j = off / 2, jm = j & 1;
        const uint32_t s0 = sc16[jm], s2 = sc16[jm + 2], s4 = sc16[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        uint16_t aux[2];
        aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        float sd = 0.0f, sm = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const DsQ81* yi = y + off + i;
            const float d8 = __low2float(yi->ds);
            const int u0 = ds_ld_b4(yi->qs, (iqs / 2) % 4), u1 = ds_ld_b4(yi->qs, (iqs / 2) % 4 + 4);
            const int v0 = ((vl[0] >> (4 * i)) & 0x0f0f0f0f);
            const int v1 = ((vl[1] >> (4 * i)) & 0x0f0f0f0f);
            const int dot1 = ds_dp4a(v0, u0, ds_dp4a(v1, u1, 0));
            const int dot2 = ds_dp4a(0x01010101, u0, ds_dp4a(0x01010101, u1, 0));
            sd += d8 * (dot1 * sc[i]);
            sm += d8 * (dot2 * m[i]);
        }
        const float2 dm = __half22float2(b->dm);
        return dm.x * sd - dm.y * sm;
    }
};
constexpr int kDsCompactCols = 8;
constexpr int kDsCompactMaxIn = 16384;
constexpr size_t kDsCompactPackets = size_t(kDsCompactCols) * (kDsCompactMaxIn / 32) * 4;
std::atomic<unsigned long> ds_compact_calls{0}, ds_compact_fwd{0};

void ds_dense_compact_summary() {
    std::fprintf(stderr, "ds41 p6177: compact Q6_K NC8 calls %lu, Q6_K forwarded to stock %lu\n",
                 ds_compact_calls.load(std::memory_order_relaxed), ds_compact_fwd.load(std::memory_order_relaxed));
}

// Default on (Talus 2.0, P*); TALUS_DS_P6177_DENSE=0 is the kill switch (stock k_ds_dense_mmvq<DsDotQ6K, 8>).
bool ds_dense_compact_on() {
    const char* setting = std::getenv("TALUS_DS_P6177_DENSE");
    if (setting && !std::strcmp(setting, "0")) return false;
    std::fprintf(stderr, "ds41 p6177: compact 8+8+8 Q6_K dense enabled\n");
    return std::atexit(ds_dense_compact_summary) == 0;
}

// One packet buffer per stream (calls on one stream are ordered; distinct streams never share).
DsPacket* ds_dense_buffer(hipStream_t stream) {
    static std::mutex lock;
    static hipStream_t streams[8];
    static DsPacket* buffers[8];
    static int used = 0;
    std::lock_guard<std::mutex> guard(lock);
    for (int i = 0; i < used; ++i)
        if (streams[i] == stream) return buffers[i];
    if (used == 8) return nullptr;
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusNone) return nullptr;
    DsPacket* buffer = nullptr;
    if (hipMalloc(&buffer, kDsCompactPackets * sizeof(DsPacket)) != hipSuccess) return nullptr;
    streams[used] = stream;
    buffers[used++] = buffer;
    return buffer;
}

// 0 on success, 1 when the call must go to stock.
int ds_dense_compact(int type, const void* w, const void* x, int ldx, float* y, int ldy, int n_in, int n_out, int ncols,
            void* stream) {
    static const bool on = ds_dense_compact_on();
    if (!on || type != 14) return 1;
    if (ncols != kDsCompactCols || n_in <= 0 || n_out <= 0 || n_in % 256 || n_in > kDsCompactMaxIn || ldx < n_in / 32 || ldy < n_out ||
        !w || !x || !y) {
        ds_compact_fwd.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }
    const auto queue = static_cast<hipStream_t>(stream);
    DsPacket* packed = ds_dense_buffer(queue);
    if (!packed) {
        ds_compact_fwd.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }
    const int nb = n_in / 32, packets = 4 * kDsCompactCols * nb;
    ds_pack_columns<<<dim3((packets + 127) / 128), 128, 0, queue>>>(static_cast<const DsQ81*>(x), packed, ldx, nb, packets);
    ds_q6_packed<kDsCompactCols><<<dim3((n_out + 3) / 4), 128, 0, queue>>>(static_cast<const DsQ6K*>(w), packed, y, n_in, n_out,
                                                                  nb, ldy);
    if (hipGetLastError() != hipSuccess) return -1;
    ds_compact_calls.fetch_add(1, std::memory_order_relaxed);
    return 0;
}
}  // namespace

// y [ncols][n_out] = W x for GGUF Q8_0 (8) / Q5_K (13) / Q6_K (14) weights [n_out][n_in] and plain q8_1 columns.
// _ld: column c of x at x + c * ldx q8_1 blocks, of y at y + c * ldy floats (the same arithmetic per column; the
// decode-path verify's grouped out_a reads group slices of its [R][n_head head_dim] rows).
extern "C" int talus_ds_dense_mmvq_ld(int ggml_type, const void* w, const void* x_q8_1, int ldx, float* y, int ldy, int n_in,
                                      int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 8 || n_in <= 0 || n_out <= 0 || ldx < n_in / 32 || ldy < n_out) return -1;
    if (ggml_type == 14) {
        const int rc = ds_dense_compact(ggml_type, w, x_q8_1, ldx, y, ldy, n_in, n_out, ncols, stream);
        if (rc != 1) return rc;
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    switch (ggml_type) {
        case 8: return n_in % 32 == 0 && ds_dense_launch<DsDotQ80>(w, x_q8_1, ldx, y, ldy, n_in, n_out, ncols, s) ? 0 : -1;
        case 13: return n_in % 256 == 0 && ds_dense_launch<DsDotQ5K>(w, x_q8_1, ldx, y, ldy, n_in, n_out, ncols, s) ? 0 : -1;
        case 14: return n_in % 256 == 0 && ds_dense_launch<DsDotQ6K>(w, x_q8_1, ldx, y, ldy, n_in, n_out, ncols, s) ? 0 : -1;
        default: return -1;
    }
}

extern "C" int talus_ds_dense_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                                   void* stream) {
    return talus_ds_dense_mmvq_ld(ggml_type, w, x_q8_1, n_in / 32, y, n_out, n_in, n_out, ncols, stream);
}

// ---- Talus 2.0 folds (P*): the DSpark drafter's Q4_K dense overlay, its device confidence gate and
// the verify rows' device greedy argmax, formerly separate sidecar libraries.
extern "C" int talus_dspark_q4_dense_ld(
    const void* w, const void* x, int ldx, float* y, int ldy,
    int n_in, int n_out, int ncols, hipStream_t stream) {
    if (n_in <= 0 || n_in % 256 || n_out <= 0 || ldx < n_in / 32 || ldy < n_out) return -1;
    return ds_dense_launch<DsDotQ4K>(w, x, ldx, y, ldy, n_in, n_out, ncols, stream) ? 0 : -1;
}

// DSpark device gate: argmax of base + markov over the vocabulary, then 1 / sum exp(l - max) (double sums).
namespace {
constexpr unsigned dsp_vocab = 129280;
constexpr unsigned dsp_threads = 256, dsp_blocks = 128;

struct DspWinner {
    float logit;
    unsigned index;
};

struct DspResult {
    unsigned index;
    float p;
};

__device__ DspWinner dsp_better(DspWinner a, DspWinner b) {
    return (b.logit > a.logit || (b.logit == a.logit && b.index < a.index)) ? b : a;
}

__global__ void dsp_gate_argmax_blocks(const float* base, const float* markov, DspWinner* partial) {
    __shared__ DspWinner shared[dsp_threads];
    const unsigned lane = threadIdx.x;
    DspWinner winner{-INFINITY, dsp_vocab};
    for (unsigned index = blockIdx.x * blockDim.x + lane; index < dsp_vocab; index += blockDim.x * gridDim.x)
        winner = dsp_better(winner, DspWinner{base[index] + markov[index], index});
    shared[lane] = winner;
    __syncthreads();
    for (unsigned offset = dsp_threads / 2; offset; offset /= 2) {
        if (lane < offset) shared[lane] = dsp_better(shared[lane], shared[lane + offset]);
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x] = shared[0];
}

__global__ void dsp_gate_argmax_final(const DspWinner* partial, DspWinner* top) {
    __shared__ DspWinner shared[dsp_blocks];
    const unsigned lane = threadIdx.x;
    shared[lane] = partial[lane];
    __syncthreads();
    for (unsigned offset = dsp_blocks / 2; offset; offset /= 2) {
        if (lane < offset) shared[lane] = dsp_better(shared[lane], shared[lane + offset]);
        __syncthreads();
    }
    if (!lane) *top = shared[0];
}

__global__ void dsp_gate_exp_blocks(const float* base, const float* markov, const DspWinner* top, double* partial) {
    __shared__ double shared[dsp_threads];
    const unsigned lane = threadIdx.x;
    const float peak = top->logit;
    double sum = 0;
    for (unsigned index = blockIdx.x * blockDim.x + lane; index < dsp_vocab; index += blockDim.x * gridDim.x)
        sum += double(expf((base[index] + markov[index]) - peak));
    shared[lane] = sum;
    __syncthreads();
    for (unsigned offset = dsp_threads / 2; offset; offset /= 2) {
        if (lane < offset) shared[lane] += shared[lane + offset];
        __syncthreads();
    }
    if (!lane) partial[blockIdx.x] = shared[0];
}

__global__ void dsp_gate_exp_final(const double* partial, const DspWinner* top, DspResult* candidate) {
    __shared__ double shared[dsp_blocks];
    const unsigned lane = threadIdx.x;
    shared[lane] = partial[lane];
    __syncthreads();
    for (unsigned offset = dsp_blocks / 2; offset; offset /= 2) {
        if (lane < offset) shared[lane] += shared[lane + offset];
        __syncthreads();
    }
    if (!lane) *candidate = {top->index, float(1.0 / shared[0])};
}


}  // namespace

// partial [128] and winner: 8-byte {logit, index} records; sums [128] doubles; output: {u32 index, f32 p}.
extern "C" int talus_dsp_gate_v1(const float* base, const float* markov, void* partial_v, void* winner_v, double* sums,
                                 void* output_v, hipStream_t stream) {
    auto* partial = static_cast<DspWinner*>(partial_v);
    auto* winner = static_cast<DspWinner*>(winner_v);
    auto* output = static_cast<DspResult*>(output_v);
    dsp_gate_argmax_blocks<<<dsp_blocks, dsp_threads, 0, stream>>>(base, markov, partial);
    dsp_gate_argmax_final<<<1, dsp_blocks, 0, stream>>>(partial, winner);
    dsp_gate_exp_blocks<<<dsp_blocks, dsp_threads, 0, stream>>>(base, markov, winner, sums);
    dsp_gate_exp_final<<<1, dsp_blocks, 0, stream>>>(sums, winner, output);
    return hipGetLastError();
}

// Verify rows' device greedy argmax: per row the first index of the maximum + an all-finite flag.
namespace {
constexpr int kArgThreads = 1024;

__global__ __launch_bounds__(kArgThreads) void ds_row_argmax(const float* __restrict__ x, int nv, int* __restrict__ out) {
    const float* row = x + static_cast<size_t>(blockIdx.x) * nv;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    int finite = 1;
    for (int j = threadIdx.x; j < nv; j += kArgThreads) {
        const float v = row[j];
        finite &= isfinite(v) ? 1 : 0;
        if (v > best || idx == 0x7fffffff) {   // strictly larger keeps the first (lowest j) occurrence per thread
            if (idx == 0x7fffffff || v > best) { best = v; idx = j; }
        }
    }
    __shared__ float sv[kArgThreads];
    __shared__ int si[kArgThreads];
    __shared__ int sf[kArgThreads];
    sv[threadIdx.x] = best;
    si[threadIdx.x] = idx;
    sf[threadIdx.x] = finite;
    __syncthreads();
    for (int s = kArgThreads / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sv[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
            sf[threadIdx.x] &= sf[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = si[0];
        out[2 * blockIdx.x + 1] = sf[0];
    }
}

int* ds_argmax_out(int r) {
    static std::mutex lock;
    static int* buf = nullptr;
    static int cap = 0;
    std::lock_guard<std::mutex> guard(lock);
    if (r > cap) {
        if (buf) hipFree(buf);
        buf = nullptr;
        if (hipMalloc(&buf, sizeof(int) * 2 * r) != hipSuccess) { cap = 0; return nullptr; }
        cap = r;
    }
    return buf;
}
}  // namespace

// x: device logits [r][nv]; host_out: 2 * r ints. Runs on `stream` after the producer; returns 0 when host_out is valid.
extern "C" int talus_ds_argmax_rows(const float* x, int r, int nv, int* host_out, void* stream) {
    if (r <= 0 || nv <= 0 || !x || !host_out) return -1;
    int* d = ds_argmax_out(r);
    if (!d) return -1;
    const auto s = static_cast<hipStream_t>(stream);
    ds_row_argmax<<<r, kArgThreads, 0, s>>>(x, nv, d);
    if (hipGetLastError() != hipSuccess) return -1;
    if (hipMemcpyAsync(host_out, d, sizeof(int) * 2 * r, hipMemcpyDeviceToHost, s) != hipSuccess) return -1;
    return hipStreamSynchronize(s) == hipSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------------------------------------------
// Engram (layers 1 / 14) GPU part, each step in the arithmetic of the ggml op llama.cpp b11972's deepseek41 graph uses
// (method only), so decode can be bitwise: rows (get_rows of the IQ4_NL table: d * kvalue), kv = engram_kv rows
// (talus_ds_dense_mmvq Q6_K on the q8_1 of the rows), then per hc copy c of token t:
//   xn = rms_norm(x_c), kn = rms_norm(key_c)            (ggml rms_norm, 1024 threads x 4 float4 for n = 5120)
//   p  = (xn * kn) * egate_c                            (two ggml_mul)
//   dot = sum_rows(p) (512 threads, 8-way unrolled partials) * (1 / sqrt(n)) + 0
//   g = sigmoid(sqrt(clamp(|dot|, 1e-6, inf)) * (-2 step(-dot) + 1))
//   x_c += value * g                                    (repeat + mul + add: separate roundings)
namespace {
__constant__ float kDsIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// rows: grid (n_rows_total), 64 threads; out [r][head_dim] f32 of table row ids[r] (IQ4_NL, 18-byte blocks)
__global__ void k_ds_engram_rows(const uint8_t* __restrict__ tab, const int32_t* __restrict__ ids, float* __restrict__ out,
                                 int head_dim, size_t row_bytes) {
    const int r = blockIdx.x;
    const uint8_t* src = tab + (size_t) ids[r] * row_bytes;
    for (int i = threadIdx.x; i < head_dim / 2; i += blockDim.x) {
        const int blk = i / 16, j = i % 16;
        const uint8_t* b = src + blk * 18;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const uint8_t q = b[2 + j];
        out[(size_t) r * head_dim + blk * 32 + j] = d * kDsIq4nl[q & 0xf];
        out[(size_t) r * head_dim + blk * 32 + j + 16] = d * kDsIq4nl[q >> 4];
    }
}

__device__ __forceinline__ float ds_wsum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
// ggml block_reduce SUM for NT threads (NT / 32 waves)
template <int NT>
__device__ __forceinline__ float ds_block_sum(float v, float* sh) {
    v = ds_wsum32(v);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < NT / 32 ? sh[l] : 0.0f;
    return ds_wsum32(v);
}

// rms_norm of rows of n (n % 4 == 0, n / 4 <= 4096): one 1024-thread block per row, 4 float4 per thread (n = 5120)
__global__ __launch_bounds__(1024) void k_ds_rms(const float* __restrict__ x, float* __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) row * n);
    float4* y4 = reinterpret_cast<float4*>(y + (size_t) row * n);
    float4 xs[4];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 1024;
        if (i < n4) {
            xs[k] = x4[i];
            tmp += xs[k].x * xs[k].x + xs[k].y * xs[k].y + xs[k].z * xs[k].z + xs[k].w * xs[k].w;
        }
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float scale = rsqrtf(tmp / n + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = tid + k * 1024;
        if (i < n4) y4[i] = make_float4(scale * xs[k].x, scale * xs[k].y, scale * xs[k].z, scale * xs[k].w);
    }
}

// p = (xn * kn) * egate[c]; rows = T * hc, row r -> copy c = r % hc
__global__ void k_ds_engram_prod(const float* __restrict__ xn, const float* __restrict__ kn, const float* __restrict__ eg,
                                 float* __restrict__ p, int n, int hc) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t o = (size_t) r * n + i;
    const float a = __fmul_rn(xn[o], kn[o]);
    p[o] = __fmul_rn(a, eg[(size_t) (r % hc) * n + i]);
}

// dot[r] = sum_rows(p[r]) (512 threads, ggml reduce_row_f32), then * inv_sqrt_n + 0, then the gate
__global__ __launch_bounds__(512) void k_ds_engram_dot_gate(const float* __restrict__ p, float* __restrict__ gate, int n,
                                                            float inv_sqrt_n) {
    __shared__ float sh[32];
    const int row = blockIdx.x, col = threadIdx.x;
    const float* x = p + (size_t) row * n;
    float st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = col; i < n;) {
        float t8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { t8[j] = i < n ? x[i] : 0.0f; i += 512; }
#pragma unroll
        for (int j = 0; j < 8; ++j) st[j] += t8[j];
    }
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += st[j];
    s = ds_block_sum<512>(s, sh);
    if (col == 0) {
        const float dot = inv_sqrt_n * s + 0.0f;
        const float mag = sqrtf(fminf(fmaxf(fabsf(dot), 1e-6f), INFINITY));
        const float stp = (-dot) > 0.0f ? 1.0f : 0.0f;
        const float sgn = -2.0f * stp + 1.0f;
        const float z = __fmul_rn(mag, sgn);
        gate[row] = 1.0f / (1.0f + expf(-z));
    }
}

// x[t][c][i] += value[t][i] * gate[t * hc + c]   (mul then add, separate roundings). HIP's __fmul_rn / __fadd_rn are
// plain operators, so without the pragma clang contracts them to one FMA (about one value in seven then differs in the last bit).
__global__ void k_ds_engram_apply(float* __restrict__ x, const float* __restrict__ kv, const float* __restrict__ gate, int n,
                                  int hc, int kv_ld) {
#pragma clang fp contract(off)
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = r / hc;
    // llama.cpp: x + round(v * g), two roundings. Plain operators under contract(off): HIP's __fmul_rn/__fadd_rn are
    // header inlines whose instructions keep the file's contract flag, so they still fused into one fma.
    const float v = kv[(size_t) t * kv_ld + (size_t) hc * n + i] * gate[r];
    x[(size_t) r * n + i] = x[(size_t) r * n + i] + v;
}
}  // namespace

// rows: n_rows table row ids -> f32 [n_rows][head_dim]
extern "C" int talus_ds_engram_rows(const void* table, const int32_t* ids, int n_rows, int head_dim, float* out, void* stream) {
    if (n_rows <= 0) return 0;
    k_ds_engram_rows<<<n_rows, 64, 0, static_cast<hipStream_t>(stream)>>>(static_cast<const uint8_t*>(table), ids, out, head_dim,
                                                                          (size_t) head_dim / 32 * 18);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// gate + write for T tokens: x [T][hc][n] (in place), kv [T][kv_ld] (keys c * n, value at hc * n), egate [hc][n];
// scratch >= 3 * T * hc * n + T * hc floats. gate_out (optional) [T][hc].
extern "C" int talus_ds_engram_gate(float* x, const float* kv, int kv_ld, const float* egate, int T, int hc, int n, float eps,
                                    float* scratch, float* gate_out, void* stream) {
    if (T <= 0 || n % 4 != 0 || n / 4 > 4096) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int R = T * hc;
    float* xn = scratch;
    float* kn = xn + (size_t) R * n;
    float* p = kn + (size_t) R * n;
    float* g = gate_out ? gate_out : p + (size_t) R * n;
    k_ds_rms<<<R, 1024, 0, s>>>(x, xn, n, eps);
    // keys: rows t * hc + c of kv at t * kv_ld + c * n
    for (int t = 0; t < T; ++t) k_ds_rms<<<hc, 1024, 0, s>>>(kv + (size_t) t * kv_ld, kn + (size_t) t * hc * n, n, eps);
    k_ds_engram_prod<<<dim3((n + 255) / 256, R), 256, 0, s>>>(xn, kn, egate, p, n, hc);
    k_ds_engram_dot_gate<<<R, 512, 0, s>>>(p, g, n, 1.0f / sqrtf((float) n));
    k_ds_engram_apply<<<dim3((n + 255) / 256, R), 256, 0, s>>>(x, kv, g, n, hc, kv_ld);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ---- mHC (hyper-connections, hc = 4 copies of the residual stream) of one decode token, in llama.cpp b11972's
// order (read for method): hc_mixes = rms_norm (no weight; the non-vec 1024-thread path its launcher takes for
// hc * n = 20480 columns) -> the F32 mmvf mat-vec [hc * n -> (2 + hc) * hc] (k_ds_router_logits: 256 threads) ->
// pre = sigmoid(mix * scale0 + base) + eps, post = 2 sigmoid(mix * scale1 + base) (each op separately rounded),
// comb = the fused softmax + Sinkhorn kernel (dsv4_hc_comb); hc_pre / hc_post = the fused kernels; the final
// collapse (il = -1) = the unfused per-copy mul + sequential adds.
namespace {

__global__ __launch_bounds__(1024) void k_ds_rms_plain(const float* __restrict__ x, float* __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int c = tid; c < n; c += 1024) {
        const float xi = x[c];
        tmp += xi * xi;
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float mean = tmp / n;
    const float scale = rsqrtf(mean + eps);
    for (int c = tid; c < n; c += 1024) y[c] = scale * x[c];
}

constexpr int kHC = 4;

__device__ void ds_hc_norm_cols(float* comb, float eps) {
    for (int idst = 0; idst < kHC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < kHC; ++isrc) sum += comb[idst + kHC * isrc];
        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < kHC; ++isrc) comb[idst + kHC * isrc] *= inv_sum;
    }
}

__device__ void ds_hc_norm_rows(float* comb, float eps) {
    for (int isrc = 0; isrc < kHC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < kHC; ++idst) sum += comb[idst + kHC * isrc];
        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < kHC; ++idst) comb[idst + kHC * isrc] *= inv_sum;
    }
}

__device__ void ds_hc_split_one(const float* __restrict__ mix, const float* __restrict__ scale, const float* __restrict__ base,
                                float eps, int n_iter, float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb_out) {
    for (int i = 0; i < kHC; ++i) {
        // llama runs mul, add, sigmoid, scale_bias as separate ops. Plain operators under contract(off): HIP's
        // __fmul_rn/__fadd_rn are header functions whose ops still contract after inlining
#pragma clang fp contract(off)
        const float a = mix[i] * scale[0] + base[i];
        pre[i] = 1.0f / (1.0f + expf(-a)) + eps;
        const float b = mix[kHC + i] * scale[1] + base[kHC + i];
        post[i] = 2.0f * (1.0f / (1.0f + expf(-b)));
    }
    constexpr int comb_offset = 2 * kHC;
    const float scale_comb = scale[2];
    float comb[kHC * kHC];
    for (int isrc = 0; isrc < kHC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < kHC; ++idst) {
            const int idx = idst + kHC * isrc;
            const float v = mix[comb_offset + idx] * scale_comb + base[comb_offset + idx];
            comb[idx] = v;
            max = fmaxf(max, v);
        }
        float sum = 0.0f;
        for (int idst = 0; idst < kHC; ++idst) {
            const int idx = idst + kHC * isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }
        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < kHC; ++idst) {
            const int idx = idst + kHC * isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }
    ds_hc_norm_cols(comb, eps);
    for (int i = 1; i < n_iter; ++i) {
        ds_hc_norm_rows(comb, eps);
        ds_hc_norm_cols(comb, eps);
    }
    for (int i = 0; i < kHC * kHC; ++i) comb_out[i] = comb[i];
}

// one thread: pre [hc], post [hc], comb [dst + hc * src]
__global__ void k_ds_hc_split(const float* __restrict__ mix, const float* __restrict__ scale, const float* __restrict__ base,
                              float eps, int n_iter, float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb_out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    ds_hc_split_one(mix, scale, base, eps, n_iter, pre, post, comb_out);
}

// TALUS_DS_GPU_FUSE: talus_ds_hc_mixes' k_ds_rms_plain + k_ds_router_logits<1> + k_ds_hc_split in one launch. Block r
// (1024 threads) recomputes the RMS scale exactly as k_ds_rms_plain, then its first 256 threads take mix row r in
// k_ds_router_logits<1>'s order on scale * x (rounded, as the stored normalized copy); the last block to finish runs
// ds_hc_split_one (thread 0) on the mix copied to LDS. Bitwise the three-kernel result; xn is not written.
__global__ __launch_bounds__(1024) void k_ds_hc_mix_dec(const float* __restrict__ x, const float* __restrict__ fn, int nf,
                                                        int nm, float rms_eps, const float* __restrict__ hscale,
                                                        const float* __restrict__ base, float hc_eps, int n_iter,
                                                        float* __restrict__ mix, float* __restrict__ pre,
                                                        float* __restrict__ post, float* __restrict__ comb) {
    __shared__ float sh[32];
    __shared__ float part[8];
    __shared__ float ml[(2 + kHC) * kHC];
    __shared__ bool last;
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float tmp = 0.0f;
    for (int c = tid; c < nf; c += 1024) {
        const float xi = x[c];
        tmp += xi * xi;
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float mean = tmp / nf;
    const float scale = rsqrtf(mean + rms_eps);
    if (tid < 256) {
        const float acc = ds_dot256<true>(reinterpret_cast<const float2*>(fn + (size_t) row * nf),
                                          reinterpret_cast<const float2*>(x), nf / 2, tid, scale);
        const float s = ds_wave_sum(acc);
        if (lane == 0) part[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? part[lane] : 0.0f;
        v = ds_wave_sum(v);
        if (lane == 0) {
            mix[row] = v;
            __threadfence();
            last = atomicAdd(&g_ds_fuse_cnt[1], 1u) == (unsigned) nm - 1;
        }
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < nm) ml[tid] = ds_ld_agent(mix + tid);
    __syncthreads();
    if (tid == 0) {
        ds_hc_split_one(ml, hscale, base, hc_eps, n_iter, pre, post, comb);
        g_ds_fuse_cnt[1] = 0;
    }
}

// row blockIdx.x of the per-row mix blocks
__global__ void k_ds_hc_split_rows(float* __restrict__ mix, const float* __restrict__ scale, const float* __restrict__ base,
                                   float eps, int n_iter, size_t ld_m) {
    if (threadIdx.x != 0) return;
    float* m = mix + blockIdx.x * ld_m;
    constexpr int nm = (2 + kHC) * kHC;
    ds_hc_split_one(m, scale, base, eps, n_iter, m + nm, m + nm + kHC, m + nm + 2 * kHC);
}

__global__ void k_ds_hc_pre(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // llama's runtime-hc loop contracts every step to fma(x, w, sum); spelled out so the unrolled loop cannot pick
    // the other product to fuse
    float sum = 0.0f;
    for (int ih = 0; ih < kHC; ++ih) sum = __fmaf_rn(x[(size_t) ih * n + i], w[ih], sum);
    dst[i] = 1.0f * sum;
}

__global__ void k_ds_hc_post(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ post,
                             const float* __restrict__ comb, float* __restrict__ dst, int n) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n * kHC) return;
    const int i0 = ir % n, idst = ir / n;
    const float p = post[idst];
    // as llama's loop: x * p rounded, then fma(res, comb, sum) per source (see k_ds_hc_pre)
    float sum = __fmul_rn(x[i0], p);
    for (int isrc = 0; isrc < kHC; ++isrc) sum = __fmaf_rn(res[(size_t) isrc * n + i0], comb[idst + kHC * isrc], sum);
    dst[ir] = sum;
}

__global__ void k_ds_hc_final(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ dst, int n) {
#pragma clang fp contract(off)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = x[i] * w[0];
    for (int ih = 1; ih < kHC; ++ih) r = r + x[(size_t) ih * n + i] * w[ih];
    dst[i] = r;
}

// ---- the same mHC ops over T token rows (batched prefill): blockIdx.y (or x for the per-token kernels) = row; each
// row's arithmetic is the one-token kernel's exactly, so a row is bitwise the decode result. Per-row mix block (ld_m
// floats apart): [mix (2 + hc) * hc | pre hc | post hc | comb hc * hc].
__global__ __launch_bounds__(1024) void k_ds_rms_plain_rows(const float* __restrict__ x, float* __restrict__ y, int n,
                                                            float eps, size_t ldx) {
    const float* xr = x + blockIdx.x * ldx;
    float* yr = y + (size_t) blockIdx.x * n;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int c = tid; c < n; c += 1024) {
        const float xi = xr[c];
        tmp += xi * xi;
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float mean = tmp / n;
    const float scale = rsqrtf(mean + eps);
    for (int c = tid; c < n; c += 1024) yr[c] = scale * xr[c];
}

// k_ds_rms_plain_rows' scale only (same reduction): sc[t] = rsqrt(mean(x_t^2) + eps)
__global__ __launch_bounds__(1024) void k_ds_rms_scale_rows(const float* __restrict__ x, float* __restrict__ sc, int n,
                                                            float eps, size_t ldx) {
    const float* xr = x + blockIdx.x * ldx;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int c = tid; c < n; c += 1024) {
        const float xi = xr[c];
        tmp += xi * xi;
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float mean = tmp / n;
    if (tid == 0) sc[blockIdx.x] = rsqrtf(mean + eps);
}

// k_ds_router_logits<1> with row = blockIdx.x, token = blockIdx.y
__global__ __launch_bounds__(256) void k_ds_mix_rows(const float* __restrict__ W, const float* __restrict__ x,
                                                     float* __restrict__ out, int n_in, size_t ld_m) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2* w2 = reinterpret_cast<const float2*>(W + (size_t) row * n_in);
    const float2* x2 = reinterpret_cast<const float2*>(x + (size_t) blockIdx.y * n_in);
    const int n2 = n_in / 2;
    float acc = 0.0f;
    for (int c = tid; c < n2; c += 256) {
        const float2 a = w2[c];
        const float2 b = x2[c];
        acc = __builtin_fmaf(a.x, b.x, acc);
        acc = __builtin_fmaf(a.y, b.y, acc);
    }
    __shared__ float part[8];
    const float s = ds_wave_sum(acc);
    if (lane == 0) part[warp] = s;
    __syncthreads();
    if (warp != 0) return;
    float v = lane < 8 ? part[lane] : 0.0f;
    v = ds_wave_sum(v);
    if (lane == 0) out[blockIdx.y * ld_m + row] = v;
}

__global__ void k_ds_hc_pre_rows(const float* __restrict__ x, const float* __restrict__ mix, float* __restrict__ dst,
                                 int n, size_t ldx, size_t ld_m, int w_off) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* xr = x + blockIdx.y * ldx;
    const float* w = mix + blockIdx.y * ld_m + w_off;
    float sum = 0.0f;
    for (int ih = 0; ih < kHC; ++ih) sum = __fmaf_rn(xr[(size_t) ih * n + i], w[ih], sum);
    dst[(size_t) blockIdx.y * n + i] = 1.0f * sum;
}

__global__ void k_ds_hc_post_rows(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ mix,
                                  float* __restrict__ dst, int n, size_t ldx, size_t ld_m, int p_off) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n * kHC) return;
    const size_t t = blockIdx.y;
    const float* post = mix + t * ld_m + p_off;
    const float* comb = post + kHC;
    const float* rr = res + t * kHC * n;
    const int i0 = ir % n, idst = ir / n;
    const float p = post[idst];
    float sum = __fmul_rn(x[t * ldx + i0], p);
    for (int isrc = 0; isrc < kHC; ++isrc) sum = __fmaf_rn(rr[(size_t) isrc * n + i0], comb[idst + kHC * isrc], sum);
    dst[t * kHC * n + ir] = sum;
}

}  // namespace

// x [hc][n] -> mix [(2 + hc) * hc], pre [hc], post [hc], comb [hc * hc]; xn: scratch of hc * n floats. fn [mix][hc * n] F32.
extern "C" int talus_ds_hc_mixes(const float* x, const float* fn, const float* scale, const float* base, int hc, int n,
                                 float rms_eps, float hc_eps, int n_iter, float* xn, float* mix, float* pre, float* post,
                                 float* comb, void* stream) {
    if (hc != kHC || ((hc * n) & 1)) return -1;
    auto s = static_cast<hipStream_t>(stream);
    const int nf = hc * n, nm = (2 + hc) * hc;
    if (ds_gpu_fuse() != 0) {
        k_ds_hc_mix_dec<<<nm, 1024, 0, s>>>(x, fn, nf, nm, rms_eps, scale, base, hc_eps, n_iter, mix, pre, post, comb);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    k_ds_rms_plain<<<1, 1024, 0, s>>>(x, xn, nf, rms_eps);
    if (ds_logits_u()) k_ds_router_logits1u<4><<<nm, 256, 0, s>>>(fn, xn, mix, nf);
    else k_ds_router_logits<1><<<nm, 256, 0, s>>>(fn, xn, mix, nf, nm, nf);
    k_ds_hc_split<<<1, 32, 0, s>>>(mix, scale, base, hc_eps, n_iter, pre, post, comb);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [n] = sum_h x[h] * w[h] (fused hc_pre, il >= 0)
extern "C" int talus_ds_hc_pre(const float* x, const float* w, float* y, int hc, int n, void* stream) {
    if (hc != kHC) return -1;
    k_ds_hc_pre<<<(n + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(x, w, y, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [hc][n] = x * post[d] + sum_s res[s] * comb[d + hc s] (fused hc_post). y must not alias res.
extern "C" int talus_ds_hc_post(const float* x, const float* res, const float* post, const float* comb, float* y, int hc, int n,
                                void* stream) {
    if (hc != kHC) return -1;
    k_ds_hc_post<<<(n * hc + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(x, res, post, comb, y, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [n] = ((x0 w0 + x1 w1) + x2 w2) + x3 w3, every op rounded (the unfused final collapse)
extern "C" int talus_ds_hc_final(const float* x, const float* w, float* y, int hc, int n, void* stream) {
    if (hc != kHC) return -1;
    k_ds_hc_final<<<(n + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(x, w, y, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// TALUS_DS_MIX_T (bitwise; default 3, 0 = kill switch: k_ds_mix_rows, one block per (mix row, token) re-reading the
// token's hc * n activations nm times; the tiled form is faster, all fnv equal): the mix dots through k_ds_router_logits_t (same per-dot order as k_ds_mix_rows ==
// k_ds_router_logits<1>). 1 = 4 rows x 16 tokens, 2 = 8 x 8, 3 = 8 x 16, 4 = 12 x 8, 5 = 24 x 4.
static int ds_mix_t() {
    static const int v = [] { const char* e = getenv("TALUS_DS_MIX_T"); return e ? atoi(e) : 3; }();
    return v;
}

// ld_x: x row stride; sc != nullptr: x rows are raw, scaled by sc[t] in the kernel (TALUS_DS_MIX_FUSE)
template <int NE, int NT>
static bool ds_mix_t_launch(const float* W, const float* x, int ld_x, const float* sc, float* out, int n_in, int nm,
                            int ld_m, int T, hipStream_t s) {
    if (nm % NE) return false;
    const dim3 g(nm / NE, (T + NT - 1) / NT);
    if (sc != nullptr)
        k_ds_router_logits_t<NE, NT, true><<<g, 256, 0, s>>>(W, x, out, n_in, ld_x, T, ld_m, sc);
    else
        k_ds_router_logits_t<NE, NT><<<g, 256, 0, s>>>(W, x, out, n_in, ld_x, T, ld_m);
    return true;
}

static bool ds_mix_tiled(int v, const float* W, const float* x, int ld_x, const float* sc, float* out, int n_in, int nm,
                         int ld_m, int T, hipStream_t s) {
    switch (v) {
        case 1: return ds_mix_t_launch<4, 16>(W, x, ld_x, sc, out, n_in, nm, ld_m, T, s);
        case 2: return ds_mix_t_launch<8, 8>(W, x, ld_x, sc, out, n_in, nm, ld_m, T, s);
        case 3: return ds_mix_t_launch<8, 16>(W, x, ld_x, sc, out, n_in, nm, ld_m, T, s);
        case 4: return ds_mix_t_launch<12, 8>(W, x, ld_x, sc, out, n_in, nm, ld_m, T, s);
        case 5: return ds_mix_t_launch<24, 4>(W, x, ld_x, sc, out, n_in, nm, ld_m, T, s);
        default: return false;
    }
}

// TALUS_DS_MIX_FUSE (default on, bitwise; =0 kill switch; needs a tiled TALUS_DS_MIX_T): the mix's RMS norm is folded
// into the mix kernel (k_ds_rms_scale_rows writes one scale per token; the T x hc n normalized copy is never written or
// re-read). Faster prefill at 16K-120K.
static bool ds_mix_fuse() {
    static const bool v = [] { const char* e = getenv("TALUS_DS_MIX_FUSE"); return e == nullptr || atoi(e) != 0; }();
    return v;
}

// T token rows: x rows ldx floats apart ([hc][n] each) -> per-row mix blocks (ld_m apart, see k_ds_hc_split_rows);
// xn: scratch of T * hc * n floats. Bitwise talus_ds_hc_mixes per row.
extern "C" int talus_ds_hc_mixes_rows(const float* x, size_t ldx, const float* fn, const float* scale, const float* base,
                                      int hc, int n, float rms_eps, float hc_eps, int n_iter, float* xn, float* mix,
                                      size_t ld_m, int T, void* stream) {
    if (hc != kHC || ((hc * n) & 1) || T <= 0 || T > 65535) return -1;
    auto s = static_cast<hipStream_t>(stream);
    const int nf = hc * n, nm = (2 + hc) * hc;
    const int mv = ds_mix_t();
    const int ne = mv == 1 ? 4 : mv == 2 || mv == 3 ? 8 : mv == 4 ? 12 : mv == 5 ? 24 : 0;
    if (ds_mix_fuse() && ne > 0 && nm % ne == 0 && (ldx & 1) == 0 && ldx <= (size_t) INT32_MAX) {
        k_ds_rms_scale_rows<<<T, 1024, 0, s>>>(x, xn, nf, rms_eps, ldx);
        ds_mix_tiled(mv, fn, x, (int) ldx, xn, mix, nf, nm, (int) ld_m, T, s);
    } else {
        k_ds_rms_plain_rows<<<T, 1024, 0, s>>>(x, xn, nf, rms_eps, ldx);
        if (!ds_mix_tiled(mv, fn, xn, nf, nullptr, mix, nf, nm, (int) ld_m, T, s))
            k_ds_mix_rows<<<dim3(nm, T), 256, 0, s>>>(fn, xn, mix, nf, ld_m);
    }
    k_ds_hc_split_rows<<<T, 32, 0, s>>>(mix, scale, base, hc_eps, n_iter, ld_m);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [T][n]: row t = hc_pre(x + t ldx, mix_t + w_off)
extern "C" int talus_ds_hc_pre_rows(const float* x, size_t ldx, const float* mix, size_t ld_m, int w_off, float* y, int hc,
                                    int n, int T, void* stream) {
    if (hc != kHC || T <= 0 || T > 65535) return -1;
    k_ds_hc_pre_rows<<<dim3((n + 255) / 256, T), 256, 0, static_cast<hipStream_t>(stream)>>>(x, mix, y, n, ldx, ld_m, w_off);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [T][hc][n]: row t = hc_post(x + t ldx, res + t hc n, post = mix_t + p_off, comb = post + hc). y must not alias res.
extern "C" int talus_ds_hc_post_rows(const float* x, size_t ldx, const float* res, const float* mix, size_t ld_m, int p_off,
                                     float* y, int hc, int n, int T, void* stream) {
    if (hc != kHC || T <= 0 || T > 65535) return -1;
    k_ds_hc_post_rows<<<dim3((n * hc + 255) / 256, T), 256, 0, static_cast<hipStream_t>(stream)>>>(x, res, mix, y, n, ldx,
                                                                                                   ld_m, p_off);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ---- TALUS_DS_VHC (verify stage 2, A8; opt-in): the decode mHC kernels over up to kHcV verify rows in one launch,
// each row through its own pointers (the verify keeps one buffer per row). Every kernel body is the one-row kernel's
// statement for statement (k_ds_rms_plain, k_ds_router_logits<1>, k_ds_hc_split, k_ds_hc_pre, k_ds_hc_post,
// k_ds_hc_final); only the row's pointers come from the argument table, so row i is bitwise the decode call.
namespace {

constexpr int kHcV = 16;
struct HcV {
    const float* x[kHcV];    // mixes / pre / post / final: the row's [hc][n] input (post: the sublayer output [n])
    const float* r[kHcV];    // post: res [hc][n]
    const float* w[kHcV];    // pre / final: weights [hc]; post: post [hc]
    const float* c[kHcV];    // post: comb [hc * hc]
    float* o[4][kHcV];       // mixes: mix / pre / post / comb; pre / post / final: o[0] = y
};

__global__ __launch_bounds__(1024) void k_ds_rms_plain_v(const HcV a, float* __restrict__ xn, int n, float eps) {
    const float* x = a.x[blockIdx.x];
    float* y = xn + (size_t) blockIdx.x * n;
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    float tmp = 0.0f;
    for (int c = tid; c < n; c += 1024) {
        const float xi = x[c];
        tmp += xi * xi;
    }
    tmp = ds_block_sum<1024>(tmp, sh);
    const float mean = tmp / n;
    const float scale = rsqrtf(mean + eps);
    for (int c = tid; c < n; c += 1024) y[c] = scale * x[c];
}

// k_ds_router_logits<1>: mix row blockIdx.x of verify row blockIdx.y
__global__ __launch_bounds__(256) void k_ds_mix_v(const float* __restrict__ W, const float* __restrict__ xn, const HcV a,
                                                  int n_in) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float2* w2 = reinterpret_cast<const float2*>(W + (size_t) row * n_in);
    const float* x = xn + (size_t) blockIdx.y * n_in;
    const int n2 = n_in / 2;
    float acc[1];
    acc[0] = 0.0f;
    for (int c = tid; c < n2; c += 256) {
        const float2 wa = w2[c];
        const float2 b = reinterpret_cast<const float2*>(x)[c];
        acc[0] = __builtin_fmaf(wa.x, b.x, acc[0]);
        acc[0] = __builtin_fmaf(wa.y, b.y, acc[0]);
    }
    __shared__ float part[1][8];
    {
        const float s = ds_wave_sum(acc[0]);
        if (lane == 0) part[0][warp] = s;
    }
    __syncthreads();
    if (warp != 0) return;
    float v = lane < 8 ? part[0][lane] : 0.0f;
    v = ds_wave_sum(v);
    if (lane == 0) a.o[0][blockIdx.y][row] = v;
}

__global__ void k_ds_hc_split_v(const HcV a, const float* __restrict__ scale, const float* __restrict__ base, float eps,
                                int n_iter) {
    if (threadIdx.x != 0) return;
    const int t = blockIdx.x;
    ds_hc_split_one(a.o[0][t], scale, base, eps, n_iter, a.o[1][t], a.o[2][t], a.o[3][t]);
}

__global__ void k_ds_hc_pre_v(const HcV a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* x = a.x[blockIdx.y];
    const float* w = a.w[blockIdx.y];
    float sum = 0.0f;
    for (int ih = 0; ih < kHC; ++ih) sum = __fmaf_rn(x[(size_t) ih * n + i], w[ih], sum);
    a.o[0][blockIdx.y][i] = 1.0f * sum;
}

__global__ void k_ds_hc_post_v(const HcV a, int n) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= n * kHC) return;
    const int t = blockIdx.y;
    const float* x = a.x[t];
    const float* res = a.r[t];
    const float* post = a.w[t];
    const float* comb = a.c[t];
    const int i0 = ir % n, idst = ir / n;
    const float p = post[idst];
    float sum = __fmul_rn(x[i0], p);
    for (int isrc = 0; isrc < kHC; ++isrc) sum = __fmaf_rn(res[(size_t) isrc * n + i0], comb[idst + kHC * isrc], sum);
    a.o[0][t][ir] = sum;
}

__global__ void k_ds_hc_final_v(const HcV a, int n) {
#pragma clang fp contract(off)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* x = a.x[blockIdx.y];
    const float* w = a.w[blockIdx.y];
    float r = x[i] * w[0];
    for (int ih = 1; ih < kHC; ++ih) r = r + x[(size_t) ih * n + i] * w[ih];
    a.o[0][blockIdx.y][i] = r;
}

HcV hc_v_zero() {
    HcV a;
    for (int i = 0; i < kHcV; ++i) {
        a.x[i] = a.r[i] = a.w[i] = a.c[i] = nullptr;
        for (int j = 0; j < 4; ++j) a.o[j][i] = nullptr;
    }
    return a;
}

}  // namespace

// talus_ds_hc_mixes (the separate-kernel path: rms_plain, router_logits<1>, hc_split) over T rows: row t reads x[t] and
// writes mix[t] / pre[t] / post[t] / comb[t]; xn: scratch of T * hc * n floats. Host pointer arrays of T entries.
extern "C" int talus_ds_hc_mixes_v(const float* const* x, const float* fn, const float* scale, const float* base, int hc,
                                   int n, float rms_eps, float hc_eps, int n_iter, float* xn, float* const* mix,
                                   float* const* pre, float* const* post, float* const* comb, int T, void* stream) {
    if (hc != kHC || ((hc * n) & 1) || T < 1 || T > kHcV) return -1;
    auto s = static_cast<hipStream_t>(stream);
    const int nf = hc * n, nm = (2 + hc) * hc;
    HcV a = hc_v_zero();
    for (int t = 0; t < T; ++t) {
        a.x[t] = x[t];
        a.o[0][t] = mix[t];
        a.o[1][t] = pre[t];
        a.o[2][t] = post[t];
        a.o[3][t] = comb[t];
    }
    k_ds_rms_plain_v<<<T, 1024, 0, s>>>(a, xn, nf, rms_eps);
    k_ds_mix_v<<<dim3(nm, T), 256, 0, s>>>(fn, xn, a, nf);
    k_ds_hc_split_v<<<T, 32, 0, s>>>(a, scale, base, hc_eps, n_iter);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_hc_pre over T rows: y[t] [n] = hc_pre(x[t], w[t])
extern "C" int talus_ds_hc_pre_v(const float* const* x, const float* const* w, float* const* y, int hc, int n, int T,
                                 void* stream) {
    if (hc != kHC || T < 1 || T > kHcV) return -1;
    HcV a = hc_v_zero();
    for (int t = 0; t < T; ++t) {
        a.x[t] = x[t];
        a.w[t] = w[t];
        a.o[0][t] = y[t];
    }
    k_ds_hc_pre_v<<<dim3((n + 255) / 256, T), 256, 0, static_cast<hipStream_t>(stream)>>>(a, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_hc_post over T rows: y[t] [hc][n] = hc_post(x[t], res[t], post[t], comb[t]); y[t] must not alias res[t]
extern "C" int talus_ds_hc_post_v(const float* const* x, const float* const* res, const float* const* post,
                                  const float* const* comb, float* const* y, int hc, int n, int T, void* stream) {
    if (hc != kHC || T < 1 || T > kHcV) return -1;
    HcV a = hc_v_zero();
    for (int t = 0; t < T; ++t) {
        a.x[t] = x[t];
        a.r[t] = res[t];
        a.w[t] = post[t];
        a.c[t] = comb[t];
        a.o[0][t] = y[t];
    }
    k_ds_hc_post_v<<<dim3((n * hc + 255) / 256, T), 256, 0, static_cast<hipStream_t>(stream)>>>(a, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_hc_final over T rows: y[t] [n] = hc_final(x[t], w[t])
extern "C" int talus_ds_hc_final_v(const float* const* x, const float* const* w, float* const* y, int hc, int n, int T,
                                   void* stream) {
    if (hc != kHC || T < 1 || T > kHcV) return -1;
    HcV a = hc_v_zero();
    for (int t = 0; t < T; ++t) {
        a.x[t] = x[t];
        a.w[t] = w[t];
        a.o[0][t] = y[t];
    }
    k_ds_hc_final_v<<<dim3((n + 255) / 256, T), 256, 0, static_cast<hipStream_t>(stream)>>>(a, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
