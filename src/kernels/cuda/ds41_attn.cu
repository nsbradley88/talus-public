// src/kernels/cuda/ds41_attn.cu - DeepSeek V4.1 attention-block decode kernels (talus#103 M2/M3): the raw (SWA-only,
// compress ratio 0) attention of one token, each op in the arithmetic llama.cpp b11972 runs on gfx1151 at decode, so
// decode is bitwise the reference's (read for method only; nothing copied):
//   - rms_norm(x) * w: ggml rms_norm's float4 path, (block, float4 per thread) = (1024, 4) for 5120, (512, 1) for
//     1280, (128, 1) for 512; sum of squares per thread, block sum (xor butterflies, wave sums via shared), scale =
//     rsqrtf(sum / n + eps), out = (scale * x) * w.
//   - rope NORM on dims [n_offs, n_offs + n_dims) (forward and back): theta = pos * powf(theta_scale, iw / 2.0f),
//     ext_factor 0 (no YaRN ramp) for the raw layers, c = cosf(theta) * mscale, s = sinf(theta) * mscale (back: -s),
//     out = (x0 c - x1 s, x0 s + x1 c); the other dims copied.
//   - flash attention, D = 512, one KV head, f16 cache (V = K): the TILE kernel's decode configuration on RDNA
//     (8 heads per 256-thread block, one wave per head, 64-key tiles split across parallel blocks): Q * scale rounded
//     to f16; per key a chain of v_dot2_f32_f16 over the 256 half2 pairs in order; + mask; running max with the
//     2.079 offset; softmax with f32 sum and f16 probabilities; V accumulated in half2 (lane l owns half2 pairs
//     64 j + 2 l + {0, 1}); sinks folded in by block 0; partial results combined as sum_l e^(m_l - M) o_l /
//     sum_l e^(m_l - M) s_l.
// The Q6_K mat-vecs (q_a, q_b, kv, wo_a per group, wo_b) are talus_ds_dense_mmvq (ds41_moe.cu).
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

__device__ __forceinline__ float da_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float da_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

// rms_norm * w, one block of BS threads per row, VPT float4 per thread (n % 4 == 0, n / 4 <= BS * VPT)
template <int BS, int VPT>
__global__ __launch_bounds__(BS) void k_da_rms_mul(const float* __restrict__ x, const float* __restrict__ w,
                                                   float* __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    const int row = blockIdx.x, tid = threadIdx.x, n4 = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) row * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y + (size_t) row * n);
    float4 xs[VPT];
    float tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int i = tid + k * BS;
        if (i < n4) {
            xs[k] = x4[i];
            tmp += xs[k].x * xs[k].x + xs[k].y * xs[k].y + xs[k].z * xs[k].z + xs[k].w * xs[k].w;
        }
    }
    tmp = da_wsum(tmp);
    if (BS > 32) {
        const int wv = tid / 32, l = tid % 32;
        if (l == 0) sh[wv] = tmp;
        __syncthreads();
        tmp = l < BS / 32 ? sh[l] : 0.0f;
        tmp = da_wsum(tmp);
    }
    const float scale = rsqrtf(tmp / n + eps);
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int i = tid + k * BS;
        if (i < n4) {
            float4 r = make_float4(scale * xs[k].x, scale * xs[k].y, scale * xs[k].z, scale * xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            y4[i] = r;
        }
    }
}

// rope NORM over rows of ne0 (one thread per pair): x/y [rows][ne0], row r at position pos + (r / rpp) pstep
// (single-token launches: rpp = rows, pstep 0). x == y is allowed (each thread reads its pair before writing it).
// H: also writes each y value to yh [rows][ne0] in FP16 (round to nearest, as tk_ds_f2h_rows converts y later).
template <bool FWD, bool H = false>
__global__ void k_da_rope(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos0, int rpp,
                          int pstep, float theta_scale, float mscale, __half* yh = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_ne = ne0 / 2;
    if (idx >= half_ne * rows) return;
    const int r = idx / half_ne, i0 = 2 * (idx % half_ne);
    const int pos = pos0 + (r / rpp) * pstep;
    const float* xr = x + (size_t) r * ne0;
    float* yr = y + (size_t) r * ne0;
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        const float v0 = xr[i0], v1 = xr[i0 + 1];
        yr[i0] = v0;
        yr[i0 + 1] = v1;
        if (H) reinterpret_cast<__half2*>(yh + (size_t) r * ne0)[i0 / 2] = __float22half2_rn(make_float2(v0, v1));
        return;
    }
    const int iw = i0 - n_offs;
    const float theta_base = pos * powf(theta_scale, iw / 2.0f);
    const float theta = 1.0f * theta_base;   // freq_scale 1, ext_factor 0
    float c = cosf(theta) * mscale;
    float s = sinf(theta) * mscale;
    if (!FWD) s *= -1.0f;
    const float x0 = xr[i0], x1 = xr[i0 + 1];
    const float v0 = x0 * c - x1 * s, v1 = x0 * s + x1 * c;
    yr[i0] = v0;
    yr[i0 + 1] = v1;
    if (H) reinterpret_cast<__half2*>(yh + (size_t) r * ne0)[i0 / 2] = __float22half2_rn(make_float2(v0, v1));
}

// rope NORM with the YaRN ramp (compressed layers): ggml rope_yarn with freq_factor 1, ramp on the integer pair index
template <bool FWD, bool H = false>
__global__ void k_da_rope_yarn(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos0, int rpp,
                               int pstep, float theta_scale, float freq_scale, float ext_factor, float attn_factor,
                               float corr0, float corr1, __half* yh = nullptr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half_ne = ne0 / 2;
    if (idx >= half_ne * rows) return;
    const int r = idx / half_ne, i0 = 2 * (idx % half_ne);
    const int pos = pos0 + (r / rpp) * pstep;
    const float* xr = x + (size_t) r * ne0;
    float* yr = y + (size_t) r * ne0;
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        const float v0 = xr[i0], v1 = xr[i0 + 1];
        yr[i0] = v0;
        yr[i0 + 1] = v1;
        if (H) reinterpret_cast<__half2*>(yh + (size_t) r * ne0)[i0 / 2] = __float22half2_rn(make_float2(v0, v1));
        return;
    }
    const int iw = i0 - n_offs;
    const float theta_extrap = pos * powf(theta_scale, iw / 2.0f);
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float yv = (iw / 2 - corr0) / fmaxf(0.001f, corr1 - corr0);
        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, yv))) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    float c = cosf(theta) * mscale;
    float s = sinf(theta) * mscale;
    if (!FWD) s *= -1.0f;
    const float x0 = xr[i0], x1 = xr[i0 + 1];
    const float v0 = x0 * c - x1 * s, v1 = x0 * s + x1 * c;
    yr[i0] = v0;
    yr[i0 + 1] = v1;
    if (H) reinterpret_cast<__half2*>(yh + (size_t) r * ne0)[i0 / 2] = __float22half2_rn(make_float2(v0, v1));
}

// BF16 weight [nrows][ncols] x f32 vector, one block of BS threads per row: ggml mul_mat_vec_f (HIP bf16 branch,
// ncols_dst 1): per thread a mad chain over bf16 pairs col2 = tid, tid + BS, ...; xor-butterfly wave sum; BS > 32:
// wave partials through shared (zeroed first), second wave sum.
template <int BS>
__global__ __launch_bounds__(BS) void k_da_bf16_mv(const uint32_t* __restrict__ w, const float* __restrict__ x,
                                                   float* __restrict__ y, int ncols2) {
    __shared__ float buf[32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const uint32_t* wr = w + (size_t) row * ncols2;
    const float2* x2 = reinterpret_cast<const float2*>(x);
    if (BS > 32) {
        if (tid < 32) buf[tid] = 0.0f;
        __syncthreads();
    }
    float sumf = 0.0f;
    for (int c2 = tid; c2 < ncols2; c2 += BS) {
        const uint32_t t = wr[c2];
        const float2 yv = x2[c2];
        const float w0 = __uint_as_float(t << 16), w1 = __uint_as_float(t & 0xFFFF0000u);
        sumf += w0 * yv.x;
        sumf += w1 * yv.y;
    }
    sumf = da_wsum(sumf);
    if (BS > 32) {
        buf[tid / 32] = sumf;
        __syncthreads();
        if (tid < 32) {
            sumf = buf[tid];
            sumf = da_wsum(sumf);
        }
    }
    if (tid == 0) y[row] = sumf;
}

// k_da_bf16_mv for ntok vectors (x rows at ldx floats, y rows at ldy): one block per weight row and NB tokens, the
// weight row read once; per token the same mad chain, thread partition (BS from ncols as talus_ds_bf16_mv) and wave
// sums as k_da_bf16_mv, so each y element is bitwise the one-vector result.
template <int BS, int NB>
__global__ __launch_bounds__(BS) void k_da_bf16_mm(const uint32_t* __restrict__ w, const float* __restrict__ x,
                                                   float* __restrict__ y, int ncols2, int ntok, long long ldx,
                                                   long long ldy) {
    __shared__ float buf[NB][32];
    const int row = blockIdx.x, tid = threadIdx.x, t0 = blockIdx.y * NB;
    const int nt = min(NB, ntok - t0);
    const uint32_t* wr = w + (size_t) row * ncols2;
    if (BS > 32) {
        for (int j = tid; j < NB * 32; j += BS) buf[j / 32][j % 32] = 0.0f;
        __syncthreads();
    }
    float sumf[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) sumf[j] = 0.0f;
    for (int c2 = tid; c2 < ncols2; c2 += BS) {
        const uint32_t t = wr[c2];
        const float w0 = __uint_as_float(t << 16), w1 = __uint_as_float(t & 0xFFFF0000u);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            if (j < nt) {
                const float2 yv = reinterpret_cast<const float2*>(x + (size_t) (t0 + j) * ldx)[c2];
                sumf[j] += w0 * yv.x;
                sumf[j] += w1 * yv.y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) sumf[j] = da_wsum(sumf[j]);
    if (BS > 32) {
#pragma unroll
        for (int j = 0; j < NB; ++j) buf[j][tid / 32] = sumf[j];
        __syncthreads();
        if (tid < 32) {
#pragma unroll
            for (int j = 0; j < NB; ++j) sumf[j] = da_wsum(buf[j][tid]);
        }
    }
    if (tid == 0) {
#pragma unroll
        for (int j = 0; j < NB; ++j)
            if (j < nt) y[(size_t) (t0 + j) * ldy + row] = sumf[j];
    }
}

// compressor pooling of one block, per dim d (one block of NTH threads each): ggml soft_max over the ratio source
// scores (NTH = soft_max's block: 32, doubled while < ratio), times the source values (rounded product), then
// ggml sum_rows' reduce_row_f32 with 32 threads (8-way unrolled partials, wave sum). v, s rows at stride rs; s null = zeros.
template <int NTH>
__global__ __launch_bounds__(NTH) void k_da_comp_pool(const float* __restrict__ v, const float* __restrict__ s,
                                                      float* __restrict__ out, int n, int ratio, int rs,
                                                      size_t bs = 0, int ldo = 0) {
    v += blockIdx.y * bs;
    if (s) s += blockIdx.y * bs;
    out += (size_t) blockIdx.y * ldo;
    __shared__ float buf[32];
    __shared__ float prod[1024];
    const int d = blockIdx.x, tid = threadIdx.x, wv = tid / 32, l = tid % 32;
    float val = -INFINITY, mx = -INFINITY;
    if (tid < ratio) {
        val = (s ? s[(size_t) tid * rs + d] : 0.0f) * 1.0f + 0.0f;
        mx = val;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if (NTH > 32) {
        if (l == 0) buf[wv] = mx;
        __syncthreads();
        mx = l < NTH / 32 ? buf[l] : -INFINITY;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        __syncthreads();
    }
    float e = 0.0f, tmp = 0.0f;
    if (tid < ratio) {
        e = expf(val - mx);
        tmp = e;
    }
    tmp = da_wsum(tmp);
    if (NTH > 32) {
        if (l == 0) buf[wv] = tmp;
        __syncthreads();
        tmp = l < NTH / 32 ? buf[l] : 0.0f;
        tmp = da_wsum(tmp);
    }
    const float inv_sum = 1.0f / tmp;
    if (tid < ratio) prod[tid] = __fmul_rn(v[(size_t) tid * rs + d], __fmul_rn(e, inv_sum));
    __syncthreads();
    if (tid < 32) {
        float st[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = tid; i < ratio;) {
            float tt[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                tt[j] = i < ratio ? prod[i] : 0.0f;
                i += 32;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) st[j] += tt[j];
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += st[j];
        sum = da_wsum(sum);
        if (tid == 0) out[d] = sum;
    }
}

__global__ void k_da_f2h(const float* __restrict__ x, __half* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n / 2) reinterpret_cast<__half2*>(y)[i] = make_half2(x[2 * i], x[2 * i + 1]);
}

constexpr int kD = 512, kD2 = 256, kHPB = 8, kTile = 64;
constexpr float kKqMaxOff = 3.0f * 0.6931f;

__device__ __forceinline__ void da_dot2(float& acc, const __half2 v, const __half2 u) {
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
}

// grid (n_head / 8, PB), 256 threads; wave w = head 8 blockIdx.x + w. q [n_head][512] f32, kc [n_kv][512] f16 (V = K),
// mask [n_kv] f16, parts [n_head][PB][512], meta [n_head][PB] (PB > 1); PB == 1 writes the normalised out directly.
__global__ __launch_bounds__(256) void k_da_fa_tile(const float* __restrict__ q, const __half* __restrict__ kc,
                                                    const __half* __restrict__ mask, const float* __restrict__ sinks,
                                                    float* __restrict__ parts, float2* __restrict__ meta, int n_kv, float scale) {
    __shared__ __half2 Qs[kHPB][kD2];
    __shared__ __half Ps[kHPB][kTile];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, head = blockIdx.x * kHPB + w;
    const int PB = gridDim.y;
    const float* qh = q + (size_t) head * kD;
    for (int i0 = 0; i0 < kD; i0 += 128) {
        float tf[4];
#pragma unroll
        for (int i1 = 0; i1 < 4; ++i1) tf[i1] = qh[i0 + lane * 4 + i1];
#pragma unroll
        for (int i1 = 0; i1 < 4; ++i1) tf[i1] *= scale;
        Qs[w][i0 / 2 + lane * 2 + 0] = make_half2(tf[0], tf[1]);
        Qs[w][i0 / 2 + lane * 2 + 1] = make_half2(tf[2], tf[3]);
    }
    __syncthreads();
    const __half2* K2 = reinterpret_cast<const __half2*>(kc);
    float kq_max = -FLT_MAX / 2.0f, kq_sum = 0.0f;
    __half2 vkq[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) vkq[m] = make_half2(0.0f, 0.0f);
    for (int k0 = blockIdx.y * kTile; k0 < n_kv; k0 += PB * kTile) {
        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const __half2* kr = K2 + (size_t) (k0 + lane + 32 * j) * kD2;
            for (int p = 0; p < kD2; ++p) da_dot2(acc[j], kr[p], Qs[w][p]);
        }
        float mx = kq_max;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[j] += 1.0f * __half2float(mask[k0 + lane + 32 * j]);
            mx = fmaxf(mx, acc[j] + kKqMaxOff);
        }
        mx = da_wmax(mx);
        const float ms = expf(kq_max - mx);
        kq_max = mx;
        float add = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float val = expf(acc[j] - kq_max);
            add += val;
            Ps[w][lane + 32 * j] = __float2half(val);
        }
        kq_sum = kq_sum * ms + add;
        const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[m] *= ms2;
        __syncthreads();
        for (int k = 0; k < kTile; ++k) {
            const __half2* vr = K2 + (size_t) (k0 + k) * kD2;
            __half2 vk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) vk[m] = vr[(m / 2) * 64 + lane * 2 + (m % 2)];
            const __half2 p2 = __half2half2(Ps[w][k]);
#pragma unroll
            for (int m = 0; m < 8; ++m) vkq[m] += vk[m] * p2;
        }
        __syncthreads();
    }
    kq_sum = da_wsum(kq_sum);
    if (sinks && blockIdx.y == 0) {
        const float sink = sinks[head];
        const float mn = fmaxf(kq_max, sink);
        const float ms = expf(kq_max - mn);
        kq_max = mn;
        const float val = expf(sink - kq_max);
        kq_sum = kq_sum * ms + val;
        const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[m] *= ms2;
    }
    const float osc = PB == 1 ? 1.0f / kq_sum : 1.0f;
    float* dst = parts + ((size_t) head * PB + blockIdx.y) * kD;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float2 t = __half22float2(vkq[m]);
        t.x *= osc;
        t.y *= osc;
        const int h2 = (m / 2) * 64 + lane * 2 + (m % 2);
        dst[2 * h2] = t.x;
        dst[2 * h2 + 1] = t.y;
    }
    if (PB > 1 && lane == 0) meta[(size_t) head * PB + blockIdx.y] = make_float2(kq_max, kq_sum);
}

// grid n_head, 512 threads
__global__ __launch_bounds__(512) void k_da_fa_combine(const float* __restrict__ parts, const float2* __restrict__ meta,
                                                       float* __restrict__ out, int PB) {
    const int head = blockIdx.x, tid = threadIdx.x;
    const float* P = parts + (size_t) head * PB * kD;
    const float2* M = meta + (size_t) head * PB;
    float kqmax = M[0].x;
    for (int l = 1; l < PB; ++l) kqmax = fmaxf(kqmax, M[l].x);
    float num = 0.0f, den = 0.0f;
    for (int l = 0; l < PB; ++l) {
        const float s = expf(M[l].x - kqmax);
        num += s * P[(size_t) l * kD + tid];
        den += s * M[l].y;
    }
    out[(size_t) head * kD + tid] = num / den;
}

// Batched prefill FA (TALUS_DS_PF_FAB): G tokens of one layer in one launch, grid (n_head / 8, pbmax, G). Token g has
// its own q / out / scratch rows, mask row, n_kv and pb; K rows < nraw come from the shared raw ring, the rest from
// the token's own gathered rows. The body is k_da_fa_tile's, statement for statement (same per-token arithmetic,
// so bitwise equal to G one-token calls); only the tile base pointer and PB = pb[g] differ.
constexpr int kFabMax = 64;
struct FabArgs {
    const float* q;
    float* out;
    float* scr;
    const __half* kraw;
    const __half* ksel;
    const __half* mask;
    const float* sinks;
    long long q_stride, ksel_stride, mask_stride, scr_stride;
    int nraw, n_head;
    float scale;
    int nkv[kFabMax];
    int pb[kFabMax];
};

__global__ __launch_bounds__(256) void k_da_fa_tile_b(const FabArgs a) {
    __shared__ __half2 Qs[kHPB][kD2];
    __shared__ __half Ps[kHPB][kTile];
    const int g = blockIdx.z;
    const int PB = a.pb[g];
    if ((int) blockIdx.y >= PB) return;
    const int n_kv = a.nkv[g];
    const float scale = a.scale;
    const __half* mask = a.mask + (size_t) g * a.mask_stride;
    const float* sinks = a.sinks;
    float* parts = PB == 1 ? a.out + (size_t) g * a.q_stride : a.scr + (size_t) g * a.scr_stride;
    float2* meta = reinterpret_cast<float2*>(a.scr + (size_t) g * a.scr_stride + (size_t) a.n_head * PB * kD);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, head = blockIdx.x * kHPB + w;
    const float* qh = a.q + (size_t) g * a.q_stride + (size_t) head * kD;
    for (int i0 = 0; i0 < kD; i0 += 128) {
        float tf[4];
#pragma unroll
        for (int i1 = 0; i1 < 4; ++i1) tf[i1] = qh[i0 + lane * 4 + i1];
#pragma unroll
        for (int i1 = 0; i1 < 4; ++i1) tf[i1] *= scale;
        Qs[w][i0 / 2 + lane * 2 + 0] = make_half2(tf[0], tf[1]);
        Qs[w][i0 / 2 + lane * 2 + 1] = make_half2(tf[2], tf[3]);
    }
    __syncthreads();
    const __half2* KR = reinterpret_cast<const __half2*>(a.kraw);
    const __half2* KS = reinterpret_cast<const __half2*>(a.ksel + (size_t) g * a.ksel_stride);
    float kq_max = -FLT_MAX / 2.0f, kq_sum = 0.0f;
    __half2 vkq[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) vkq[m] = make_half2(0.0f, 0.0f);
    for (int k0 = blockIdx.y * kTile; k0 < n_kv; k0 += PB * kTile) {
        // tiles never straddle nraw (nraw % 64 == 0): row r of the tile is KT[r]
        const __half2* KT = k0 < a.nraw ? KR + (size_t) k0 * kD2 : KS + (size_t) (k0 - a.nraw) * kD2;
        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const __half2* kr = KT + (size_t) (lane + 32 * j) * kD2;
            for (int p = 0; p < kD2; ++p) da_dot2(acc[j], kr[p], Qs[w][p]);
        }
        float mx = kq_max;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[j] += 1.0f * __half2float(mask[k0 + lane + 32 * j]);
            mx = fmaxf(mx, acc[j] + kKqMaxOff);
        }
        mx = da_wmax(mx);
        const float ms = expf(kq_max - mx);
        kq_max = mx;
        float add = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float val = expf(acc[j] - kq_max);
            add += val;
            Ps[w][lane + 32 * j] = __float2half(val);
        }
        kq_sum = kq_sum * ms + add;
        const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[m] *= ms2;
        __syncthreads();
        for (int k = 0; k < kTile; ++k) {
            const __half2* vr = KT + (size_t) k * kD2;
            __half2 vk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) vk[m] = vr[(m / 2) * 64 + lane * 2 + (m % 2)];
            const __half2 p2 = __half2half2(Ps[w][k]);
#pragma unroll
            for (int m = 0; m < 8; ++m) vkq[m] += vk[m] * p2;
        }
        __syncthreads();
    }
    kq_sum = da_wsum(kq_sum);
    if (sinks && blockIdx.y == 0) {
        const float sink = sinks[head];
        const float mn = fmaxf(kq_max, sink);
        const float ms = expf(kq_max - mn);
        kq_max = mn;
        const float val = expf(sink - kq_max);
        kq_sum = kq_sum * ms + val;
        const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[m] *= ms2;
    }
    const float osc = PB == 1 ? 1.0f / kq_sum : 1.0f;
    float* dst = parts + ((size_t) head * PB + blockIdx.y) * kD;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float2 t = __half22float2(vkq[m]);
        t.x *= osc;
        t.y *= osc;
        const int h2 = (m / 2) * 64 + lane * 2 + (m % 2);
        dst[2 * h2] = t.x;
        dst[2 * h2 + 1] = t.y;
    }
    if (PB > 1 && lane == 0) meta[(size_t) head * PB + blockIdx.y] = make_float2(kq_max, kq_sum);
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__)
#define DA_GFX11 1
#else
#define DA_GFX11 0
#endif
typedef _Float16 da_h16 __attribute__((ext_vector_type(16)));
typedef float da_f8 __attribute__((ext_vector_type(8)));
[[maybe_unused]] constexpr int kWT = 32, kWKS = kD + 16;   // keys per tile, staged row stride (halfs)

// WMMA batched prefill FA (default on gfx11; TALUS_DS_FA_WMMA=0 = tile; not bitwise to k_da_fa_tile_b: f32 S / P.V accumulation, f16 P).
// grid (n_head / 16, G), 256 threads; block = token g, heads 16 bx .. +16, all n_kv keys (no PB split, no combine).
// A tile of 32 K rows is staged in LDS (V = K). S: wave w = key half (w & 1) x dim quarter (w >> 1), the quarters
// summed in a fixed order; online softmax in f32 with the same -FLT_MAX / 2 start and sink handling as the tile kernel;
// P.V: wave w owns dims 64 w .. +64 (4 tiles of 16).
__global__ __launch_bounds__(256) void k_da_fa_wmma_b(const FabArgs a) {
#if DA_GFX11
    __shared__ __half Ks[kWT][kWKS];
    __shared__ float Sp[4][16][kWT];
    __shared__ float Pm[16][kWT];
    __shared__ float s_alpha[16], s_sum[16], s_max[16];
    const int g = blockIdx.y, h0 = blockIdx.x * 16;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, col = lane & 15, hf = lane >> 4;
    const int n_kv = a.nkv[g], nt = w & 1, kq = w >> 1;
    const __half* mask = a.mask + (size_t) g * a.mask_stride;
    const __half* ksel = a.ksel + (size_t) g * a.ksel_stride;
    const float* qh = a.q + (size_t) g * a.q_stride + (size_t) (h0 + col) * kD + kq * 128;
    da_h16 qa[8];
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int i = 0; i < 16; ++i) qa[st][i] = (_Float16) (qh[st * 16 + i] * a.scale);
    if (t < 16) { s_max[t] = -FLT_MAX / 2.0f; s_sum[t] = 0.0f; }
    da_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < n_kv; k0 += kWT) {
        const __half* src = k0 < a.nraw ? a.kraw + (size_t) k0 * kD : ksel + (size_t) (k0 - a.nraw) * kD;
        for (int i = t; i < kWT * (kD / 8); i += 256) {
            const int r = i / (kD / 8), c8 = i % (kD / 8);
            *reinterpret_cast<uint4*>(&Ks[r][c8 * 8]) = reinterpret_cast<const uint4*>(src + (size_t) r * kD)[c8];
        }
        __syncthreads();
        {
            da_f8 sv = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const __half* kr = &Ks[nt * 16 + col][kq * 128];
#pragma unroll
            for (int st = 0; st < 8; ++st) {
                da_h16 b;
#pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16) kr[st * 16 + i];
                sv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[st], b, sv);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) Sp[kq][2 * i + hf][nt * 16 + col] = sv[i];
        }
        __syncthreads();
        {
            const int r = t >> 4, sub = t & 15;
            float x[2], mx = -FLT_MAX / 2.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = sub * 2 + j;
                x[j] = ((Sp[0][r][c] + Sp[1][r][c]) + Sp[2][r][c]) + Sp[3][r][c] + __half2float(mask[k0 + c]);
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 16));
            const float m_old = s_max[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float e = expf(x[j] - m_new);
                Pm[r][sub * 2 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 16);
            if (sub == 0) {
                const float al = expf(m_old - m_new);
                s_alpha[r] = al;
                s_sum[r] = s_sum[r] * al + sum;
                s_max[r] = m_new;
            }
        }
        __syncthreads();
        {
            float al[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) al[i] = s_alpha[2 * i + hf];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                da_f8 tmp = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const int d = w * 64 + j * 16 + col;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    da_h16 pa, b;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        pa[i] = (_Float16) Pm[col][ks * 16 + i];
                        b[i] = (_Float16) Ks[ks * 16 + i][d];
                    }
                    tmp = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, tmp);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = acc[j][i] * al[i] + tmp[i];
            }
        }
        __syncthreads();
    }
    if (t < 16) {
        float l = s_sum[t], sc = 1.0f;
        if (a.sinks) {
            const float sink = a.sinks[h0 + t], m = s_max[t], mn = fmaxf(m, sink);
            sc = expf(m - mn);
            l = l * sc + expf(sink - mn);
        }
        s_alpha[t] = sc / l;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + hf;
        const float f = s_alpha[r];
        float* o = a.out + (size_t) g * a.q_stride + (size_t) (h0 + r) * kD + w * 64 + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j * 16] = acc[j][i] * f;
    }
#else
    (void) a;
    __builtin_trap();
#endif
}

// TALUS_DS_FA_WV (default 1 = PF; bit 2 = HG 2 opt-in): k_da_fa_wmma_b with the K tile staged once for HG
// 16-head groups per block (blockDim 256 HG; group = wave >> 3 runs k_da_fa_wmma_b's per-head statements unchanged on
// its own Sp / Pm / softmax state) and, with PF, the next tile's rows loaded into registers while this tile computes.
// Same per-head arithmetic in the same order: bitwise equal to k_da_fa_wmma_b.
// SK (TALUS_DS_FA_WV bit 4, opt-in): skip 32-key tiles whose mask is -inf on every key (the raw ring cells outside the
// token's 128-row window, the padded selected rows). Such a tile is an identity step of the online softmax (x = -inf:
// max unchanged, P = 0, alpha = expf(0) = 1, sum + 0, acc * 1 + 0), so the target is bitwise (gated by fnv).
template <int HG, bool PF, bool SK = false>
__global__ __launch_bounds__(256 * HG) void k_da_fa_wmma_v(const FabArgs a) {
#if DA_GFX11
    constexpr int NT = 256 * HG, NLD = kWT * (kD / 8) / NT;
    __shared__ __half Ks[kWT][kWKS];
    __shared__ float Sp[HG][4][16][kWT];
    __shared__ float Pm[HG][16][kWT];
    __shared__ float s_alpha[HG][16], s_sum[HG][16], s_max[HG][16];
    const int tg = threadIdx.x, gi = tg >> 8, t = tg & 255;
    const int g = blockIdx.y, h0 = (blockIdx.x * HG + gi) * 16;
    const int w = t >> 5, lane = t & 31, col = lane & 15, hf = lane >> 4;
    const int n_kv = a.nkv[g], nt = w & 1, kq = w >> 1;
    const __half* mask = a.mask + (size_t) g * a.mask_stride;
    const __half* ksel = a.ksel + (size_t) g * a.ksel_stride;
    const float* qh = a.q + (size_t) g * a.q_stride + (size_t) (h0 + col) * kD + kq * 128;
    da_h16 qa[8];
#pragma unroll
    for (int st = 0; st < 8; ++st)
#pragma unroll
        for (int i = 0; i < 16; ++i) qa[st][i] = (_Float16) (qh[st * 16 + i] * a.scale);
    if (t < 16) { s_max[gi][t] = -FLT_MAX / 2.0f; s_sum[gi][t] = 0.0f; }
    da_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto tsrc = [&](int k0) { return k0 < a.nraw ? a.kraw + (size_t) k0 * kD : ksel + (size_t) (k0 - a.nraw) * kD; };
    // the first tile at or after k with an unmasked key (wave-uniform: every wave reads the same 32 mask halves)
    auto nxt = [&](int k) {
        if constexpr (SK)
            while (k < n_kv && __all(__half_as_ushort(mask[k + lane]) == 0xFC00u)) k += kWT;
        return k;
    };
    int k0 = nxt(0);
    uint4 pre[NLD];
    if (PF && k0 < n_kv) {
        const __half* src = tsrc(k0);
#pragma unroll
        for (int l = 0; l < NLD; ++l) {
            const int i = tg + l * NT, r = i / (kD / 8), c8 = i % (kD / 8);
            pre[l] = reinterpret_cast<const uint4*>(src + (size_t) r * kD)[c8];
        }
    }
    while (k0 < n_kv) {
        const int k1 = nxt(k0 + kWT);
        if (PF) {
#pragma unroll
            for (int l = 0; l < NLD; ++l) {
                const int i = tg + l * NT, r = i / (kD / 8), c8 = i % (kD / 8);
                *reinterpret_cast<uint4*>(&Ks[r][c8 * 8]) = pre[l];
            }
        } else {
            const __half* src = tsrc(k0);
            for (int i = tg; i < kWT * (kD / 8); i += NT) {
                const int r = i / (kD / 8), c8 = i % (kD / 8);
                *reinterpret_cast<uint4*>(&Ks[r][c8 * 8]) = reinterpret_cast<const uint4*>(src + (size_t) r * kD)[c8];
            }
        }
        __syncthreads();
        if (PF && k1 < n_kv) {
            const __half* src = tsrc(k1);
#pragma unroll
            for (int l = 0; l < NLD; ++l) {
                const int i = tg + l * NT, r = i / (kD / 8), c8 = i % (kD / 8);
                pre[l] = reinterpret_cast<const uint4*>(src + (size_t) r * kD)[c8];
            }
        }
        {
            da_f8 sv = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const __half* kr = &Ks[nt * 16 + col][kq * 128];
#pragma unroll
            for (int st = 0; st < 8; ++st) {
                da_h16 b;
#pragma unroll
                for (int i = 0; i < 16; ++i) b[i] = (_Float16) kr[st * 16 + i];
                sv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[st], b, sv);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) Sp[gi][kq][2 * i + hf][nt * 16 + col] = sv[i];
        }
        __syncthreads();
        {
            const int r = t >> 4, sub = t & 15;
            float x[2], mx = -FLT_MAX / 2.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = sub * 2 + j;
                x[j] = ((Sp[gi][0][r][c] + Sp[gi][1][r][c]) + Sp[gi][2][r][c]) + Sp[gi][3][r][c] + __half2float(mask[k0 + c]);
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 16));
            const float m_old = s_max[gi][r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float e = expf(x[j] - m_new);
                Pm[gi][r][sub * 2 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 16);
            if (sub == 0) {
                const float al = expf(m_old - m_new);
                s_alpha[gi][r] = al;
                s_sum[gi][r] = s_sum[gi][r] * al + sum;
                s_max[gi][r] = m_new;
            }
        }
        __syncthreads();
        {
            float al[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) al[i] = s_alpha[gi][2 * i + hf];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                da_f8 tmp = da_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const int d = w * 64 + j * 16 + col;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    da_h16 pa, b;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        pa[i] = (_Float16) Pm[gi][col][ks * 16 + i];
                        b[i] = (_Float16) Ks[ks * 16 + i][d];
                    }
                    tmp = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, b, tmp);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = acc[j][i] * al[i] + tmp[i];
            }
        }
        __syncthreads();
        k0 = k1;
    }
    if (t < 16) {
        float l = s_sum[gi][t], sc = 1.0f;
        if (a.sinks) {
            const float sink = a.sinks[h0 + t], m = s_max[gi][t], mn = fmaxf(m, sink);
            sc = expf(m - mn);
            l = l * sc + expf(sink - mn);
        }
        s_alpha[gi][t] = sc / l;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = 2 * i + hf;
        const float f = s_alpha[gi][r];
        float* o = a.out + (size_t) g * a.q_stride + (size_t) (h0 + r) * kD + w * 64 + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j * 16] = acc[j][i] * f;
    }
#else
    (void) a;
    __builtin_trap();
#endif
}

// grid (n_head, G), 512 threads: k_da_fa_combine per token with pb > 1
__global__ __launch_bounds__(512) void k_da_fa_combine_b(const FabArgs a) {
    const int g = blockIdx.y, PB = a.pb[g];
    if (PB == 1) return;
    const int head = blockIdx.x, tid = threadIdx.x;
    const float* scr = a.scr + (size_t) g * a.scr_stride;
    const float* P = scr + (size_t) head * PB * kD;
    const float2* M = reinterpret_cast<const float2*>(scr + (size_t) a.n_head * PB * kD) + (size_t) head * PB;
    float kqmax = M[0].x;
    for (int l = 1; l < PB; ++l) kqmax = fmaxf(kqmax, M[l].x);
    float num = 0.0f, den = 0.0f;
    for (int l = 0; l < PB; ++l) {
        const float s = expf(M[l].x - kqmax);
        num += s * P[(size_t) l * kD + tid];
        den += s * M[l].y;
    }
    a.out[(size_t) g * a.q_stride + (size_t) head * kD + tid] = num / den;
}

// lightning indexer of one token: 8 waves x 8 keys per block, key row loaded as float4 per lane (128 dims), heads in 4
// passes staged through shared memory; per head and key qk = chain of 4 mads per lane, wave xor sum, relu, * w (+ score)
template <int NHEAD>
__device__ __forceinline__ void da_lidx_body(const float* __restrict__ q, const __half* __restrict__ K, int ks,
                                             const float* __restrict__ w, float wscale, const __half* __restrict__ M,
                                             float* __restrict__ dst, int n_kv, int bx) {
    constexpr int KPW = 8, NW = 8, KPB = KPW * NW, NI = NHEAD / 4;
    const int lane = threadIdx.x, wv = threadIdx.y, tid = wv * 32 + lane;
    const int kv0b = bx * KPB, kv0 = kv0b + wv * KPW;
    float4 kr[KPW];
#pragma unroll
    for (int k = 0; k < KPW; ++k) {
        const int i = kv0 + k;
        if (i < n_kv) {
            const __half2* p = reinterpret_cast<const __half2*>(K + (size_t) i * ks) + lane * 2;
            const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
            kr[k] = make_float4(a.x, a.y, b.x, b.y);
        } else {
            kr[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    float sc[KPW] = {0.0f};
    __shared__ float wsh[NI];
    __shared__ float4 qsh[NI][32];
    for (int h0 = 0; h0 < NHEAD; h0 += NI) {
        if (tid < NI) wsh[tid] = w[h0 + tid] * wscale;
        for (int iq = tid; iq < NI * 32; iq += 256) qsh[iq / 32][iq % 32] = reinterpret_cast<const float4*>(q + (size_t) (h0 + iq / 32) * 128)[iq % 32];
        __syncthreads();
        for (int hi = 0; hi < NI; ++hi) {
            const float wvl = wsh[hi];
            const float4 qv = qsh[hi][lane];
            float qk[KPW] = {0.0f};
#pragma unroll
            for (int k = 0; k < KPW; ++k) {
                qk[k] += qv.x * kr[k].x;
                qk[k] += qv.y * kr[k].y;
                qk[k] += qv.z * kr[k].z;
                qk[k] += qv.w * kr[k].w;
            }
#pragma unroll
            for (int k = 0; k < KPW; ++k) {
                float sm = da_wsum(qk[k]);
                if (lane == 0) {
                    sm = sm > 0.0f ? sm : 0.0f;
                    sc[k] += sm * wvl;
                }
            }
        }
        __syncthreads();
    }
    __shared__ float dsh[KPB];
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < KPW; ++k) dsh[wv * KPW + k] = sc[k];
    }
    __syncthreads();
    if (tid < KPB) {
        const int i = kv0b + tid;
        if (i < n_kv) dst[i] = dsh[tid] + __half2float(M[i]);
    }
}

template <int NHEAD>
__global__ __launch_bounds__(256) void k_da_lidx(const float* __restrict__ q, const __half* __restrict__ K, int ks,
                                                 const float* __restrict__ w, float wscale, const __half* __restrict__ M,
                                                 float* __restrict__ dst, int n_kv) {
    da_lidx_body<NHEAD>(q, K, ks, w, wscale, M, dst, n_kv, blockIdx.x);
}

// G tokens' indexer scores in one launch, grid (blocks of the largest n_kv, G): token g = k_da_lidx on its own q / w /
// mask / dst rows and n_kv (0: skipped); the body is the same function, so bitwise the per-token launches
constexpr int kAgbMax = 64;
struct LidxArgs {
    const float* q;
    const __half* K;
    const float* w;
    const __half* M;
    float* dst;
    long long q_stride, w_stride, dst_stride;
    int ks;
    float wscale;
    int nkv[kAgbMax];
    int moff[kAgbMax];
};
template <int NHEAD>
__global__ __launch_bounds__(256) void k_da_lidx_b(const LidxArgs a) {
    const int g = blockIdx.y, n_kv = a.nkv[g];
    if ((int) blockIdx.x * 64 >= n_kv) return;
    da_lidx_body<NHEAD>(a.q + (size_t) g * a.q_stride, a.K, a.ks, a.w + (size_t) g * a.w_stride, a.wscale,
                        a.M + a.moff[g], a.dst + (size_t) g * a.dst_stride, n_kv, blockIdx.x);
}

// k_da_lidx_t (default; TALUS_DS_LIDX_T=0 off): k_da_lidx_b with one key per thread instead of one key per wave. The thread keeps the key row in
// registers, forms the 32 per-lane partials of da_lidx_body (same 4-mad chains on the same dims) and adds them in the
// xor-butterfly's tree (lane 0's: +16, +8, +4, +2, +1), so every score is bitwise the wave version's, without the 5
// shuffle steps per head and key. q / w are read at block-uniform addresses (scalar loads); TG tokens share the row.
template <int NHEAD, int TG>
__global__ __launch_bounds__(256) void k_da_lidx_t(const LidxArgs a) {
    const int i = blockIdx.x * 256 + threadIdx.x, gb = blockIdx.y * TG;
    int mx = 0;
#pragma unroll
    for (int t = 0; t < TG; ++t) mx = a.nkv[gb + t] > mx ? a.nkv[gb + t] : mx;
    if ((int) blockIdx.x * 256 >= mx || i >= mx) return;
    float4 kr[32];
    const __half2* kp = reinterpret_cast<const __half2*>(a.K + (size_t) i * a.ks);
#pragma unroll
    for (int l = 0; l < 32; ++l) {
        const float2 x = __half22float2(kp[l * 2]), y = __half22float2(kp[l * 2 + 1]);
        kr[l] = make_float4(x.x, x.y, y.x, y.y);
    }
    for (int t = 0; t < TG; ++t) {
        const int g = gb + t;
        if (i >= a.nkv[g]) continue;
        const float* q = a.q + (size_t) g * a.q_stride;
        const float* w = a.w + (size_t) g * a.w_stride;
        float sc = 0.0f;
        for (int h = 0; h < NHEAD; ++h) {
            const float wvl = w[h] * a.wscale;
            const float4* qh = reinterpret_cast<const float4*>(q + (size_t) h * 128);
            float p[16];
#pragma unroll
            for (int l = 0; l < 16; ++l) {
                const float4 qa = qh[l], qb = qh[l + 16];
                float u = 0.0f, v = 0.0f;
                u += qa.x * kr[l].x;
                u += qa.y * kr[l].y;
                u += qa.z * kr[l].z;
                u += qa.w * kr[l].w;
                v += qb.x * kr[l + 16].x;
                v += qb.y * kr[l + 16].y;
                v += qb.z * kr[l + 16].z;
                v += qb.w * kr[l + 16].w;
                p[l] = u + v;
            }
#pragma unroll
            for (int l = 0; l < 8; ++l) p[l] = p[l] + p[l + 8];
#pragma unroll
            for (int l = 0; l < 4; ++l) p[l] = p[l] + p[l + 4];
#pragma unroll
            for (int l = 0; l < 2; ++l) p[l] = p[l] + p[l + 2];
            float sm = p[0] + p[1];
            sm = sm > 0.0f ? sm : 0.0f;
            sc += sm * wvl;
        }
        a.dst[(size_t) g * a.dst_stride + i] = sc + __half2float(a.M[a.moff[g] + i]);
    }
}

// top-k of s [n] as a set (rank by value, ties to the lower index), written as ascending ids; one block of 1024
__global__ __launch_bounds__(1024) void k_da_topk_sorted(const float* __restrict__ s, int n, int k, int* __restrict__ ids) {
    extern __shared__ float tsh[];
    int* cnt = reinterpret_cast<int*>(tsh + n);
    const int tid = threadIdx.x, C = (n + 1023) / 1024;
    for (int i = tid; i < n; i += 1024) tsh[i] = s[i];
    __syncthreads();
    const int b = tid * C, e = min(n, b + C);
    uint64_t sel = 0;   // C <= 64
    int c = 0;
    for (int i = b; i < e; ++i) {
        const float v = tsh[i];
        int r = 0;
        for (int j = 0; j < n && r < k; ++j) {
            const float u = tsh[j];
            r += (u > v) || (u == v && j < i);
        }
        if (r < k) { sel |= uint64_t(1) << (i - b); ++c; }
    }
    cnt[tid] = c;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int t = 0; t < 1024; ++t) { const int x = cnt[t]; cnt[t] = a; a += x; }
    }
    __syncthreads();
    int o = cnt[tid];
    for (int i = b; i < e; ++i)
        if (sel >> (i - b) & 1) ids[o++] = i;
}

// K rows [k][512] f16 from the compressed cache rows C [.][cs] at ids, mask [k] = 0 / -inf (id < n_vis)
// zm (default; TALUS_DS_GATHER_ZM=0 = old): masked rows (id >= n_vis) are written as zeros instead of their current C
// contents, which depend on gather vs comp_step order. The tile FA ignores them; the WMMA FA did not.
__global__ __launch_bounds__(64) void k_da_gather_sel(const __half* __restrict__ C, int cs, const int* __restrict__ ids,
                                                      int n_vis, __half* __restrict__ Kd, __half* __restrict__ Md, int zm) {
    const int i = blockIdx.x, id = ids[i];
    reinterpret_cast<uint4*>(Kd + (size_t) i * 512)[threadIdx.x] =
        zm && id >= n_vis ? make_uint4(0, 0, 0, 0) : reinterpret_cast<const uint4*>(C + (size_t) id * cs)[threadIdx.x];
    if (threadIdx.x == 0) Md[i] = __ushort_as_half(id < n_vis ? 0x0000 : 0xFC00);
}

// k_da_gather_sel for G tokens, grid (largest k, G): token g's ids / Kd / Md rows at its strides, its k and n_vis
struct GatherArgs {
    const __half* C;
    const int* ids;
    __half* Kd;
    __half* Md;
    long long ids_stride, kd_stride, md_stride;
    int cs, zm;
    int k[kAgbMax];
    int nv[kAgbMax];
};
__global__ __launch_bounds__(64) void k_da_gather_sel_b(const GatherArgs a) {
    const int g = blockIdx.y, i = blockIdx.x;
    if (i >= a.k[g]) return;
    const int id = a.ids[(size_t) g * a.ids_stride + i];
    __half* Kd = a.Kd + (size_t) g * a.kd_stride;
    reinterpret_cast<uint4*>(Kd + (size_t) i * 512)[threadIdx.x] =
        a.zm && id >= a.nv[g] ? make_uint4(0, 0, 0, 0) : reinterpret_cast<const uint4*>(a.C + (size_t) id * a.cs)[threadIdx.x];
    if (threadIdx.x == 0) a.Md[(size_t) g * a.md_stride + i] = __ushort_as_half(id < a.nv[g] ? 0x0000 : 0xFC00);
}

}  // namespace

// y [rows][n] = rms_norm(x) * w (n in {512, 1280, 5120} or any n % 4 == 0, n / 4 <= 4096)
extern "C" int talus_ds_rms_mul(const float* x, const float* w, float* y, int rows, int n, float eps, void* stream) {
    if (rows <= 0 || n % 4 != 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n4 = n / 4;
    if (n4 <= 32) k_da_rms_mul<32, 1><<<rows, 32, 0, s>>>(x, w, y, n, eps);
    else if (n4 <= 128) k_da_rms_mul<128, 1><<<rows, 128, 0, s>>>(x, w, y, n, eps);
    else if (n4 <= 256) k_da_rms_mul<256, 1><<<rows, 256, 0, s>>>(x, w, y, n, eps);
    else if (n4 <= 512) k_da_rms_mul<512, 1><<<rows, 512, 0, s>>>(x, w, y, n, eps);
    else if (n4 <= 1024) k_da_rms_mul<1024, 1><<<rows, 1024, 0, s>>>(x, w, y, n, eps);
    else if (n4 <= 4096) k_da_rms_mul<1024, 4><<<rows, 1024, 0, s>>>(x, w, y, n, eps);
    else return -1;
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// rope NORM (raw layers: freq_scale 1, ext_factor 0) of rows x [rows][ne0] at position pos; fwd 0 = rope_back.
// theta_scale = powf(base, -2.0f / n_dims) computed by the caller (host powf, as the reference does).
extern "C" int talus_ds_rope(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos, float theta_scale,
                             float mscale, int fwd, void* stream) {
    if (ne0 % 2 || rows <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n = ne0 / 2 * rows, g = (n + 255) / 256;
    if (fwd) k_da_rope<true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rows, 0, theta_scale, mscale);
    else k_da_rope<false><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rows, 0, theta_scale, mscale);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// rope NORM with YaRN (compressed layers). theta_scale = powf(base, -2.0f / n_dims), corr = ggml_rope_yarn_corr_dims,
// attn_factor = llama.cpp dsv4_rope_attn_factor, all computed by the caller on the host as the reference does.
extern "C" int talus_ds_rope_yarn(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos,
                                  float theta_scale, float freq_scale, float ext_factor, float attn_factor, float corr0,
                                  float corr1, int fwd, void* stream) {
    if (ne0 % 2 || rows <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n = ne0 / 2 * rows, g = (n + 255) / 256;
    if (fwd)
        k_da_rope_yarn<true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rows, 0, theta_scale, freq_scale,
                                               ext_factor, attn_factor, corr0, corr1);
    else
        k_da_rope_yarn<false><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rows, 0, theta_scale, freq_scale,
                                                ext_factor, attn_factor, corr0, corr1);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_rope over rows where row r is at position pos + (r / rpp) pstep (bitwise the per-position calls; x == y ok)
extern "C" int talus_ds_rope_b(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos, int rpp,
                               int pstep, float theta_scale, float mscale, int fwd, void* stream) {
    if (ne0 % 2 || rows <= 0 || rpp <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n = ne0 / 2 * rows, g = (n + 255) / 256;
    if (fwd) k_da_rope<true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, mscale);
    else k_da_rope<false><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, mscale);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_rope_yarn with per-row positions as talus_ds_rope_b
extern "C" int talus_ds_rope_yarn_b(const float* x, float* y, int ne0, int rows, int n_dims, int n_offs, int pos, int rpp,
                                    int pstep, float theta_scale, float freq_scale, float ext_factor, float attn_factor,
                                    float corr0, float corr1, int fwd, void* stream) {
    if (ne0 % 2 || rows <= 0 || rpp <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n = ne0 / 2 * rows, g = (n + 255) / 256;
    if (fwd)
        k_da_rope_yarn<true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, freq_scale,
                                               ext_factor, attn_factor, corr0, corr1);
    else
        k_da_rope_yarn<false><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale, freq_scale,
                                                ext_factor, attn_factor, corr0, corr1);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// TALUS_DS_PF_ROPE_H: the inverse ropes of the batched attention output (fwd 0) that also write y in FP16 to yh
// [rows][ne0] (bitwise the later tk_ds_f2h_rows of y), so the grouped output projection skips that conversion.
// yarn 0: talus_ds_rope_b (theta_scale, attn_factor = mscale); 1: talus_ds_rope_yarn_b.
extern "C" int talus_ds_rope_bwd_h(const float* x, float* y, void* yh, int ne0, int rows, int n_dims, int n_offs, int pos,
                                   int rpp, int pstep, int yarn, float theta_scale, float freq_scale, float ext_factor,
                                   float attn_factor, float corr0, float corr1, void* stream) {
    if (ne0 % 2 || rows <= 0 || rpp <= 0 || yh == nullptr) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const int n = ne0 / 2 * rows, g = (n + 255) / 256;
    auto* h = static_cast<__half*>(yh);
    if (yarn)
        k_da_rope_yarn<false, true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale,
                                                      freq_scale, ext_factor, attn_factor, corr0, corr1, h);
    else
        k_da_rope<false, true><<<g, 256, 0, s>>>(x, y, ne0, rows, n_dims, n_offs, pos, rpp, pstep, theta_scale,
                                                 attn_factor, h);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// y [nrows] = W (BF16 [nrows][ncols]) x (f32 [ncols]); block size as ggml's mmvf launcher (wave 32, max 256: the
// smallest block of the fewest iterations over ncols / 2)
extern "C" int talus_ds_bf16_mv(const void* w, const float* x, float* y, int ncols, int nrows, void* stream) {
    if (ncols % 2 || nrows <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    int best = 32, nbest = (ncols + 63) / 64;
    for (int bs = 64; bs <= 256; bs += 32) {
        const int ni = (ncols + 2 * bs - 1) / (2 * bs);
        if (ni < nbest) { nbest = ni; best = bs; }
    }
    const auto* W = static_cast<const uint32_t*>(w);
    const int c2 = ncols / 2;
    switch (best) {
        case 32: k_da_bf16_mv<32><<<nrows, 32, 0, s>>>(W, x, y, c2); break;
        case 64: k_da_bf16_mv<64><<<nrows, 64, 0, s>>>(W, x, y, c2); break;
        case 96: k_da_bf16_mv<96><<<nrows, 96, 0, s>>>(W, x, y, c2); break;
        case 128: k_da_bf16_mv<128><<<nrows, 128, 0, s>>>(W, x, y, c2); break;
        case 160: k_da_bf16_mv<160><<<nrows, 160, 0, s>>>(W, x, y, c2); break;
        case 192: k_da_bf16_mv<192><<<nrows, 192, 0, s>>>(W, x, y, c2); break;
        case 224: k_da_bf16_mv<224><<<nrows, 224, 0, s>>>(W, x, y, c2); break;
        default: k_da_bf16_mv<256><<<nrows, 256, 0, s>>>(W, x, y, c2); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_bf16_mv over ntok vectors: x [ntok][ldx], y [ntok][ldy] (ldx even); bitwise the per-vector results.
extern "C" int talus_ds_bf16_mm(const void* w, const float* x, long long ldx, float* y, long long ldy, int ncols,
                                int nrows, int ntok, void* stream) {
    if (ncols % 2 || ldx % 2 || nrows <= 0 || ntok <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    int best = 32, nbest = (ncols + 63) / 64;
    for (int bs = 64; bs <= 256; bs += 32) {
        const int ni = (ncols + 2 * bs - 1) / (2 * bs);
        if (ni < nbest) { nbest = ni; best = bs; }
    }
    constexpr int NB = 8;
    const auto* W = static_cast<const uint32_t*>(w);
    const int c2 = ncols / 2;
    const dim3 g(nrows, (ntok + NB - 1) / NB);
    switch (best) {
        case 32: k_da_bf16_mm<32, NB><<<g, 32, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 64: k_da_bf16_mm<64, NB><<<g, 64, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 96: k_da_bf16_mm<96, NB><<<g, 96, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 128: k_da_bf16_mm<128, NB><<<g, 128, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 160: k_da_bf16_mm<160, NB><<<g, 160, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 192: k_da_bf16_mm<192, NB><<<g, 192, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        case 224: k_da_bf16_mm<224, NB><<<g, 224, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
        default: k_da_bf16_mm<256, NB><<<g, 256, 0, s>>>(W, x, y, c2, ntok, ldx, ldy); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// compressor pool of one block: out [n] = sum_r v[r] * softmax_r(s[r]) per dim (s null: scores 0), source row r at
// v + r * rs (rs 0: one row read ratio times, llama.cpp's dummy block), ratio <= 1024
extern "C" int talus_ds_comp_pool(const float* v, const float* sc, float* out, int n, int ratio, int rs, void* stream) {
    if (ratio < 1 || ratio > 1024 || n <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    int nth = 32;
    while (nth < ratio) nth *= 2;
    switch (nth) {
        case 32: k_da_comp_pool<32><<<n, 32, 0, s>>>(v, sc, out, n, ratio, rs); break;
        case 64: k_da_comp_pool<64><<<n, 64, 0, s>>>(v, sc, out, n, ratio, rs); break;
        case 128: k_da_comp_pool<128><<<n, 128, 0, s>>>(v, sc, out, n, ratio, rs); break;
        case 256: k_da_comp_pool<256><<<n, 256, 0, s>>>(v, sc, out, n, ratio, rs); break;
        case 512: k_da_comp_pool<512><<<n, 512, 0, s>>>(v, sc, out, n, ratio, rs); break;
        default: k_da_comp_pool<1024><<<n, 1024, 0, s>>>(v, sc, out, n, ratio, rs); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// talus_ds_comp_pool of nb blocks (TALUS_DS_PF_COMPB): block j reads v / sc at + j * bs and writes out + j * ldo
// (per block bitwise the single-block launch).
extern "C" int talus_ds_comp_pool_b(const float* v, const float* sc, float* out, int n, int ratio, int rs, int nb, long bs,
                                    int ldo, void* stream) {
    if (ratio < 1 || ratio > 1024 || n <= 0 || nb <= 0) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 g(n, nb);
    const size_t b = (size_t) bs;
    int nth = 32;
    while (nth < ratio) nth *= 2;
    switch (nth) {
        case 32: k_da_comp_pool<32><<<g, 32, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
        case 64: k_da_comp_pool<64><<<g, 64, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
        case 128: k_da_comp_pool<128><<<g, 128, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
        case 256: k_da_comp_pool<256><<<g, 256, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
        case 512: k_da_comp_pool<512><<<g, 512, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
        default: k_da_comp_pool<1024><<<g, 1024, 0, s>>>(v, sc, out, n, ratio, rs, b, ldo); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

__global__ void k_da_f2h_2d(const float* __restrict__ x, int ldx, __half* __restrict__ y, int ldy, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x += (size_t) blockIdx.y * ldx;
    y += (size_t) blockIdx.y * ldy;
    if (i < n / 2) reinterpret_cast<__half2*>(y)[i] = make_half2(x[2 * i], x[2 * i + 1]);
}

// talus_ds_f32_to_f16 of rows rows of n (x at stride ldx floats, y at stride ldy halves; n, ldy even).
extern "C" int talus_ds_f2h_2d(const float* x, int ldx, void* y, int ldy, int rows, int n, void* stream) {
    if (n % 2 || ldy % 2 || rows <= 0) return -1;
    k_da_f2h_2d<<<dim3((n / 2 + 255) / 256, rows), 256, 0, static_cast<hipStream_t>(stream)>>>(x, ldx, static_cast<__half*>(y),
                                                                                             ldy, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int talus_ds_f32_to_f16(const float* x, void* y, int n, void* stream) {
    if (n % 2) return -1;
    k_da_f2h<<<(n / 2 + 255) / 256, 256, 0, static_cast<hipStream_t>(stream)>>>(x, static_cast<__half*>(y), n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// decode attention of one token: q [n_head][512] f32, kc [n_kv][512] f16 (n_kv % 64 == 0), mask [n_kv] f16 (0 / -inf),
// sinks [n_head] (optional), out [n_head][512]. pb parallel blocks (>= 1); scratch >= n_head * pb * (512 + 2) floats.
extern "C" int talus_ds_fa_decode(const float* q, const void* kc, const void* mask, const float* sinks, float* out, int n_head,
                                  int n_kv, float scale, int pb, float* scratch, void* stream) {
    if (n_head % kHPB || n_kv % kTile || pb < 1) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const auto* K = static_cast<const __half*>(kc);
    const auto* M = static_cast<const __half*>(mask);
    if (pb == 1) {
        k_da_fa_tile<<<dim3(n_head / kHPB, 1), 256, 0, s>>>(q, K, M, sinks, out, nullptr, n_kv, scale);
    } else {
        float* parts = scratch;
        float2* meta = reinterpret_cast<float2*>(scratch + (size_t) n_head * pb * kD);
        k_da_fa_tile<<<dim3(n_head / kHPB, pb), 256, 0, s>>>(q, K, M, sinks, parts, meta, n_kv, scale);
        k_da_fa_combine<<<n_head, kD, 0, s>>>(parts, meta, out, pb);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// batched prefill attention of g tokens (see k_da_fa_tile_b): token i: q / out at + i q_stride floats, raw K rows
// kraw [nraw][512] (shared), own K rows ksel + i ksel_stride halfs, mask + i mask_stride halfs, nkv[i] (% 64 == 0,
// >= nraw), pb[i] >= 1; scratch + i scr_stride floats (>= n_head pb[i] (512 + 2)). nkv / pb are host arrays.
extern "C" int talus_ds_fa_batch(const float* q, float* out, long long q_stride, const void* kraw, int nraw,
                                 const void* ksel, long long ksel_stride, const void* mask, long long mask_stride,
                                 const float* sinks, int n_head, float scale, const int* nkv, const int* pb, int g,
                                 float* scratch, long long scr_stride, void* stream) {
    if (g < 1 || g > kFabMax || n_head % kHPB || nraw % kTile) return -1;
    FabArgs a;
    a.q = q;
    a.out = out;
    a.scr = scratch;
    a.kraw = static_cast<const __half*>(kraw);
    a.ksel = static_cast<const __half*>(ksel);
    a.mask = static_cast<const __half*>(mask);
    a.sinks = sinks;
    a.q_stride = q_stride;
    a.ksel_stride = ksel_stride;
    a.mask_stride = mask_stride;
    a.scr_stride = scr_stride;
    a.nraw = nraw;
    a.n_head = n_head;
    a.scale = scale;
    int pbmax = 1;
    bool comb = false;
    for (int i = 0; i < kFabMax; ++i) {
        a.nkv[i] = i < g ? nkv[i] : 0;
        a.pb[i] = i < g ? pb[i] : 1;
        if (i < g) {
            if (nkv[i] % kTile || nkv[i] < nraw || pb[i] < 1) return -1;
            pbmax = pb[i] > pbmax ? pb[i] : pbmax;
            comb |= pb[i] > 1;
        }
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    // default on (after the bitwise gates); TALUS_DS_FA_WMMA=0 restores the tile kernel, the bitwise
    // reference. Only gfx11 has the WMMA body (others trap), so other devices keep the tile kernel.
    static const bool wmma = [] {
        const char* e = getenv("TALUS_DS_FA_WMMA");
        if (e && e[0] == '0') return false;
        int dev = 0;
        hipDeviceProp_t p;
        const bool gfx11 = hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&p, dev) == hipSuccess &&
                           strncmp(p.gcnArchName, "gfx11", 5) == 0;
        (void) hipGetLastError();
        return gfx11;
    }();
    // TALUS_DS_FA_WV=v: bit 1 register prefetch of the next K tile, bit 2 32 heads per block. Default 1 (prefetch,
    // bitwise equal to k_da_fa_wmma_b); 0 = k_da_fa_wmma_b (kill switch);
    // 2 / 3 stay opt-in (no gain). Bit 4: skip fully masked key tiles, default 5 = prefetch + skip (bitwise,
    // faster FA); 1 = prefetch without the skip (kill switch for the skip).
    static const int wv = [] {
        const char* e = getenv("TALUS_DS_FA_WV");
        const int v = e ? atoi(e) & 7 : 5;
        return v == 4 ? 5 : v;
    }();
    if (wmma && wv && n_head % (wv & 2 ? 32 : 16) == 0) {
        switch (wv) {
        case 1: k_da_fa_wmma_v<1, true><<<dim3(n_head / 16, g), 256, 0, s>>>(a); break;
        case 2: k_da_fa_wmma_v<2, false><<<dim3(n_head / 32, g), 512, 0, s>>>(a); break;
        case 3: k_da_fa_wmma_v<2, true><<<dim3(n_head / 32, g), 512, 0, s>>>(a); break;
        case 5: k_da_fa_wmma_v<1, true, true><<<dim3(n_head / 16, g), 256, 0, s>>>(a); break;
        case 6: k_da_fa_wmma_v<2, false, true><<<dim3(n_head / 32, g), 512, 0, s>>>(a); break;
        default: k_da_fa_wmma_v<2, true, true><<<dim3(n_head / 32, g), 512, 0, s>>>(a); break;
        }
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    if (wmma && n_head % 16 == 0) {
        k_da_fa_wmma_b<<<dim3(n_head / 16, g), 256, 0, s>>>(a);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    k_da_fa_tile_b<<<dim3(n_head / kHPB, pbmax, g), 256, 0, s>>>(a);
    if (comb) k_da_fa_combine_b<<<dim3(n_head, g), kD, 0, s>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// lightning indexer scores of one token: q [n_head][128] f32 (roped), K f16 rows of 128 at row stride ks (halfs),
// w [n_head] f32 (times wscale, llama.cpp's ggml_scale of the projection), mask [n_kv] f16; dst [n_kv] = score + mask
extern "C" int talus_ds_lidx(const float* q, const void* K, int ks, const float* w, float wscale, const void* mask, float* dst,
                             int n_head, int n_kv, void* stream) {
    if (n_kv <= 0 || ks % 4) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 g((n_kv + 63) / 64), b(32, 8);
    const auto* Kh = static_cast<const __half*>(K);
    const auto* Mh = static_cast<const __half*>(mask);
    if (n_head == 32) k_da_lidx<32><<<g, b, 0, s>>>(q, Kh, ks, w, wscale, Mh, dst, n_kv);
    else if (n_head == 64) k_da_lidx<64><<<g, b, 0, s>>>(q, Kh, ks, w, wscale, Mh, dst, n_kv);
    else return -1;
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// order-preserving key of a non-NaN float (-0 as +0: the comparisons of k_da_topk_sorted treat them as equal)
__device__ __forceinline__ uint32_t da_key(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// the same set and order as k_da_topk_sorted for any n: 4 radix passes find the k-th largest key T (the prefix walks
// from the top bin), then the ids with key > T and the first (k - #{> T}) ids with key == T in index order are
// compacted ascending; s stays in global memory (L2), one block of 1024
__device__ __forceinline__ void da_topk_radix_body(const float* __restrict__ s, int n, int k, int* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int ce[1024], cs[1024];
    __shared__ uint32_t s_prefix, s_mask;
    __shared__ int s_k;
    const int tid = threadIdx.x;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_k = k; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint32_t pre = s_prefix, msk = s_mask;
        for (int i = tid; i < n; i += 1024) {
            const uint32_t key = da_key(s[i]);
            if ((key & msk) == pre) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int kk = s_k, b = 255;
            for (; b > 0; --b) {
                if (hist[b] >= kk) break;
                kk -= hist[b];
            }
            s_k = kk;
            s_prefix = pre | ((uint32_t) b << shift);
            s_mask = msk | (255u << shift);
        }
        __syncthreads();
    }
    const uint32_t T = s_prefix;
    const int keq = s_k;   // how many ids with key == T to take (lowest first)
    const int C = (n + 1023) / 1024, b = tid * C, e = min(n, b + C);
    int ng = 0, ne = 0;
    for (int i = b; i < e; ++i) {
        const uint32_t key = da_key(s[i]);
        ng += key > T;
        ne += key == T;
    }
    ce[tid] = ne;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int t = 0; t < 1024; ++t) { const int x = ce[t]; ce[t] = a; a += x; }
    }
    __syncthreads();
    const int eb = ce[tid];
    const int take = min(max(keq - eb, 0), ne);
    cs[tid] = ng + take;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int t = 0; t < 1024; ++t) { const int x = cs[t]; cs[t] = a; a += x; }
    }
    __syncthreads();
    int o = cs[tid], q = eb;
    for (int i = b; i < e; ++i) {
        const uint32_t key = da_key(s[i]);
        if (key > T) ids[o++] = i;
        else if (key == T) {
            if (q < keq) ids[o++] = i;
            ++q;
        }
    }
}

__global__ __launch_bounds__(1024) void k_da_topk_radix(const float* __restrict__ s, int n, int k, int* __restrict__ ids) {
    da_topk_radix_body(s, n, k, ids);
}

__global__ void k_da_iota(int* __restrict__ ids, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = i;
}

// talus_ds_topk_sorted for G tokens, one block of 1024 each: n == k -> 0..n-1, else the radix select (n 0: skipped)
struct TopkArgs {
    const float* s;
    int* ids;
    long long s_stride, ids_stride;
    int n[kAgbMax];
    int k[kAgbMax];
};
__global__ __launch_bounds__(1024) void k_da_topk_b(const TopkArgs a) {
    const int g = blockIdx.x, n = a.n[g], k = a.k[g];
    if (n <= 0) return;
    int* ids = a.ids + (size_t) g * a.ids_stride;
    if (k == n) {
        for (int i = threadIdx.x; i < n; i += 1024) ids[i] = i;
        return;
    }
    da_topk_radix_body(a.s + (size_t) g * a.s_stride, n, k, ids);
}

// ids [k] = the k largest of s [n] (ties to the lower index) in ascending id order, k <= n. k == n selects all:
// ids = 0..n-1 (what the rank kernel writes). Otherwise the radix select (same set, same order as the rank kernel,
// which is O(n^2 / 1024) per call: 125 us vs 30 us average over an 8K prefill). TALUS_DS_TOPK_RANK=1: the rank
// kernel for every n <= 2048 (the M3-verified decode path, kept as the A/B reference).
extern "C" int talus_ds_topk_sorted(const float* sc, int n, int k, int* ids, void* stream) {
    if (n <= 0 || k <= 0 || k > n) return -1;
    static const bool rank = [] {
        const char* e = getenv("TALUS_DS_TOPK_RANK");
        return e && e[0] == '1';
    }();
    const hipStream_t s = static_cast<hipStream_t>(stream);
    if (rank && n <= 2048) k_da_topk_sorted<<<1, 1024, (size_t) n * 4 + 1024 * 4, s>>>(sc, n, k, ids);
    else if (k == n) k_da_iota<<<(n + 255) / 256, 256, 0, s>>>(ids, n);
    else k_da_topk_radix<<<1, 1024, 0, s>>>(sc, n, k, ids);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// test hook: the one-pass rank kernel for n <= 15360 (the reference the radix select is checked against)
extern "C" int talus_ds_topk_rank(const float* sc, int n, int k, int* ids, void* stream) {
    if (n <= 0 || k <= 0 || k > n || n > 15360) return -1;
    k_da_topk_sorted<<<1, 1024, (size_t) n * 4 + 1024 * 4, static_cast<hipStream_t>(stream)>>>(sc, n, k, ids);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// test hook: the radix select for any n (checked against talus_ds_topk_rank for n <= 15360)
extern "C" int talus_ds_topk_radix(const float* sc, int n, int k, int* ids, void* stream) {
    if (n <= 0 || k <= 0 || k > n) return -1;
    k_da_topk_radix<<<1, 1024, 0, static_cast<hipStream_t>(stream)>>>(sc, n, k, ids);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

static bool da_topk_rank_env() {
    static const bool rank = [] {
        const char* e = getenv("TALUS_DS_TOPK_RANK");
        return e && e[0] == '1';
    }();
    return rank;
}

// talus_ds_lidx_b runs k_da_lidx_t (bitwise the same scores) by default: it matched every reference on both test hosts,
// with faster long prefill. TALUS_DS_LIDX_T=0 is the kill switch (back to k_da_lidx_b).
static int& lidx_t_mode() {
    static int m = [] {
        const char* e = getenv("TALUS_DS_LIDX_T");
        return e && e[0] == '0' ? 0 : 1;
    }();
    return m;
}
static bool lidx_t() { return lidx_t_mode() != 0; }

// TALUS_DS_LIDX_TG (4 / 8 / 16 / 32, default 8): tokens per k_da_lidx_t block (each K row is loaded once per TG tokens);
// every token's score is computed the same way, so all values are bitwise.
static int lidx_tg() {
    static const int tg = [] {
        const char* e = getenv("TALUS_DS_LIDX_TG");
        const int v = e ? atoi(e) : 8;
        return v == 4 || v == 16 || v == 32 ? v : 8;
    }();
    return tg;
}
template <int TG>
static void lidx_t_launch(const LidxArgs& a, int mx, int g, int n_head, hipStream_t s) {
    const dim3 grid((mx + 255) / 256, (g + TG - 1) / TG);
    if (n_head == 32) k_da_lidx_t<32, TG><<<grid, 256, 0, s>>>(a);
    else k_da_lidx_t<64, TG><<<grid, 256, 0, s>>>(a);
}

// G tokens (<= 64) of talus_ds_lidx: token i at q + i q_stride, w + i w_stride, mask + moff[i] halfs, dst + i dst_stride,
// n_kv nkv[i] (0: skipped); K / ks / wscale shared. nkv / moff are host arrays.
extern "C" int talus_ds_lidx_b(const float* q, long long q_stride, const void* K, int ks, const float* w, long long w_stride,
                               float wscale, const void* mask, const int* moff, float* dst, long long dst_stride, int n_head,
                               const int* nkv, int g, void* stream) {
    if (g < 1 || g > kAgbMax || ks % 4) return -1;
    LidxArgs a;
    a.q = q;
    a.K = static_cast<const __half*>(K);
    a.w = w;
    a.M = static_cast<const __half*>(mask);
    a.dst = dst;
    a.q_stride = q_stride;
    a.w_stride = w_stride;
    a.dst_stride = dst_stride;
    a.ks = ks;
    a.wscale = wscale;
    int mx = 0;
    for (int i = 0; i < kAgbMax; ++i) {
        a.nkv[i] = i < g ? nkv[i] : 0;
        a.moff[i] = i < g ? moff[i] : 0;
        mx = a.nkv[i] > mx ? a.nkv[i] : mx;
    }
    if (mx == 0) return 0;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    if (lidx_t()) {
        if (n_head != 32 && n_head != 64) return -1;
        switch (lidx_tg()) {
            case 4: lidx_t_launch<4>(a, mx, g, n_head, s); break;
            case 16: lidx_t_launch<16>(a, mx, g, n_head, s); break;
            case 32: lidx_t_launch<32>(a, mx, g, n_head, s); break;
            default: lidx_t_launch<8>(a, mx, g, n_head, s); break;
        }
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    const dim3 grid((mx + 63) / 64, g), b(32, 8);
    if (n_head == 32) k_da_lidx_b<32><<<grid, b, 0, s>>>(a);
    else if (n_head == 64) k_da_lidx_b<64><<<grid, b, 0, s>>>(a);
    else return -1;
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// test hook: force the batched indexer kernel (1: k_da_lidx_t, 0: k_da_lidx_b) regardless of TALUS_DS_LIDX_T
extern "C" void talus_ds_lidx_t_force(int on) { lidx_t_mode() = on ? 1 : 0; }

// G tokens (<= 64) of talus_ds_topk_sorted: token i scores s + i s_stride [n[i]], ids + i ids_stride [k[i]] (n 0: skipped)
extern "C" int talus_ds_topk_b(const float* sc, long long s_stride, int* ids, long long ids_stride, const int* n,
                               const int* k, int g, void* stream) {
    if (g < 1 || g > kAgbMax) return -1;
    const hipStream_t s = static_cast<hipStream_t>(stream);
    for (int i = 0; i < g; ++i)
        if (n[i] < 0 || (n[i] > 0 && (k[i] <= 0 || k[i] > n[i]))) return -1;
    if (da_topk_rank_env()) {
        for (int i = 0; i < g; ++i)
            if (n[i] > 0 && talus_ds_topk_sorted(sc + (size_t) i * s_stride, n[i], k[i], ids + (size_t) i * ids_stride, stream))
                return -1;
        return 0;
    }
    TopkArgs a;
    a.s = sc;
    a.ids = ids;
    a.s_stride = s_stride;
    a.ids_stride = ids_stride;
    for (int i = 0; i < kAgbMax; ++i) {
        a.n[i] = i < g ? n[i] : 0;
        a.k[i] = i < g ? k[i] : 0;
    }
    k_da_topk_b<<<g, 1024, 0, s>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// G tokens (<= 64) of talus_ds_gather_sel: token i ids + i ids_stride, Kd + i kd_stride halfs, Md + i md_stride halfs,
// k[i] rows (0: skipped), n_vis nv[i]
static int da_gather_zm() {
    static const int zm = [] {
        const char* e = getenv("TALUS_DS_GATHER_ZM");
        return e && e[0] == '0' ? 0 : 1;
    }();
    return zm;
}

extern "C" int talus_ds_gather_sel_b(const void* C, int cs, const int* ids, long long ids_stride, void* Kd, long long kd_stride,
                                     void* Md, long long md_stride, const int* k, const int* nv, int g, void* stream) {
    if (g < 1 || g > kAgbMax || cs % 8) return -1;
    GatherArgs a;
    a.C = static_cast<const __half*>(C);
    a.ids = ids;
    a.Kd = static_cast<__half*>(Kd);
    a.Md = static_cast<__half*>(Md);
    a.ids_stride = ids_stride;
    a.kd_stride = kd_stride;
    a.md_stride = md_stride;
    a.cs = cs;
    a.zm = da_gather_zm();
    int mx = 0;
    for (int i = 0; i < kAgbMax; ++i) {
        a.k[i] = i < g ? k[i] : 0;
        a.nv[i] = i < g ? nv[i] : 0;
        mx = a.k[i] > mx ? a.k[i] : mx;
    }
    if (mx == 0) return 0;
    k_da_gather_sel_b<<<dim3(mx, g), 64, 0, static_cast<hipStream_t>(stream)>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// gather k compressed rows (first 512 halfs of rows of cs halfs) at ids into Kd [k][512] f16, mask Md [k] (id < n_vis)
extern "C" int talus_ds_gather_sel(const void* C, int cs, const int* ids, int k, int n_vis, void* Kd, void* Md, void* stream) {
    if (k <= 0 || cs % 8) return -1;
    k_da_gather_sel<<<k, 64, 0, static_cast<hipStream_t>(stream)>>>(static_cast<const __half*>(C), cs, ids, n_vis,
                                                                      static_cast<__half*>(Kd), static_cast<__half*>(Md), da_gather_zm());
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

constexpr int kKS = 65;   // padded half2 row stride of a staged 64-dim chunk
// TALUS_DS_VFA4 (verify rank 0, opt-in): heads per lane: a block covers 32 heads (8 waves x 4 heads); lane l owns keys l and l + 32 of each 64-key tile for the wave's 4 heads, so 8 independent
// v_dot2 chains per lane, each key's K row read once per chunk from LDS and used for 4 heads. Per (head, key) the chain is the shipped one (pairs ascending, one f32
// accumulator); per head the tile's max / exp / sum / rescale and the P.V (keys ascending, f16 accumulate per key) are the shipped statements, wave-uniform per head.
constexpr int kHPW = 4, kHPB2 = 8 * kHPW;
__global__ __launch_bounds__(256) void k_da_fa_hpl_b(const FabArgs a) {
    __shared__ __half2 Qs[kHPB2][kD2];
    __shared__ __half Ps[kHPB2][kTile];
    __shared__ __half2 Ks[kTile][kKS];
    const int g = blockIdx.z;
    const int PB = a.pb[g];
    if ((int) blockIdx.y >= PB) return;
    const int n_kv = a.nkv[g];
    const float scale = a.scale;
    const __half* mask = a.mask + (size_t) g * a.mask_stride;
    const float* sinks = a.sinks;
    float* parts = PB == 1 ? a.out + (size_t) g * a.q_stride : a.scr + (size_t) g * a.scr_stride;
    float2* meta = reinterpret_cast<float2*>(a.scr + (size_t) g * a.scr_stride + (size_t) a.n_head * PB * kD);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x;
    for (int hh = 0; hh < kHPW; ++hh) {
        const int hl = w * kHPW + hh, head = blockIdx.x * kHPB2 + hl;
        const float* qh = a.q + (size_t) g * a.q_stride + (size_t) head * kD;
        for (int i0 = 0; i0 < kD; i0 += 128) {
            float tf[4];
#pragma unroll
            for (int i1 = 0; i1 < 4; ++i1) tf[i1] = qh[i0 + lane * 4 + i1];
#pragma unroll
            for (int i1 = 0; i1 < 4; ++i1) tf[i1] *= scale;
            Qs[hl][i0 / 2 + lane * 2 + 0] = make_half2(tf[0], tf[1]);
            Qs[hl][i0 / 2 + lane * 2 + 1] = make_half2(tf[2], tf[3]);
        }
    }
    __syncthreads();
    const __half2* KR = reinterpret_cast<const __half2*>(a.kraw);
    const __half2* KS = reinterpret_cast<const __half2*>(a.ksel + (size_t) g * a.ksel_stride);
    float kq_max[kHPW], kq_sum[kHPW];
    __half2 vkq[kHPW][8];
#pragma unroll
    for (int hh = 0; hh < kHPW; ++hh) {
        kq_max[hh] = -FLT_MAX / 2.0f; kq_sum[hh] = 0.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[hh][m] = make_half2(0.0f, 0.0f);
    }
    for (int k0 = blockIdx.y * kTile; k0 < n_kv; k0 += PB * kTile) {
        const __half2* KT = k0 < a.nraw ? KR + (size_t) k0 * kD2 : KS + (size_t) (k0 - a.nraw) * kD2;
        float acc[kHPW][2];
#pragma unroll
        for (int hh = 0; hh < kHPW; ++hh) acc[hh][0] = acc[hh][1] = 0.0f;
        for (int c = 0; c < 4; ++c) {
            for (int e = tid; e < kTile * 64; e += 256) Ks[e / 64][e % 64] = KT[(size_t) (e / 64) * kD2 + c * 64 + e % 64];
            __syncthreads();
            for (int p = 0; p < 64; ++p) {
                const __half2 k0v = Ks[lane][p], k1v = Ks[lane + 32][p];
#pragma unroll
                for (int hh = 0; hh < kHPW; ++hh) {
                    const __half2 qv = Qs[w * kHPW + hh][c * 64 + p];
                    da_dot2(acc[hh][0], k0v, qv);
                    da_dot2(acc[hh][1], k1v, qv);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int hh = 0; hh < kHPW; ++hh) {
            const int hl = w * kHPW + hh;
            float mx = kq_max[hh];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                acc[hh][j] += 1.0f * __half2float(mask[k0 + lane + 32 * j]);
                mx = fmaxf(mx, acc[hh][j] + kKqMaxOff);
            }
            mx = da_wmax(mx);
            const float ms = expf(kq_max[hh] - mx);
            kq_max[hh] = mx;
            float add = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float val = expf(acc[hh][j] - kq_max[hh]);
                add += val;
                Ps[hl][lane + 32 * j] = __float2half(val);
            }
            kq_sum[hh] = kq_sum[hh] * ms + add;
            const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
            for (int m = 0; m < 8; ++m) vkq[hh][m] *= ms2;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            for (int e = tid; e < kTile * 64; e += 256) Ks[e / 64][e % 64] = KT[(size_t) (e / 64) * kD2 + c * 64 + e % 64];
            __syncthreads();
            for (int k = 0; k < kTile; ++k) {
                const __half2 v0 = Ks[k][lane * 2 + 0], v1 = Ks[k][lane * 2 + 1];
#pragma unroll
                for (int hh = 0; hh < kHPW; ++hh) {
                    const __half2 p2 = __half2half2(Ps[w * kHPW + hh][k]);
                    vkq[hh][2 * c] += v0 * p2;
                    vkq[hh][2 * c + 1] += v1 * p2;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int hh = 0; hh < kHPW; ++hh) {
        const int head = blockIdx.x * kHPB2 + w * kHPW + hh;
        float ksum = da_wsum(kq_sum[hh]), kmax = kq_max[hh];
        if (sinks && blockIdx.y == 0) {
            const float sink = sinks[head];
            const float mn = fmaxf(kmax, sink);
            const float ms = expf(kmax - mn);
            kmax = mn;
            const float val = expf(sink - kmax);
            ksum = ksum * ms + val;
            const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
            for (int m = 0; m < 8; ++m) vkq[hh][m] *= ms2;
        }
        const float osc = PB == 1 ? 1.0f / ksum : 1.0f;
        float* dst = parts + ((size_t) head * PB + blockIdx.y) * kD;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float2 t = __half22float2(vkq[hh][m]);
            t.x *= osc;
            t.y *= osc;
            const int h2 = (m / 2) * 64 + lane * 2 + (m % 2);
            dst[2 * h2] = t.x;
            dst[2 * h2 + 1] = t.y;
        }
        if (PB > 1 && lane == 0) meta[(size_t) head * PB + blockIdx.y] = make_float2(kmax, ksum);
    }
}

// TALUS_DS_VFA4 (verify rank 0, opt-in): talus_ds_fa_decode_b's arguments and per-row result through k_da_fa_hpl_b (heads per lane; every
// (head, key) v_dot2 chain, the per-tile max / exp / sum / rescale and the P.V statements are k_da_fa_tile_b's, so row i stays bitwise
// talus_ds_fa_decode; checked byte for byte by tests/ds41_fa_bench) + k_da_fa_combine_b. n_head % 32 == 0.
extern "C" int talus_ds_fa_decode_b4(const float* q, float* out, long long q_stride, const void* kraw, int nraw,
                                     const void* ksel, long long ksel_stride, const void* mask, long long mask_stride,
                                     const float* sinks, int n_head, float scale, const int* nkv, const int* pb, int g,
                                     float* scratch, long long scr_stride, void* stream) {
    if (g < 1 || g > kFabMax || n_head % kHPB2 || nraw % kTile) return -1;
    FabArgs a;
    a.q = q;
    a.out = out;
    a.scr = scratch;
    a.kraw = static_cast<const __half*>(kraw);
    a.ksel = static_cast<const __half*>(ksel);
    a.mask = static_cast<const __half*>(mask);
    a.sinks = sinks;
    a.q_stride = q_stride;
    a.ksel_stride = ksel_stride;
    a.mask_stride = mask_stride;
    a.scr_stride = scr_stride;
    a.nraw = nraw;
    a.n_head = n_head;
    a.scale = scale;
    int pbmax = 1;
    bool comb = false;
    for (int i = 0; i < kFabMax; ++i) {
        a.nkv[i] = i < g ? nkv[i] : 0;
        a.pb[i] = i < g ? pb[i] : 1;
        if (i < g) {
            if (nkv[i] % kTile || nkv[i] < nraw || pb[i] < 1) return -1;
            pbmax = pb[i] > pbmax ? pb[i] : pbmax;
            comb |= pb[i] > 1;
        }
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    k_da_fa_hpl_b<<<dim3(n_head / kHPB2, pbmax, g), 256, 0, s>>>(a);
    if (comb) k_da_fa_combine_b<<<dim3(n_head, g), kD, 0, s>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// TALUS_DS_VFA5 (Phase A1 OP, opt-in): talus_ds_fa_decode_b4's arguments and per-row result through k_fa_v<1, true>: 16 heads a
// block (4 waves x 4 heads, 128 threads), QK staged in 32-pair chunks and PV in 32-key halves (26.9 KB LDS, 2 blocks a CU),
// next chunk prefetched into registers. Every (head, key) v_dot2 chain, the tile max / exp / sum / rescale, the P.V and the
// sink fold are k_da_fa_hpl_b's statements in the same order, then the shipped k_da_fa_combine_b, so each row stays bitwise
// talus_ds_fa_decode (bench check: 88,473,600 floats equal to b4 on 10 shapes x 3 panels; R24 FA 0.80x).
namespace a1op {
constexpr int kNT = 128, kNW = 4, kHPP = 4, kPairs = kNW * kHPP;   // pairs (row, head) a block
constexpr int kQC = 32, kQS = kQC + 1;                               // QK chunk: 32 half2 dims a key, padded
constexpr int kPK = 32, kPS = 65;                                    // PV half: 32 keys x 64 half2, padded
constexpr int kKb = 64 * kQS > kPK * kPS ? 64 * kQS : kPK * kPS;
constexpr int kStages = kD2 / kQC + 2 * (kD2 / 64);                  // 8 QK + 8 PV
constexpr int kPer = 64 * kQC / kNT;                                 // half2 a thread a stage (16)
static_assert(kPer * kNT == 64 * kQC && kPer * kNT == kPK * 64, "stage sizes");

__device__ __forceinline__ void st_src(int s, int e, int& src, int& dst) {
    if (s < kD2 / kQC) { const int key = e / kQC, j = e % kQC; src = key * kD2 + s * kQC + j; dst = key * kQS + j; }
    else { const int t = s - kD2 / kQC, c = t / 2, kh = t % 2, kk = e / 64, j = e % 64;
           src = (kh * kPK + kk) * kD2 + c * 64 + j; dst = kk * kPS + j; }
}

// RPB rows a block; heads a block HB = kPairs / RPB; pair p = w * 4 + hh -> row offset p / HB, head p % HB.
// yoff: first partition this launch covers; grid (n_head / HB, nparts, ceil(g / RPB)).
template <int RPB, bool PIPE>
__global__ __launch_bounds__(kNT) void k_fa_v(const FabArgs a, int yoff, int g_n) {
    constexpr int HB = kPairs / RPB;
    __shared__ __half2 Qs[kPairs][kD2];
    __shared__ __half Ps[kPairs][kTile];
    __shared__ __half2 Kb[kKb];
    const int y = blockIdx.y + yoff;
    const int g0 = blockIdx.z * RPB;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, tid = threadIdx.x;
    int rowp[kHPP], headp[kHPP];
    bool live[kHPP];
#pragma unroll
    for (int hh = 0; hh < kHPP; ++hh) {
        const int p = w * kHPP + hh;
        rowp[hh] = g0 + p / HB;
        headp[hh] = blockIdx.x * HB + p % HB;
        live[hh] = rowp[hh] < g_n;
    }
    const int PB = a.pb[g0];   // RPB > 1: one pb for all rows (host-checked)
    if (y >= PB) return;
    const int n_kv = a.nkv[g0];
    const float scale = a.scale;
    for (int hh = 0; hh < kHPP; ++hh) {
        const int p = w * kHPP + hh;
        if (!live[hh]) { for (int i = lane; i < kD2; i += 32) Qs[p][i] = make_half2(0.0f, 0.0f); continue; }
        const float* qh = a.q + (size_t) rowp[hh] * a.q_stride + (size_t) headp[hh] * kD;
        for (int i0 = 0; i0 < kD; i0 += 128) {
            float tf[4];
#pragma unroll
            for (int i1 = 0; i1 < 4; ++i1) tf[i1] = qh[i0 + lane * 4 + i1];
#pragma unroll
            for (int i1 = 0; i1 < 4; ++i1) tf[i1] *= scale;
            Qs[p][i0 / 2 + lane * 2 + 0] = make_half2(tf[0], tf[1]);
            Qs[p][i0 / 2 + lane * 2 + 1] = make_half2(tf[2], tf[3]);
        }
    }
    __syncthreads();
    const __half2* KR = reinterpret_cast<const __half2*>(a.kraw);
    float kq_max[kHPP], kq_sum[kHPP];
    __half2 vkq[kHPP][8];
#pragma unroll
    for (int hh = 0; hh < kHPP; ++hh) {
        kq_max[hh] = -FLT_MAX / 2.0f; kq_sum[hh] = 0.0f;
#pragma unroll
        for (int m = 0; m < 8; ++m) vkq[hh][m] = make_half2(0.0f, 0.0f);
    }
    for (int k0 = y * kTile; k0 < n_kv; k0 += PB * kTile) {
        // RPB > 1 only runs raw partitions (host), so every row's tile is the shared raw one
        const __half2* KT = k0 < a.nraw ? KR + (size_t) k0 * kD2
                                        : reinterpret_cast<const __half2*>(a.ksel + (size_t) g0 * a.ksel_stride) + (size_t) (k0 - a.nraw) * kD2;
        float acc[kHPP][2];
#pragma unroll
        for (int hh = 0; hh < kHPP; ++hh) acc[hh][0] = acc[hh][1] = 0.0f;
        __half2 nx[kPer];
        if (PIPE) {
#pragma unroll
            for (int i = 0; i < kPer; ++i) { int sr, ds; st_src(0, tid + i * kNT, sr, ds); nx[i] = KT[sr]; }
        }
        for (int s = 0; s < kStages; ++s) {
            if (PIPE) {
#pragma unroll
                for (int i = 0; i < kPer; ++i) { int sr, ds; st_src(s, tid + i * kNT, sr, ds); Kb[ds] = nx[i]; }
            } else {
#pragma unroll
                for (int i = 0; i < kPer; ++i) { int sr, ds; st_src(s, tid + i * kNT, sr, ds); Kb[ds] = KT[sr]; }
            }
            __syncthreads();
            if (PIPE && s + 1 < kStages) {
#pragma unroll
                for (int i = 0; i < kPer; ++i) { int sr, ds; st_src(s + 1, tid + i * kNT, sr, ds); nx[i] = KT[sr]; }
            }
            if (s < kD2 / kQC) {
                for (int p = 0; p < kQC; ++p) {
                    const __half2 k0v = Kb[lane * kQS + p], k1v = Kb[(lane + 32) * kQS + p];
#pragma unroll
                    for (int hh = 0; hh < kHPP; ++hh) {
                        const __half2 qv = Qs[w * kHPP + hh][s * kQC + p];
                        da_dot2(acc[hh][0], k0v, qv);
                        da_dot2(acc[hh][1], k1v, qv);
                    }
                }
            } else {
                const int t = s - kD2 / kQC, c = t / 2, kh = t % 2;
                for (int kk = 0; kk < kPK; ++kk) {
                    const int k = kh * kPK + kk;
                    const __half2 v0 = Kb[kk * kPS + lane * 2 + 0], v1 = Kb[kk * kPS + lane * 2 + 1];
#pragma unroll
                    for (int hh = 0; hh < kHPP; ++hh) {
                        const __half2 p2 = __half2half2(Ps[w * kHPP + hh][k]);
                        vkq[hh][2 * c] += v0 * p2;
                        vkq[hh][2 * c + 1] += v1 * p2;
                    }
                }
            }
            __syncthreads();
            if (s == kD2 / kQC - 1) {
#pragma unroll
                for (int hh = 0; hh < kHPP; ++hh) {
                    const int hl = w * kHPP + hh;
                    const __half* mask = a.mask + (size_t) (live[hh] ? rowp[hh] : g0) * a.mask_stride;
                    float mx = kq_max[hh];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        acc[hh][j] += 1.0f * __half2float(mask[k0 + lane + 32 * j]);
                        mx = fmaxf(mx, acc[hh][j] + kKqMaxOff);
                    }
                    mx = da_wmax(mx);
                    const float ms = expf(kq_max[hh] - mx);
                    kq_max[hh] = mx;
                    float add = 0.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float val = expf(acc[hh][j] - kq_max[hh]);
                        add += val;
                        Ps[hl][lane + 32 * j] = __float2half(val);
                    }
                    kq_sum[hh] = kq_sum[hh] * ms + add;
                    const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
                    for (int m = 0; m < 8; ++m) vkq[hh][m] *= ms2;
                }
                __syncthreads();
            }
        }
    }
#pragma unroll
    for (int hh = 0; hh < kHPP; ++hh) {
        if (!live[hh]) continue;
        const int g = rowp[hh], head = headp[hh];
        float* parts = PB == 1 ? a.out + (size_t) g * a.q_stride : a.scr + (size_t) g * a.scr_stride;
        float2* meta = reinterpret_cast<float2*>(a.scr + (size_t) g * a.scr_stride + (size_t) a.n_head * PB * kD);
        float ksum = da_wsum(kq_sum[hh]), kmax = kq_max[hh];
        if (a.sinks && y == 0) {
            const float sink = a.sinks[head];
            const float mn = fmaxf(kmax, sink);
            const float ms = expf(kmax - mn);
            kmax = mn;
            const float val = expf(sink - kmax);
            ksum = ksum * ms + val;
            const __half2 ms2 = make_half2(ms, ms);
#pragma unroll
            for (int m = 0; m < 8; ++m) vkq[hh][m] *= ms2;
        }
        const float osc = PB == 1 ? 1.0f / ksum : 1.0f;
        float* dst = parts + ((size_t) head * PB + y) * kD;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float2 t = __half22float2(vkq[hh][m]);
            t.x *= osc;
            t.y *= osc;
            const int h2 = (m / 2) * 64 + lane * 2 + (m % 2);
            dst[2 * h2] = t.x;
            dst[2 * h2 + 1] = t.y;
        }
        if (PB > 1 && lane == 0) meta[(size_t) head * PB + y] = make_float2(kmax, ksum);
    }
}

}  // namespace a1op

extern "C" int talus_ds_fa_decode_b5(const float* q, float* out, long long q_stride, const void* kraw, int nraw,
                                     const void* ksel, long long ksel_stride, const void* mask, long long mask_stride,
                                     const float* sinks, int n_head, float scale, const int* nkv, const int* pb, int g,
                                     float* scratch, long long scr_stride, void* stream) {
    if (g < 1 || g > kFabMax || n_head % a1op::kPairs || nraw % kTile) return -1;
    FabArgs a;
    a.q = q;
    a.out = out;
    a.scr = scratch;
    a.kraw = static_cast<const __half*>(kraw);
    a.ksel = static_cast<const __half*>(ksel);
    a.mask = static_cast<const __half*>(mask);
    a.sinks = sinks;
    a.q_stride = q_stride;
    a.ksel_stride = ksel_stride;
    a.mask_stride = mask_stride;
    a.scr_stride = scr_stride;
    a.nraw = nraw;
    a.n_head = n_head;
    a.scale = scale;
    int pbmax = 1;
    bool comb = false;
    for (int i = 0; i < kFabMax; ++i) {
        a.nkv[i] = i < g ? nkv[i] : 0;
        a.pb[i] = i < g ? pb[i] : 1;
        if (i < g) {
            if (nkv[i] % kTile || nkv[i] < nraw || pb[i] < 1) return -1;
            pbmax = pb[i] > pbmax ? pb[i] : pbmax;
            comb |= pb[i] > 1;
        }
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    a1op::k_fa_v<1, true><<<dim3(n_head / a1op::kPairs, pbmax, g), a1op::kNT, 0, s>>>(a, 0, g);
    if (comb) k_da_fa_combine_b<<<dim3(n_head, g), kD, 0, s>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// TALUS_DS_VFA (verify stage 2, A4; opt-in): the decode FA of g verify rows in one launch. Always k_da_fa_tile_b +
// k_da_fa_combine_b (the tile body is k_da_fa_tile's statement for statement, the combine k_da_fa_combine's), never the
// WMMA kernels talus_ds_fa_batch picks on gfx11, so row i is bitwise talus_ds_fa_decode(q_i, [kraw | ksel_i], mask_i,
// nkv[i], pb[i]). Arguments as talus_ds_fa_batch (nkv / pb host arrays).
extern "C" int talus_ds_fa_decode_b(const float* q, float* out, long long q_stride, const void* kraw, int nraw,
                                    const void* ksel, long long ksel_stride, const void* mask, long long mask_stride,
                                    const float* sinks, int n_head, float scale, const int* nkv, const int* pb, int g,
                                    float* scratch, long long scr_stride, void* stream) {
    if (g < 1 || g > kFabMax || n_head % kHPB || nraw % kTile) return -1;
    FabArgs a;
    a.q = q;
    a.out = out;
    a.scr = scratch;
    a.kraw = static_cast<const __half*>(kraw);
    a.ksel = static_cast<const __half*>(ksel);
    a.mask = static_cast<const __half*>(mask);
    a.sinks = sinks;
    a.q_stride = q_stride;
    a.ksel_stride = ksel_stride;
    a.mask_stride = mask_stride;
    a.scr_stride = scr_stride;
    a.nraw = nraw;
    a.n_head = n_head;
    a.scale = scale;
    int pbmax = 1;
    bool comb = false;
    for (int i = 0; i < kFabMax; ++i) {
        a.nkv[i] = i < g ? nkv[i] : 0;
        a.pb[i] = i < g ? pb[i] : 1;
        if (i < g) {
            if (nkv[i] % kTile || nkv[i] < nraw || pb[i] < 1) return -1;
            pbmax = pb[i] > pbmax ? pb[i] : pbmax;
            comb |= pb[i] > 1;
        }
    }
    const hipStream_t s = static_cast<hipStream_t>(stream);
    k_da_fa_tile_b<<<dim3(n_head / kHPB, pbmax, g), 256, 0, s>>>(a);
    if (comb) k_da_fa_combine_b<<<dim3(n_head, g), kD, 0, s>>>(a);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
