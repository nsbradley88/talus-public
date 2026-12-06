// loop4hc_bridge.cuh - the Loop4-HC v3.0 Depth-AttnRes bridges (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B, Apache-2.0):
// device kernels shared, file for file, by two engines:
//   * Talus  (aiordanescu/talus-public, branch strix):            src/kernels/cuda/loop4hc_bridge.cuh
//   * Strata (aiordanescu/Strata, branch qwen4-titus-loop):        engine/src/q4lite/loop4hc_bridge.cuh
// Keep the two copies identical (tools/loop4hc/check_shared_header.sh in either repo compares them).
//
// Reference: loop4hc/modules.py (DepthAttnResWorkspaceEntry, DepthAttnResCrossPassMixer, rms_match_per_stream_fp32,
// unweighted_rmsnorm_fp32, GroupedOnePlusRMSNorm) and the pre-folded vLLM plugin (vllm_loop4hc/layers.py).  Both bridges
// are the same computation on the 4-stream residual [n, hc * D] (hc = 4, D = 2048), per token and per stream c:
//
//   candidates  C_0 = base,  C_j = rms_match(prev_{j-1}, base)            j = 1 .. K-1  (the pass history)
//                 entry: base = anchor, prev = the core exits s_0 .. s_{p-1};   mixer at layer l: base = x (the layer's
//                 output on pass p), prev = that layer's output on passes 0 .. p-1
//   query       q = unit(base) @ q_proj[c] + q_hor[c]                     (q_hor = q_pass_emb[p-1] + q_rem_emb[T-1-p])
//   keys        k_j = unit(C_j) @ k_proj[c]
//   alpha       softmax_j( q . k_j / sqrt(Q) + bias[j, c] )               (bias: slot 0 anchor/self, then slot_bias)
//   s           sum_j alpha_j C_j                                          (s_tilde / m_tilde)
//   delta       B (A [norm(s) | norm_a(anchor)])  (entry)  /  B (A norm(s))  (mixer)    (the engine's low-rank product)
//   out         base + g1 * (s - base) + g2 * delta * rms(base) / rms(delta)            (g1, g2 with tanh folded in)
//
// unit(x) = x * rsqrt(mean(x^2) + eps); rms(x) = sqrt(mean(x^2) + eps); rms_match(x, r) = x * rms(r) / rms(x); every
// mean per (token, stream).  Everything is FP32.  The engine does the low-rank product (it already has one, BLAS on
// the prompt path); this file has the depth attention (s and norm(s)), the combine, and the Prompt-Split exit.
//
// The kernels are fixed-order (shared-memory trees, no warp shuffles, no atomics): a row's bits do not depend on how
// many rows share its launch, on the wave size, or on the vendor.  `q . k_j` is computed as unit(C_j) . (k_proj q)
// (associativity; FP32 rounding differs from the reference's einsum order by ~1e-6 relative).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace loop4hc {

constexpr int kThreads = 256;   ///< block size of every kernel here (the reductions assume it)
constexpr int kTok = 8;         ///< rows per block in depth_attn_kernel: q_proj / k_proj are read once per 8 rows
constexpr int kMaxCand = 8;     ///< candidates K <= 8 (T <= 8 passes)
constexpr int kQ = 64;          ///< query_dim (the loader refuses anything else)
constexpr int kQParts = kThreads / kQ;

struct AttnArgs {
    const float* base = nullptr;            ///< [n, hc * D]: anchor (entry) or x (mixer)
    const float* prev[kMaxCand - 1] = {};   ///< K - 1 earlier states, each [n, hc * D]
    int K = 1;                              ///< candidates, base included (1 .. kMaxCand)
    const float* q_proj = nullptr;          ///< [hc, D, kQ]  (as stored)
    const float* k_proj_t = nullptr;        ///< [hc, kQ, D]  (transposed at load)
    const float* q_hor = nullptr;           ///< [hc, kQ]     (q_pass_emb[p - 1] + q_rem_emb[T - 1 - p])
    const float* bias = nullptr;            ///< [K, hc]      (anchor / self logit bias, then slot_bias[0 ..])
    const float* norm_w = nullptr;          ///< [hc, D]      (1 + norm.weight)
    float* s_out = nullptr;                 ///< [n, hc * D]  s
    float* ns_out = nullptr;                ///< [n, hc * D]  unit(s) * norm_w
    int n = 0, D = 0, hc = 0;
    float eps = 1e-6f;
};

template <int NV>
__device__ __forceinline__ void block_sum(float (&v)[NV], float* smem /* [NV * kThreads] */) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) smem[i * kThreads + tid] = v[i];
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int i = 0; i < NV; ++i) smem[i * kThreads + tid] += smem[i * kThreads + tid + s];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = smem[i * kThreads];
    __syncthreads();
}

// grid (hc, ceil(n / kTok)), block kThreads.  One block: one stream c of up to kTok rows.
__global__ void __launch_bounds__(kThreads) depth_attn_kernel(AttnArgs a) {
    __shared__ float red[kMaxCand * kThreads];     // reductions (also phase 1's [kQParts][kTok][kQ] partial sums)
    __shared__ float qs[kTok * kQ];                // the queries of the tile's rows
    __shared__ float wunit[kTok * kMaxCand];       // raw C_j value -> unit(C_j): rms-match scale * unit scale
    __shared__ float wsum[kTok * kMaxCand];        // raw C_j value -> s: alpha_j * rms-match scale
    const int c = blockIdx.x, tid = threadIdx.x;
    const int t0 = blockIdx.y * kTok;
    const int nt = min(kTok, a.n - t0);
    const int K = a.K, D = a.D;
    const size_t HD = (size_t) a.hc * (size_t) D;
    const float invD = 1.0f / (float) D;
    auto vec = [&](int j, int t) -> const float* {
        return (j == 0 ? a.base : a.prev[j - 1]) + (size_t) (t0 + t) * HD + (size_t) c * (size_t) D;
    };

    // phase 0: per row, every candidate's mean square -> the rms-match and unit scales
    for (int t = 0; t < kTok; ++t) {
        if (t >= nt) break;   // block-uniform
        float s[kMaxCand];
#pragma unroll
        for (int j = 0; j < kMaxCand; ++j) s[j] = 0.0f;
        for (int d = tid; d < D; d += kThreads) {
#pragma unroll
            for (int j = 0; j < kMaxCand; ++j)
                if (j < K) { const float v = vec(j, t)[d]; s[j] += v * v; }
        }
        block_sum<kMaxCand>(s, red);
        if (tid == 0) {
            const float ms0 = s[0] * invD;
            const float rb = sqrtf(ms0 + a.eps);
            for (int j = 0; j < K; ++j) {
                const float msj = s[j] * invD;
                const float m = j == 0 ? 1.0f : rb / sqrtf(msj + a.eps);   // rms_match(prev, base)
                wunit[t * kMaxCand + j] = m * rsqrtf(m * m * msj + a.eps);  // unit(C_j) = C_j * rsqrt(mean(C_j^2) + eps)
                wsum[t * kMaxCand + j] = m;
            }
        }
        __syncthreads();
    }

    // phase 1: q[t] = unit(base_t) @ q_proj[c] + q_hor[c]   (thread: one query dim, a quarter of D)
    {
        const int qi = tid % kQ, part = tid / kQ;
        float acc[kTok];
#pragma unroll
        for (int t = 0; t < kTok; ++t) acc[t] = 0.0f;
        const float* qp = a.q_proj + (size_t) c * (size_t) D * kQ + qi;
        for (int d = part; d < D; d += kQParts) {
            const float w = qp[(size_t) d * kQ];
#pragma unroll
            for (int t = 0; t < kTok; ++t)
                if (t < nt) acc[t] += vec(0, t)[d] * w;
        }
#pragma unroll
        for (int t = 0; t < kTok; ++t) red[(part * kTok + t) * kQ + qi] = acc[t];
        __syncthreads();
        for (int i = tid; i < kTok * kQ; i += kThreads) {   // kTok * kQ = 512 outputs over 256 threads
            const int t = i / kQ, q = i % kQ;
            float s = 0.0f;
            for (int pp = 0; pp < kQParts; ++pp) s += red[(pp * kTok + t) * kQ + q];
            qs[t * kQ + q] = t < nt ? s * wunit[t * kMaxCand + 0] + a.q_hor[c * kQ + q] : 0.0f;
        }
        __syncthreads();
    }

    // phase 2: logit_j = unit(C_j) . w,  w = k_proj[c] q  (thread: D / kThreads positions, every row of the tile)
    float lg[kTok][kMaxCand];
#pragma unroll
    for (int t = 0; t < kTok; ++t)
#pragma unroll
        for (int j = 0; j < kMaxCand; ++j) lg[t][j] = 0.0f;
    const float* kpt = a.k_proj_t + (size_t) c * kQ * (size_t) D;
    for (int d = tid; d < D; d += kThreads) {
        float w[kTok];
#pragma unroll
        for (int t = 0; t < kTok; ++t) w[t] = 0.0f;
        for (int q = 0; q < kQ; ++q) {
            const float kv = kpt[(size_t) q * D + d];
#pragma unroll
            for (int t = 0; t < kTok; ++t) w[t] += kv * qs[t * kQ + q];
        }
#pragma unroll
        for (int t = 0; t < kTok; ++t) {
            if (t < nt) {
#pragma unroll
                for (int j = 0; j < kMaxCand; ++j)
                    if (j < K) lg[t][j] += vec(j, t)[d] * w[t];
            }
        }
    }
    const float inv_sqrt_q = 0.125f;   // 1 / sqrt(64)
#pragma unroll
    for (int t = 0; t < kTok; ++t) {   // unrolled: lg stays in registers (t < nt is block-uniform)
        if (t >= nt) continue;
        block_sum<kMaxCand>(lg[t], red);
        if (tid == 0) {
            float l[kMaxCand], mx = -3.0e38f;
            for (int j = 0; j < K; ++j) {
#ifdef LOOP4HC_BREAK_FOR_TEST
                const float b = a.bias[c];   // deliberately wrong (the parity test must catch it): slot 0's bias everywhere
#else
                const float b = a.bias[j * a.hc + c];
#endif
                l[j] = lg[t][j] * wunit[t * kMaxCand + j] * inv_sqrt_q + b;
                mx = fmaxf(mx, l[j]);
            }
            float z = 0.0f;
            for (int j = 0; j < K; ++j) { l[j] = expf(l[j] - mx); z += l[j]; }
            const float iz = 1.0f / z;
            for (int j = 0; j < K; ++j) wsum[t * kMaxCand + j] *= l[j] * iz;   // alpha_j * rms-match scale
        }
        __syncthreads();
    }

    // phase 3: s = sum_j alpha_j C_j, then ns = unit(s) * norm_w
    for (int t = 0; t < kTok; ++t) {
        if (t >= nt) break;   // block-uniform
        float* so = a.s_out + (size_t) (t0 + t) * HD + (size_t) c * (size_t) D;
        float ss[1] = {0.0f};
        for (int d = tid; d < D; d += kThreads) {
            float v = 0.0f;
            for (int j = 0; j < K; ++j) v += wsum[t * kMaxCand + j] * vec(j, t)[d];
            so[d] = v;
            ss[0] += v * v;
        }
        block_sum<1>(ss, red);
        if (a.ns_out != nullptr) {
            const float inv = rsqrtf(ss[0] * invD + a.eps);
            float* no = a.ns_out + (size_t) (t0 + t) * HD + (size_t) c * (size_t) D;
            const float* nw = a.norm_w + (size_t) c * (size_t) D;
            for (int d = tid; d < D; d += kThreads) no[d] = so[d] * inv * nw[d];   // so[d]: this thread's own write
        }
    }
}

// out = base + g1 * (s - base) + g2 * delta * rms(base) / rms(delta), per (row, stream).  `out` may alias `base`
// (each thread rewrites only what it read).  prompt != nullptr && prompt[row] != 0: out = base (Prompt-Split: the
// bridges are off on prompt rows; one flag per row, read on the device so that a captured graph serves both).  grid (hc, n)
__global__ void __launch_bounds__(kThreads) combine_kernel(const float* base, const float* __restrict__ s,
                                                           const float* __restrict__ delta, const float* __restrict__ g1,
                                                           const float* __restrict__ g2, float* out,
                                                           const int* __restrict__ prompt, int D, int hc, float eps) {
    __shared__ float red[2 * kThreads];
    const int c = blockIdx.x, tid = threadIdx.x;
    const size_t off = ((size_t) blockIdx.y * (size_t) hc + (size_t) c) * (size_t) D;
    if (prompt != nullptr && prompt[blockIdx.y] != 0) {
        if (out != base)
            for (int d = tid; d < D; d += kThreads) out[off + d] = base[off + d];
        return;
    }
    float acc[2] = {0.0f, 0.0f};
    for (int d = tid; d < D; d += kThreads) {
        const float b = base[off + d], dv = delta[off + d];
        acc[0] += b * b;
        acc[1] += dv * dv;
    }
    block_sum<2>(acc, red);
    const float ds = sqrtf(acc[0] / (float) D + eps) / sqrtf(acc[1] / (float) D + eps);
    for (int d = tid; d < D; d += kThreads) {
        const size_t i = off + d;
        const int j = c * D + d;
        const float b = base[i];
        out[i] = b + g1[j] * (s[i] - b) + g2[j] * delta[i] * ds;
    }
}

// Prompt-Split's exit: R = m0 on prompt rows (prompt[row] != 0), else unchanged.  R, m0 [n_rows, row_len].
// grid ceil(n_rows * row_len / kThreads)
__global__ void prompt_exit_kernel(float* __restrict__ R, const float* __restrict__ m0, const int* __restrict__ prompt,
                                   size_t n_rows, size_t row_len) {
    const size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (i < n_rows * row_len && prompt[i / row_len] != 0) R[i] = m0[i];
}

inline void launch_depth_attn(const AttnArgs& a, cudaStream_t s) {
    if (a.n <= 0) return;
    depth_attn_kernel<<<dim3((unsigned) a.hc, (unsigned) ((a.n + kTok - 1) / kTok)), kThreads, 0, s>>>(a);
}

inline void launch_combine(const float* base, const float* sv, const float* delta, const float* g1, const float* g2,
                           float* out, const int* prompt, int n, int D, int hc, float eps, cudaStream_t s) {
    if (n <= 0) return;
    combine_kernel<<<dim3((unsigned) hc, (unsigned) n), kThreads, 0, s>>>(base, sv, delta, g1, g2, out, prompt, D, hc, eps);
}

inline void launch_prompt_exit(float* R, const float* m0, const int* prompt, size_t n_rows, size_t row_len,
                               cudaStream_t s) {
    if (n_rows == 0 || prompt == nullptr) return;
    const size_t n = n_rows * row_len;
    prompt_exit_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s>>>(R, m0, prompt, n_rows, row_len);
}

}  // namespace loop4hc
