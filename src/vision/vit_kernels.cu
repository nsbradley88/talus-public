// src/vision/vit_kernels.cu - native gfx1151 image encoder (Qwen3-VL ViT as in Flash-Next / 27B mmproj), kernels.
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
//
// Layout (n = token in merge order: ((yb * Wb + xb) * 2 + dy) * 2 + dx, D = 1152, H = 16 heads x 72):
//   x    f32  [N][D]        residual stream
//   h    bf16 [N][D]        LayerNorm output = next GEMM's input (the CPU reference rounds GEMM inputs to BF16)
//   qkv  f32  [N][3D]
//   Qh,Kh f16 [H][Npad][80] rotated (vision M-RoPE), head dim padded 72 -> 80 with zeros
//   Vt   f16 [H][80][Npad]  V transposed (keys contiguous)
//   att  bf16 [N][D]        attention output (input of the out projection)
//   up   bf16 [N][4352]     GELU(up) padded 4304 -> 4352 with zeros
#include "vit_kernels.hpp"

#include <hip/hip_runtime.h>
#include <cstdlib>

#include <cmath>
#include <cstdint>

namespace talus::vision {
namespace {

typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef __bf16 b16v __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define VIT_WMMA 1
#endif

__device__ __forceinline__ f8 mma_bf16(b16v a, b16v b, f8 c) {
#ifdef VIT_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b; __builtin_trap(); return c;
#endif
}
__device__ __forceinline__ f8 mma_f16(h16 a, h16 b, f8 c) {
#ifdef VIT_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; __builtin_trap(); return c;
#endif
}

__device__ __forceinline__ uint16_t f2bf(float v) {   // round to nearest even (inputs finite)
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __builtin_bit_cast(float, (uint32_t) b << 16); }

// ggml's CPU GELU: tanh form evaluated on the fp16 value, result rounded to fp16 (GGML_GELU_FP16 table)
__device__ __forceinline__ float gelu16(float v) {
    if (v <= -10.0f) return 0.0f;
    if (v >= 10.0f) return v;
    const float f = (float) (_Float16) v;
    const float g = 0.5f * f * (1.0f + tanhf(0.79788456080286535587989211986876f * f * (1.0f + 0.044715f * f * f)));
    return (float) (_Float16) g;
}

// ------------------------------------------------------------------------------------------------ BF16 GEMM
// Y[m][n] = epi(sum_k X[m][k] W[n][k] + bias[n]).  X: M x K bf16 (ldx), W: N x K bf16 (ldw).  N % 128 == 0, K % 64 == 0.
constexpr int GBM = 128, GBN = 128, GBK = 64, GLDK = GBK + 8;

template <int EPI>
__global__ void __launch_bounds__(256) k_gemm(const uint16_t* __restrict__ X, int64_t ldx, const uint16_t* __restrict__ W,
                                              int64_t ldw, const float* __restrict__ bias, void* __restrict__ Yv, int64_t ldy,
                                              int M, int N, int K) {
    __shared__ __attribute__((aligned(16))) uint16_t sA[GBM][GLDK];
    __shared__ __attribute__((aligned(16))) uint16_t sB[GBN][GLDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;   // wave tile 64 rows x 32 cols
    const int n0 = blockIdx.x * GBN, m0 = blockIdx.y * GBM;
    const int sr = tid >> 3, sq = tid & 7;
    uint4 ra[4], rb[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ra[j] = *(const uint4*) (X + (size_t) min(m0 + sr + 32 * j, M - 1) * ldx + k0 + 8 * sq);
            rb[j] = *(const uint4*) (W + (size_t) (n0 + sr + 32 * j) * ldw + k0 + 8 * sq);
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *(uint4*) &sA[sr + 32 * j][8 * sq] = ra[j];
            *(uint4*) &sB[sr + 32 * j][8 * sq] = rb[j];
        }
    };
    auto frag = [](const uint16_t* p) -> b16v {
        const uint4 a = *(const uint4*) p, b = *(const uint4*) (p + 8);
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return __builtin_bit_cast(b16v, w);
    };
    f8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    __syncthreads();
    const int ar = 64 * wm + l16, br = 32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += GBK) {
        const bool more = k0 + GBK < K;
        if (more) load(k0 + GBK);
#pragma unroll
        for (int ks = 0; ks < GBK; ks += 16) {
            const b16v b0 = frag(&sB[br][ks]), b1 = frag(&sB[br + 16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const b16v a = frag(&sA[ar + 16 * i][ks]);
                acc[i][0] = mma_bf16(a, b0, acc[i][0]);
                acc[i][1] = mma_bf16(a, b1, acc[i][1]);
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            const float bn = bias ? bias[n] : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m >= M) continue;
                const float v = acc[i][j][e] + bn;
                const size_t o = (size_t) m * ldy + n;
                if constexpr (EPI == kEpiF32) {
                    ((float*) Yv)[o] = v;
                } else if constexpr (EPI == kEpiResid) {
                    ((float*) Yv)[o] = v + ((float*) Yv)[o];
                } else {
                    ((uint16_t*) Yv)[o] = f2bf(gelu16(v));
                }
            }
        }
}

// ------------------------------------------------------------------------------------------------ patch embed
// P[n][j] (f32, n in merge order, j = c * 256 + ky * 16 + kx) from interleaved RGB f32 pixels [H][W][3]
// PIX16 (talus#86; VIT_PIX_F16=1): pixels rounded to fp16 as ggml's conv_2d im2col does (F16 im2col on the CPU pin), so the
// conv matches the CPU golden's arithmetic instead of exact f32
template <bool PIX16>
__global__ void k_im2col(const float* __restrict__ pix, int W, int gx, int gy, float* __restrict__ P) {
    const int n = blockIdx.x, j = threadIdx.x + blockDim.x * blockIdx.y;   // j < 768
    if (j >= 768) return;
    const int wb = gx / 2, dx = n & 1, dy = (n >> 1) & 1, b = n >> 2, xb = b % wb, yb = b / wb;
    const int y = 2 * yb + dy, x = 2 * xb + dx, c = j >> 8, ky = (j >> 4) & 15, kx = j & 15;
    const float v = pix[((size_t) (y * 16 + ky) * W + (x * 16 + kx)) * 3 + c];
    P[(size_t) n * 768 + j] = PIX16 ? (float) (_Float16) v : v;
    (void) gy;
}

// On-device u8 RGB normalization + im2col: matches CPU talus_vision::normalize ((u8 / 255.0f - 0.5f) / 0.5f)
// and Gate R fp16 pixel rounding when PIX16 is true.
template <bool PIX16>
__global__ void k_im2col_u8(const uint8_t* __restrict__ rgb, int W, int gx, int gy, float* __restrict__ P) {
    const int n = blockIdx.x, j = threadIdx.x + blockDim.x * blockIdx.y;   // j < 768
    if (j >= 768) return;
    const int wb = gx / 2, dx = n & 1, dy = (n >> 1) & 1, b = n >> 2, xb = b % wb, yb = b / wb;
    const int y = 2 * yb + dy, x = 2 * xb + dx, c = j >> 8, ky = (j >> 4) & 15, kx = j & 15;
    const uint8_t u = rgb[((size_t) (y * 16 + ky) * W + (x * 16 + kx)) * 3 + c];
    const float q = (float) u / 255.0f;
    const float v = (q - 0.5f) / 0.5f;
    P[(size_t) n * 768 + j] = PIX16 ? (float) (_Float16) v : v;
    (void) gy;
}

// Y[n][o] = sum_j P[n][j] Wp[o][j] + bias[o] + pos(n, o).  f32; 64 x 64 tiles, 256 threads x 4 x 4.
__global__ void __launch_bounds__(256) k_patch_gemm(const float* __restrict__ P, const float* __restrict__ Wp,
                                                    const float* __restrict__ bias, const float* __restrict__ pos_tab,
                                                    int ns, int gx, int gy, float* __restrict__ Y, int Nrows) {
    __shared__ float sP[16][68];
    __shared__ float sW[16][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * 64, o0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < 768; k0 += 16) {
        for (int i = tid; i < 64 * 16; i += 256) {
            const int r = i >> 4, k = i & 15;
            sP[k][r] = P[(size_t) min(m0 + r, Nrows - 1) * 768 + k0 + k];
            sW[k][r] = Wp[(size_t) (o0 + r) * 768 + k0 + k];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = sP[k][ty * 4 + i]; w[i] = sW[k][tx * 4 + i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int jx = 0; jx < 4; ++jx) acc[i][jx] += a[i] * w[jx];
        }
        __syncthreads();
    }
    // learned positions: ns x ns table, bilinear align-corners to (gx, gy), exactly as ggml's CPU upscale
    const float sf0 = (gx > 1 && ns > 1) ? (float) (gx - 1) / (float) (ns - 1) : (float) gx / (float) ns;
    const float sf1 = (gy > 1 && ns > 1) ? (float) (gy - 1) / (float) (ns - 1) : (float) gy / (float) ns;
    const bool same = gx == ns && gy == ns;
    const int wb = gx / 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int n = m0 + ty * 4 + i;
        if (n >= Nrows) continue;
        const int dx = n & 1, dy = (n >> 1) & 1, b = n >> 2, px = 2 * (b % wb) + dx, py = 2 * (b / wb) + dy;
        int x0 = px, x1 = px, y0 = py, y1 = py;
        float fx = 0.f, fy = 0.f;
        if (!same) {
            const float xf = (float) px / sf0, yf = (float) py / sf1;
            x0 = (int) floorf(xf); y0 = (int) floorf(yf);
            x1 = x0 + 1; y1 = y0 + 1;
            x0 = max(0, min(x0, ns - 1)); x1 = max(0, min(x1, ns - 1));
            y0 = max(0, min(y0, ns - 1)); y1 = max(0, min(y1, ns - 1));
            fx = fmaxf(0.f, fminf(xf - (float) x0, 1.f));
            fy = fmaxf(0.f, fminf(yf - (float) y0, 1.f));
        }
#pragma unroll
        for (int jx = 0; jx < 4; ++jx) {
            const int o = o0 + tx * 4 + jx;
            const float a = pos_tab[((size_t) y0 * ns + x0) * 1152 + o], bb = pos_tab[((size_t) y0 * ns + x1) * 1152 + o];
            const float c = pos_tab[((size_t) y1 * ns + x0) * 1152 + o], d = pos_tab[((size_t) y1 * ns + x1) * 1152 + o];
            const float pv = same ? a : a * (1 - fx) * (1 - fy) + bb * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy;
            Y[(size_t) n * 1152 + o] = (acc[i][jx] + bias[o]) + pv;
        }
    }
}

// ------------------------------------------------------------------------------------------------ LayerNorm
// one wave per row of 1152; out bf16
__global__ void __launch_bounds__(256) k_layernorm(const float* __restrict__ x, const float* __restrict__ w,
                                                   const float* __restrict__ b, uint16_t* __restrict__ y, int N, float eps) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= N) return;
    const float* xr = x + (size_t) row * 1152;
    float v[36];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] = xr[lane + 32 * i]; s += v[i]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
    const float mean = s / 1152.0f;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] -= mean; q += v[i] * v[i]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor(q, o, 32);
    const float scale = 1.0f / sqrtf(q / 1152.0f + eps);
    uint16_t* yr = y + (size_t) row * 1152;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = lane + 32 * i;
        yr[c] = f2bf((v[i] * scale) * w[c] + b[c]);
    }
}

// ------------------------------------------------------------------------------------------------ M-RoPE + split
// qkv f32 [N][3456] -> Qh, Kh [H][Npad][80] (rotated, f16), Vt [H][80][Npad] (f16).  Rows N..Npad-1 are zeroed.
// cs: cos/sin table [npos][18][2] (ggml_mrope_cache_init, vision: pairs 0-17 use y, 18-35 use x, theta reset per section)
__global__ void __launch_bounds__(256) k_rope_split(const float* __restrict__ qkv, const float* __restrict__ cs, int gx,
                                                    int N, int Npad, _Float16* __restrict__ Qh, _Float16* __restrict__ Kh,
                                                    _Float16* __restrict__ Vt) {
    const int n = blockIdx.x;
    const bool live = n < N;
    int py = 0, px = 0;
    if (live) {
        const int wb = gx / 2, dx = n & 1, dy = (n >> 1) & 1, b = n >> 2;
        px = 2 * (b % wb) + dx; py = 2 * (b / wb) + dy;
    }
    const float* r = qkv + (size_t) (live ? n : 0) * 3456;
    for (int t = threadIdx.x; t < 16 * 36; t += blockDim.x) {   // (head, pair)
        const int h = t / 36, i = t % 36;
        const int p = i < 18 ? py : px, s = i < 18 ? i : i - 18;
        const float c = cs[(p * 18 + s) * 2], sn = cs[(p * 18 + s) * 2 + 1];
        const size_t o = ((size_t) h * Npad + n) * 80;
        if (live) {
            float x0 = r[h * 72 + i], x1 = r[h * 72 + i + 36];
            Qh[o + i] = (_Float16) (x0 * c - x1 * sn);
            Qh[o + i + 36] = (_Float16) (x0 * sn + x1 * c);
            x0 = r[1152 + h * 72 + i]; x1 = r[1152 + h * 72 + i + 36];
            Kh[o + i] = (_Float16) (x0 * c - x1 * sn);
            Kh[o + i + 36] = (_Float16) (x0 * sn + x1 * c);
        } else {
            Qh[o + i] = Qh[o + i + 36] = Kh[o + i] = Kh[o + i + 36] = (_Float16) 0.f;
        }
    }
    for (int t = threadIdx.x; t < 16 * 72; t += blockDim.x) {
        const int h = t / 72, d = t % 72;
        Vt[((size_t) h * 80 + d) * Npad + n] = live ? (_Float16) r[2304 + h * 72 + d] : (_Float16) 0.f;
    }
}

// ------------------------------------------------------------------------------------------------ attention
// Non-causal flash attention, head dim 72 (padded 80).  grid (ceil(N / 64), 16), block 128 = 4 waves x 16 queries.
// v0: K and V read straight from global memory (L1/L2 shared by the block's waves); 32 keys per step.
__global__ void __launch_bounds__(128) k_fa(const _Float16* __restrict__ Qh, const _Float16* __restrict__ Kh,
                                            const _Float16* __restrict__ Vt, uint16_t* __restrict__ out, int N, int Npad,
                                            float scale) {
    const int h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int q = blockIdx.x * 64 + w * 16 + l16;
    const _Float16* qb = Qh + ((size_t) h * Npad + min(q, Npad - 1)) * 80;
    h16 qf[5];
#pragma unroll
    for (int ds = 0; ds < 5; ++ds) qf[ds] = *(const h16*) (qb + ds * 16);
    const _Float16* kb = Kh + (size_t) h * Npad * 80;
    const _Float16* vb = Vt + (size_t) h * 80 * Npad;
    f8 o[5];
#pragma unroll
    for (int dt = 0; dt < 5; ++dt) o[dt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = -INFINITY, l_run = 0.f;
    for (int base = 0; base < N; base += 32) {
        f8 s[2] = {f8{0, 0, 0, 0, 0, 0, 0, 0}, f8{0, 0, 0, 0, 0, 0, 0, 0}};
#pragma unroll
        for (int ds = 0; ds < 5; ++ds)
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const h16 a = *(const h16*) (kb + (size_t) (base + kt * 16 + l16) * 80 + ds * 16);
                s[kt] = mma_f16(a, qf[ds], s[kt]);
            }
        float mx = -INFINITY;
        const bool tail = base + 32 > N;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v = s[kt][e] * scale;
                if (tail && base + kt * 16 + 2 * e + hi >= N) v = -INFINITY;
                s[kt][e] = v;
                mx = fmaxf(mx, v);
            }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float mn = fmaxf(m_run, mx);
        const float alpha = m_run == -INFINITY ? 0.f : expf(m_run - mn);
        float ls = 0.f;
        h16 pb[2];
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            _Float16 ph[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = s[kt][e] == -INFINITY ? 0.f : expf(s[kt][e] - mn);
                ls += p;
                ph[e] = (_Float16) p;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                union { _Float16 hh[2]; int i; } own, par;
                own.hh[0] = ph[2 * m];
                own.hh[1] = ph[2 * m + 1];
                par.i = __shfl_xor(own.i, 16, 32);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = 2 * m + e;
                    pb[kt][2 * i] = hi ? par.hh[e] : own.hh[e];
                    pb[kt][2 * i + 1] = hi ? own.hh[e] : par.hh[e];
                }
            }
        }
        ls += __shfl_xor(ls, 16, 32);
        l_run = l_run * alpha + ls;
        m_run = mn;
#pragma unroll
        for (int dt = 0; dt < 5; ++dt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) o[dt][e] *= alpha;
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const h16 a = *(const h16*) (vb + (size_t) (dt * 16 + l16) * Npad + base + kt * 16);
                o[dt] = mma_f16(a, pb[kt], o[dt]);
            }
        }
    }
    if (q >= N) return;
    const float inv = 1.0f / l_run;
    uint16_t* dst = out + (size_t) q * 1152 + h * 72;
#pragma unroll
    for (int dt = 0; dt < 5; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = dt * 16 + 2 * e + hi;
            if (d < 72) dst[d] = f2bf(o[dt][e] * inv);
        }
}

// ------------------------------------------------------------------------------------------------ reference attention
// f32 everywhere (diagnostic, VIT_ATTN_REF=1): block (query, head), 128 threads. qkv f32 rows, rope applied on the fly.
__global__ void __launch_bounds__(128) k_attn_ref(const float* __restrict__ qkv, const float* __restrict__ cs, int gx,
                                                  int N, float scale, uint16_t* __restrict__ out) {
    const int q = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __shared__ float qs[72];
    __shared__ float red[128 * 73];
    auto rot = [&](int n, const float* r, float* dst) {   // rope one 72-vector
        const int wb = gx / 2, dx = n & 1, dy = (n >> 1) & 1, b = n >> 2;
        const int px = 2 * (b % wb) + dx, py = 2 * (b / wb) + dy;
        for (int i = 0; i < 36; ++i) {
            const int p = i < 18 ? py : px, s = i < 18 ? i : i - 18;
            const float c = cs[(p * 18 + s) * 2], sn = cs[(p * 18 + s) * 2 + 1];
            dst[i] = r[i] * c - r[i + 36] * sn;
            dst[i + 36] = r[i] * sn + r[i + 36] * c;
        }
    };
    if (tid == 0) rot(q, qkv + (size_t) q * 3456 + h * 72, qs);
    __syncthreads();
    float m = -INFINITY, l = 0.f, acc[72];
    for (int d = 0; d < 72; ++d) acc[d] = 0.f;
    float kr[72];
    for (int k = tid; k < N; k += 128) {
        rot(k, qkv + (size_t) k * 3456 + 1152 + h * 72, kr);
        float s = 0.f;
        for (int d = 0; d < 72; ++d) s += qs[d] * kr[d];
        s *= scale;
        const float mn = fmaxf(m, s), a = expf(m - mn), p = expf(s - mn);
        const float* v = qkv + (size_t) k * 3456 + 2304 + h * 72;
        for (int d = 0; d < 72; ++d) acc[d] = acc[d] * a + p * v[d];
        l = l * a + p;
        m = mn;
    }
    red[tid * 73 + 72] = m;
    __syncthreads();
    float M = -INFINITY;
    for (int t = 0; t < 128; ++t) M = fmaxf(M, red[t * 73 + 72]);
    const float f = m == -INFINITY ? 0.f : expf(m - M);
    __syncthreads();
    for (int d = 0; d < 72; ++d) red[tid * 73 + d] = acc[d] * f;
    red[tid * 73 + 72] = l * f;
    __syncthreads();
    if (tid < 72) {
        float o = 0.f, L = 0.f;
        for (int t = 0; t < 128; ++t) { o += red[t * 73 + tid]; L += red[t * 73 + 72]; }
        out[(size_t) q * 1152 + h * 72 + tid] = f2bf(o / L);
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ launchers
int gemm_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, const float* bias, void* Y, int64_t ldy,
              int M, int N, int K, int epi, hipStream_t s) {
    if (M <= 0 || N % GBN || K % GBK || ldx % 8 || ldw % 8) return -1;
    const dim3 g(N / GBN, (M + GBM - 1) / GBM);
    if (epi == kEpiF32) k_gemm<kEpiF32><<<g, 256, 0, s>>>(X, ldx, W, ldw, bias, Y, ldy, M, N, K);
    else if (epi == kEpiResid) k_gemm<kEpiResid><<<g, 256, 0, s>>>(X, ldx, W, ldw, bias, Y, ldy, M, N, K);
    else if (epi == kEpiGeluBf16) k_gemm<kEpiGeluBf16><<<g, 256, 0, s>>>(X, ldx, W, ldw, bias, Y, ldy, M, N, K);
    else return -1;
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

static bool vit_pix_f16_enabled() {
    // Gate R default: VIT_PIX_F16=1 (opt-out with VIT_PIX_F16=0).
    static const bool pix16 = [] {
        const char* e = std::getenv("VIT_PIX_F16");
        return !e || e[0] != '0';
    }();
    return pix16;
}

int patch_embed(const float* pix, int W, int gx, int gy, float* P, const float* Wp, const float* bias,
                const float* pos_tab, int ns, float* x, hipStream_t s) {
    const int N = gx * gy;
    if (vit_pix_f16_enabled()) k_im2col<true><<<dim3(N, 3), 256, 0, s>>>(pix, W, gx, gy, P);
    else k_im2col<false><<<dim3(N, 3), 256, 0, s>>>(pix, W, gx, gy, P);
    k_patch_gemm<<<dim3(1152 / 64, (N + 63) / 64), 256, 0, s>>>(P, Wp, bias, pos_tab, ns, gx, gy, x, N);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

int patch_embed_u8(const uint8_t* rgb, int W, int gx, int gy, float* P, const float* Wp, const float* bias,
                   const float* pos_tab, int ns, float* x, hipStream_t s) {
    const int N = gx * gy;
    if (vit_pix_f16_enabled()) k_im2col_u8<true><<<dim3(N, 3), 256, 0, s>>>(rgb, W, gx, gy, P);
    else k_im2col_u8<false><<<dim3(N, 3), 256, 0, s>>>(rgb, W, gx, gy, P);
    k_patch_gemm<<<dim3(1152 / 64, (N + 63) / 64), 256, 0, s>>>(P, Wp, bias, pos_tab, ns, gx, gy, x, N);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

int layernorm(const float* x, const float* w, const float* b, uint16_t* y, int N, float eps, hipStream_t s) {
    k_layernorm<<<(N + 7) / 8, 256, 0, s>>>(x, w, b, y, N, eps);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

int rope_split(const float* qkv, const float* cs, int gx, int N, int Npad, _Float16* Qh, _Float16* Kh, _Float16* Vt,
               hipStream_t s) {
    k_rope_split<<<Npad, 256, 0, s>>>(qkv, cs, gx, N, Npad, Qh, Kh, Vt);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

int attention_ref(const float* qkv, const float* cs, int gx, int N, float scale, uint16_t* out, hipStream_t s) {
    k_attn_ref<<<dim3(N, 16), 128, 0, s>>>(qkv, cs, gx, N, scale, out);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

int attention(const _Float16* Qh, const _Float16* Kh, const _Float16* Vt, uint16_t* out, int N, int Npad, float scale,
              hipStream_t s) {
    if (Npad % 32) return -1;
    k_fa<<<dim3((N + 63) / 64, 16), 128, 0, s>>>(Qh, Kh, Vt, out, N, Npad, scale);
    return hipGetLastError() == hipSuccess ? 0 : -2;
}

}  // namespace talus::vision
