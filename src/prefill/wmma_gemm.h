// src/prefill/wmma_gemm.h - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill.
#pragma once

#include <cstdint>

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), fp16 (uint16_t)
/// W: N x K row-major (leading dim K), fp16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream = nullptr);

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), bf16 (uint16_t)
/// W: N x K row-major (leading dim K), bf16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
/// S23 (opt-in STRATA_PF_GEMM=1): Y = beta * Y + X . W^T, FP16 in, FP32 out, beta 0 or 1, K a multiple of 32,
/// T >= 64, N >= 512; the 128 x 256 / 128 x 128 grouped-order WMMA kernel. False (nothing launched) otherwise / off gfx11.
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream = nullptr);
/// The same with row strides ldx >= K and ldw >= K (multiples of 8): a 4 KB-multiple row stride (K 2048 / 4096 /
/// 6144) camps on the memory channels, K + 64 does not (S23 gemm_probe7/8: K 6144 19 -> 35 TFLOPS).
/// S23 (STRATA_PF_HCDOWN=1): lo[t, n] = sum_k X[t, k] Wd[n, k] (n < nd) and inj[t, n] = sum_k X[t, k] Wi[n, k]
/// (n < ni) in one BF16 WMMA GEMM over X (T x K, token stride ldx >= K, a multiple of 8; Wd / Wi row-major, stride
/// K); lo T x nd and inj T x ni, FP32.  K a multiple of 64, T >= 64.  False (nothing launched) otherwise / off gfx11.
#if defined(STRATA_USE_HIP)
bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream = nullptr);
#else
// wmma_gemm.cu is part of the AMD builds only: another build has no such kernel (prefill.cpp then stops with its error)
inline bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                                   int64_t, int64_t, void* = nullptr) { return false; }
#endif
/// S (STRATA_HCD_EXACT=1): Y[t, n] = sum_k X[t, k] W[n, k] for N 320, K 10240 (BF16, FP32 out, X token stride ldx >= K, a
/// multiple of 8), bitwise equal to hipBLASLt solution 1176 / 1177 for that shape (its k order, StaggerU included).
/// False (nothing launched) for any other shape / off gfx11.
// hipBLASLt solutions whose summation order kernel_hcd_exact reproduces bit for bit, by the tuning table's
// (= the runtime's) hipBLASLt version: 1176 / 1177 (100401's MT32x96 / MT96x96, the table the kernel was built on) and
// 1253 (100500's solution for the shape; talus-pf-bench hcd: 0 outputs differ at T 64 .. 16384).
inline bool strata_pf_hcdown_exact_solution(int id, int version) {
    return id == 1176 || id == 1177 || (version == 100500 && id == 1253);
}
bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream = nullptr);
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);

#if defined(STRATA_GEOMETRY_QWEN4_35B)
/// Phase 1 Lever 1 (STRATA_PLE_WMMA): 128 x 256 x 64K BF16 WMMA GEMM (Y = beta * Y + X . W^T, BF16 in, FP32 out).
/// T >= 16, N >= 256, K a multiple of 64, ldx / ldw multiples of 8. False off gfx11 or unsupported shapes.
bool strata_pf_gemm_bf16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                            int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);

#endif  // STRATA_GEOMETRY_QWEN4_35B
/// #11: strata_pf_gemm_f16_ld with W given as GGUF Q8_0 blocks, decoded in the GEMM's loader (no dequantized scratch; X.W^T
/// bitwise the dequant_f16_ld + strata_pf_gemm_f16_ld result). N >= 1024, K a multiple of 64, W 4-byte aligned.
bool strata_pf_gemm_q8_ld(const uint16_t* X, int64_t ldx, const void* Wq8, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                          float beta, void* stream = nullptr);
/// talus#103 DS41: the same with W as GGUF Q6_K blocks (bitwise dequant_f16_ld<Q6_K> + strata_pf_gemm_f16_ld). N >= 1024, K a
/// multiple of 256, W 2-byte aligned.
bool strata_pf_gemm_q6k_ld(const uint16_t* X, int64_t ldx, const void* Wq6, float* Y, int64_t T, int64_t N, int64_t K,
                           int64_t ldy, float beta, void* stream = nullptr);

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream = nullptr);
