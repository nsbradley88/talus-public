// src/vision/vit_kernels.hpp - native gfx1151 image encoder kernels (w3/vision-hip).  See vit_kernels.cu.
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace talus::vision {

enum { kEpiF32 = 0, kEpiResid = 1, kEpiGeluBf16 = 2 };

// Y = epi(X W^T + bias): X M x K bf16, W N x K bf16, N % 128 == 0, K % 64 == 0.  kEpiF32 writes f32, kEpiResid adds
// into the f32 Y, kEpiGeluBf16 writes bf16(gelu_fp16(.)) (ggml CPU GELU).  Returns 0, -1 bad shape, -2 launch error.
int gemm_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, const float* bias, void* Y, int64_t ldy,
              int M, int N, int K, int epi, hipStream_t s);
// x[n][1152] = conv16(pix) (Wp = both temporal kernels summed, [1152][768] f32) + bias + bilinear(pos_tab ns x ns);
// n in merge order.  P: scratch f32 [N][768].
int patch_embed(const float* pix, int W, int gx, int gy, float* P, const float* Wp, const float* bias,
                const float* pos_tab, int ns, float* x, hipStream_t s);
// Same as patch_embed, reading raw interleaved u8 RGB pixels [H][W][3] and normalizing on-device:
// (u8 / 255.0f - 0.5f) / 0.5f (+ fp16 rounding when VIT_PIX_F16 != 0, Gate R default).
int patch_embed_u8(const uint8_t* rgb, int W, int gx, int gy, float* P, const float* Wp, const float* bias,
                   const float* pos_tab, int ns, float* x, hipStream_t s);
int layernorm(const float* x, const float* w, const float* b, uint16_t* y, int N, float eps, hipStream_t s);
// cs: [npos][18][2] cos/sin (host-built, ggml_mrope_cache_init order)
int rope_split(const float* qkv, const float* cs, int gx, int N, int Npad, _Float16* Qh, _Float16* Kh, _Float16* Vt,
               hipStream_t s);
// diagnostic f32 attention straight from qkv (rope on the fly); slow
int attention_ref(const float* qkv, const float* cs, int gx, int N, float scale, uint16_t* out, hipStream_t s);
int attention(const _Float16* Qh, const _Float16* Kh, const _Float16* Vt, uint16_t* out, int N, int Npad, float scale,
              hipStream_t s);

}  // namespace talus::vision
