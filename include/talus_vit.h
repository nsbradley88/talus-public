/*
 * talus_vit.h - Native HIP Vision Encoder C ABI exported from libtalus_kernels.so (GH #3).
 *
 * Qwen3-VL ViT + spatial merger (Flash-Next projection_dim=2560, Qwen3.8-27B projection_dim=5120).
 * Gate R numerics default: VIT_PIX_F16=1 (opt-out VIT_PIX_F16=0), BF16 WMMA GEMM + FP32 residual,
 * resident weights and work buffer allocated once at create(). On-device u8 RGB pixel normalization
 * `(u8 / 255.0f - 0.5f) / 0.5f` is fused into patch embedding.
 *
 * Copyright (c) 2026 nsbradley88
 * SPDX-License-Identifier: MIT
 */
#ifndef TALUS_VIT_H
#define TALUS_VIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct talus_vit_ctx talus_vit_ctx_t;

typedef struct talus_vit_info {
    int32_t n_embd_out;    /* merger output width (e.g. 2560 Flash-Next, 5120 Qwen3.8-27B) */
    int32_t max_tokens;    /* max merged output tokens per single image */
    int32_t patch_size;    /* 16 */
    int32_t spatial_merge; /* 2 (unit = 32 px) */
    uint64_t weight_bytes; /* resident device weight allocation in bytes */
    uint64_t work_bytes;   /* resident device work buffer allocation in bytes */
} talus_vit_info_t;

/*
 * Load `mmproj_path` (GGUF qwen3vl_merger) onto the current HIP device and reserve resident work
 * buffers for up to `max_tokens` merged tokens per image. `stream` is a hipStream_t (void*, NULL =
 * default stream). On error returns NULL and writes a NUL-terminated message to `err_buf` if given.
 */
talus_vit_ctx_t* talus_vit_create(const char* mmproj_path,
                                  int32_t max_tokens,
                                  void* stream,
                                  char* err_buf,
                                  size_t err_cap);

/* Query static dimensions and resident byte counts. Returns 0 on success, -1 on invalid args. */
int talus_vit_info(const talus_vit_ctx_t* ctx, talus_vit_info_t* out_info);

/*
 * Encode one resized image on `stream` (hipStream_t as void*, NULL = default stream).
 *   `rgb_dev`: device pointer to interleaved u8 RGB [H][W][3], W = 16*gx, H = 16*gy, gx/gy even >= 2.
 *              Normalized on-device via `(u8 / 255.0f - 0.5f) / 0.5f` (+ fp16 rounding per Gate R).
 *   `out_dev`: device pointer to output f32 [(gx/2)*(gy/2)][n_embd_out] in merge order.
 * Returns 0 on success, -1 on error (writing message to `err_buf` if provided).
 */
int talus_vit_encode(talus_vit_ctx_t* ctx,
                     const uint8_t* rgb_dev,
                     int32_t gx,
                     int32_t gy,
                     float* out_dev,
                     void* stream,
                     char* err_buf,
                     size_t err_cap);

/*
 * Same as talus_vit_encode, taking pre-normalized f32 RGB [H][W][3] on device (for parity tools).
 */
int talus_vit_encode_f32(talus_vit_ctx_t* ctx,
                         const float* pix_dev,
                         int32_t gx,
                         int32_t gy,
                         float* out_dev,
                         void* stream,
                         char* err_buf,
                         size_t err_cap);

/* Free all resident device buffers and destroy `ctx`. Safe to call with NULL. */
void talus_vit_destroy(talus_vit_ctx_t* ctx);

#ifdef __cplusplus
}
#endif

#endif /* TALUS_VIT_H */
