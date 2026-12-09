// src/vision/vit_encoder.hpp - native gfx1151 image encoder (Qwen3-VL ViT + merger, Flash-Next / 27B mmproj).
// w3/vision-hip.  Weights and work buffers are allocated once at load for a token cap and stay resident; encode()
// allocates nothing.  The Rust host (talus-vision, D3b) will drive the same C ABI; vit-enc is the parity/bench CLI.
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace talus::vision {

struct VitTimings {
    float patch_ms = 0, layers_ms = 0, attn_ms = 0, merger_ms = 0, total_ms = 0;
};

class VitEncoder {
public:
    // Loads the mmproj (BF16 matrices, F32 rest) to the device and reserves work buffers for up to max_tokens output
    // rows (max patches = 4 * max_tokens).  Throws std::runtime_error on any failure.
    VitEncoder(const std::string& mmproj, int max_tokens, hipStream_t stream);
    ~VitEncoder();
    VitEncoder(const VitEncoder&) = delete;
    VitEncoder& operator=(const VitEncoder&) = delete;

    int n_embd_out() const { return n_out_; }
    int max_tokens() const { return max_tok_; }
    size_t weight_bytes() const { return weight_bytes_; }
    size_t work_bytes() const { return work_bytes_; }

    // pix_dev: normalized f32 RGB interleaved [H][W][3] on the device, W = 16 gx, H = 16 gy, gx and gy even.
    // out_dev: f32 [gx gy / 4][n_embd_out].  timings: optional (adds events and syncs: for benches only).
    void encode(const float* pix_dev, int gx, int gy, float* out_dev, VitTimings* timings = nullptr);
    void encode_f32(const float* pix_dev, int gx, int gy, float* out_dev, hipStream_t stream,
                    VitTimings* timings = nullptr);
    // rgb_dev: raw u8 RGB interleaved [H][W][3] on the device; normalized on-device before patch GEMM.
    void encode_u8(const uint8_t* rgb_dev, int gx, int gy, float* out_dev, hipStream_t stream,
                   VitTimings* timings = nullptr);
    // parity only: when set, encode() also writes <prefix>.<stage>.t (int32 ne0..ne3 + f32) for inp_pos_emb,
    // layer_out-0/13/26 and norm_b-27 (names as llama.cpp's graph), syncing the stream.
    void set_dump_prefix(const std::string& p) { dump_ = p; }

private:
    struct Layer {
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *qkv_b, *o_b, *up_b, *down_b;
        uint16_t *qkv_w, *o_w, *up_w, *down_w;
    };
    hipStream_t s_;
    int max_tok_ = 0, max_n_ = 0, n_out_ = 0, ns_ = 0;
    float eps_ = 1e-6f;
    size_t weight_bytes_ = 0, work_bytes_ = 0;
    std::vector<void*> allocs_;
    std::vector<Layer> L_;
    float *patch_w_ = nullptr, *patch_b_ = nullptr, *pos_ = nullptr, *post_w_ = nullptr, *post_b_ = nullptr;
    uint16_t *mm0_w_ = nullptr, *mm2_w_ = nullptr;
    float *mm0_b_ = nullptr, *mm2_b_ = nullptr;
    // work
    float *x_ = nullptr, *qkv_ = nullptr, *P_ = nullptr, *cs_ = nullptr;
    uint16_t *h_ = nullptr, *att_ = nullptr, *up_ = nullptr, *mmh_ = nullptr;
    _Float16 *Qh_ = nullptr, *Kh_ = nullptr, *Vt_ = nullptr;
    int cs_npos_ = 0;
    bool attn_ref_ = false;   // VIT_ATTN_REF=1: f32 reference attention (diagnostic)
    std::string dump_;
    bool dump_all_ = false, force_merger_ = false;   // talus#86 diagnosis (VIT_DUMP_ALL, VIT_FORCE_MERGER)
    std::string force_;                               // VIT_FORCE: golden stage-file prefix (teacher forcing)
    std::string force_only_;                          // VIT_FORCE_ONLY: stage kinds to force (empty = all)
    int force_maxl_ = -1;                             // VIT_FORCE_MAXL: last layer forced (-1 = all)
    bool force_kind(const char* name) const;
    bool force_f32(const char* name, float* d, int rows, int cols);
    bool force_bf16(const char* name, uint16_t* d, int rows, int cols, int ld);
    void dump_f32(const char* name, const float* d, int rows, int cols);
    void dump_bf16(const char* name, const uint16_t* d, int rows, int cols);
    void encode_impl(const float* pix_f32, const uint8_t* rgb_u8, int gx, int gy, float* out_dev, hipStream_t s,
                     VitTimings* timings);
    void* dev_alloc(size_t bytes, bool weight);
};

}  // namespace talus::vision
