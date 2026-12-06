// include/strata/arch/qwen4exp_caps.hpp - the shapes this build's qwen4exp kernels are COMPILED for.
//
// The model's description comes from its GGUF (strata/core/model_desc.hpp: `describe_model`).  Most of the
// engine reads it at run time.  Some kernels cannot: they are templated on a head size, size shared memory for
// one residual width, or fuse a 512x10 router.  Their constraint is written down HERE, once, and the arch's
// capability check (`qwen4exp_kernel_check` in model_desc.hpp) compares the description against it at load.  A
// model that differs is refused with "the kernels require X", not mis-run.
//
// Rules:
//   * nothing reads these in place of the description where a run-time value works;
//   * every value here is checked against the description (model_desc.hpp), so adding one means adding its check;
//   * the per-kernel `constexpr`s that predate this header (qsa_decode_attn.cu HD/G, fused_gr.cu, native_router.cu,
//     ...) are covered by the same check; folding them in here is a follow-up, not a semantic change.
//
// Header-only and std-only, so CPU tools (strata-gguf, strata-plan) can include it.
#pragma once

#include <cstdint>

namespace strata::arch::qwen4exp {

inline constexpr const char* kArch = "qwen4exp";

// The compiled SHAPE.  The kernels below fix these numbers at compile time, so one build runs one shape:
//   TALUS_QWEN4EXP_SHAPE 0 (default): Qwen3.8-Flash-Next   (n_embd 2560, 48 layers, 512 x 10 experts)
//   TALUS_QWEN4EXP_SHAPE 1          : Qwen4-35B-A3B        (n_embd 2048, 40 layers, 256 x 8 experts)
// CMake: -DTALUS_QWEN4EXP_SHAPE=1 builds the second library (libtalus_kernels.so is then the 35B-A3B one).
#ifndef TALUS_QWEN4EXP_SHAPE
#define TALUS_QWEN4EXP_SHAPE 0
#endif
#if TALUS_QWEN4EXP_SHAPE != 0 && TALUS_QWEN4EXP_SHAPE != 1
#error "TALUS_QWEN4EXP_SHAPE must be 0 (Qwen3.8-Flash-Next) or 1 (Qwen4-35B-A3B)"
#endif
inline constexpr int kShape = TALUS_QWEN4EXP_SHAPE;
inline constexpr const char* kShapeName = kShape == 1 ? "Qwen4-35B-A3B" : "Qwen3.8-Flash-Next";

// residual and hyper-connections (fused_gr.cu, ple.cu, prefill)
inline constexpr int64_t kEmbd = kShape == 1 ? 2048 : 2560;
inline constexpr int64_t kHc = 4;
inline constexpr int64_t kHcLr = kShape == 1 ? 256 : 320;

// Gated DeltaNet (fused_gdn.cu, native_gdn*.cu, verify_kernels.cu: S = 128; prefill's C/ZV/HV)
inline constexpr int64_t kSsmState = 128;
inline constexpr int64_t kSsmKHeads = 16;
inline constexpr int64_t kSsmVHeads = kShape == 1 ? 32 : 48;
inline constexpr int64_t kSsmConv = 4;
inline constexpr int64_t kSsmValueDim = kSsmState * kSsmVHeads;                         // 6144 | 4096
inline constexpr int64_t kSsmConvChannels = 2 * kSsmState * kSsmKHeads + kSsmValueDim;  // 10240 | 8192

// QSA attention and its indexer (qsa_decode_attn.cu / qsa_prompt_attn.cu: HD 256, G = kHead / kHeadKv;
// qsa_select.cu: 4 x 128, block 4; kv_q4.cu: head_dim 256 exactly)
inline constexpr int64_t kHead = kShape == 1 ? 16 : 24;
inline constexpr int64_t kHeadKv = 2;
inline constexpr int64_t kGqa = kHead / kHeadKv;                                         // 12 | 8
inline constexpr int64_t kHeadDim = 256;
inline constexpr int64_t kRot = 64;
inline constexpr int64_t kIdxHeads = 4;
inline constexpr int64_t kIdxDim = 128;
inline constexpr int64_t kIdxBlock = 4;
inline constexpr int64_t kIdxTopK = 2048;
inline constexpr float kRmsEps = 1e-6f;   // every RMSNorm / L2 norm kernel takes this constant

// MoE (native_router.cu kExpertMax -> kExpertUsed, prefill K, moe_mmq.cu 2*kFf/kFf, the canonical Q2_0 CPU kernels)
inline constexpr int64_t kFf = kShape == 1 ? 512 : 640;
inline constexpr int64_t kExpertUsed = kShape == 1 ? 8 : 10;
inline constexpr int64_t kExpertMax = 512;   // the prefill path's per-expert arrays; pruned variants have fewer

// depth: the only one the qwen4exp path (PLE at layer 1, expert profiles, MTP) has been run at
inline constexpr int64_t kLayers = kShape == 1 ? 40 : 48;
inline constexpr int64_t kPleLayer = 1;
inline constexpr int64_t kPleConv = 4;   // the PLE block's causal conv (native_ple_postops.cu)
// PLE: 16 n-gram heads (ngram_size 3 x heads_per_ngram 8 / ...) of kPleHeadDim values each, concatenated to n_embd
inline constexpr int64_t kPleHeads = 16;
inline constexpr int64_t kPleHeadDim = kEmbd / kPleHeads;                                // 160 | 128

}  // namespace strata::arch::qwen4exp
