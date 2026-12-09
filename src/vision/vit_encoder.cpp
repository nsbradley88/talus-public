// src/vision/vit_encoder.cpp - see vit_encoder.hpp.
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include "vit_encoder.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "talus_vit.h"
#include "vit_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace talus::vision {
namespace {

constexpr int kD = 1152, kH = 16, kDh = 72, kFF = 4304, kFFp = 4352, kQKV = 3 * kD;

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("vit: ") + what + ": " + hipGetErrorString(e));
}
void ckk(int rc, const char* what) {
    if (rc != 0) throw std::runtime_error(std::string("vit: kernel ") + what + " rc " + std::to_string(rc));
}

const strata::TensorInfo& need(const strata::GgufFile& g, const std::string& n, uint32_t type, uint64_t elems) {
    const strata::TensorInfo* t = g.find(n);
    if (!t) throw std::runtime_error("vit: mmproj has no tensor " + n);
    if (t->type != type || t->elements() != elems)
        throw std::runtime_error("vit: tensor " + n + " has type " + t->type_name() + " / " +
                                 std::to_string(t->elements()) + " elements, expected " + std::to_string(elems));
    return *t;
}
int64_t meta_int(const strata::GgufFile& g, const std::string& k) {
    auto it = g.metadata().find(k);
    if (it == g.metadata().end() || !it->second.is_num()) throw std::runtime_error("vit: mmproj lacks " + k);
    return (int64_t) it->second.num();
}
constexpr uint32_t kF32 = 0, kBF16 = 30;

}  // namespace

void* VitEncoder::dev_alloc(size_t bytes, bool weight) {
    void* p = nullptr;
    ck(hipMalloc(&p, bytes), "hipMalloc");
    allocs_.push_back(p);
    (weight ? weight_bytes_ : work_bytes_) += bytes;
    return p;
}

VitEncoder::VitEncoder(const std::string& mmproj, int max_tokens, hipStream_t stream) : s_(stream), max_tok_(max_tokens) {
    if (max_tokens <= 0) throw std::runtime_error("vit: max_tokens must be positive");
    try {
        strata::GgufFile g(mmproj);
        auto pt = g.metadata().find("clip.projector_type");
        if (pt == g.metadata().end() || pt->second.s != "qwen3vl_merger")
            throw std::runtime_error("vit: projector type is not qwen3vl_merger");
        if (meta_int(g, "clip.vision.embedding_length") != kD || meta_int(g, "clip.vision.attention.head_count") != kH ||
            meta_int(g, "clip.vision.feed_forward_length") != kFF || meta_int(g, "clip.vision.patch_size") != 16 ||
            meta_int(g, "clip.vision.spatial_merge_size") != 2)
            throw std::runtime_error("vit: unsupported vision tower shape");
        const int nl = (int) meta_int(g, "clip.vision.block_count");
        n_out_ = (int) meta_int(g, "clip.vision.projection_dim");
        if (n_out_ % 128) throw std::runtime_error("vit: projection_dim not a multiple of 128");
        {
            auto it = g.metadata().find("clip.vision.attention.layer_norm_epsilon");
            if (it != g.metadata().end() && it->second.is_num()) eps_ = (float) it->second.num();
        }
        auto up = [&](const std::string& n, uint32_t type, uint64_t elems) -> void* {
            const auto& t = need(g, n, type, elems);
            const size_t bytes = elems * (type == kBF16 ? 2 : 4);
            void* d = dev_alloc(bytes, true);
            ck(hipMemcpy(d, g.tensor_data(t), bytes, hipMemcpyHostToDevice), "upload");
            return d;
        };
        L_.resize(nl);
        std::vector<uint16_t> pad;
        for (int il = 0; il < nl; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            Layer& l = L_[il];
            l.ln1_w = (float*) up(p + "ln1.weight", kF32, kD); l.ln1_b = (float*) up(p + "ln1.bias", kF32, kD);
            l.ln2_w = (float*) up(p + "ln2.weight", kF32, kD); l.ln2_b = (float*) up(p + "ln2.bias", kF32, kD);
            l.qkv_w = (uint16_t*) up(p + "attn_qkv.weight", kBF16, (uint64_t) kQKV * kD);
            l.qkv_b = (float*) up(p + "attn_qkv.bias", kF32, kQKV);
            l.o_w = (uint16_t*) up(p + "attn_out.weight", kBF16, (uint64_t) kD * kD);
            l.o_b = (float*) up(p + "attn_out.bias", kF32, kD);
            // FFN padded 4304 -> 4352: zero rows in up (+ zero bias: gelu(0) = 0), zero columns in down
            {
                const auto& t = need(g, p + "ffn_up.weight", kBF16, (uint64_t) kFF * kD);
                pad.assign((size_t) kFFp * kD, 0);
                std::memcpy(pad.data(), g.tensor_data(t), (size_t) kFF * kD * 2);
                l.up_w = (uint16_t*) dev_alloc(pad.size() * 2, true);
                ck(hipMemcpy(l.up_w, pad.data(), pad.size() * 2, hipMemcpyHostToDevice), "upload up");
                const auto& tb = need(g, p + "ffn_up.bias", kF32, kFF);
                std::vector<float> b(kFFp, 0.f);
                std::memcpy(b.data(), g.tensor_data(tb), kFF * 4);
                l.up_b = (float*) dev_alloc(kFFp * 4, true);
                ck(hipMemcpy(l.up_b, b.data(), kFFp * 4, hipMemcpyHostToDevice), "upload up_b");
            }
            {
                const auto& t = need(g, p + "ffn_down.weight", kBF16, (uint64_t) kD * kFF);
                pad.assign((size_t) kD * kFFp, 0);
                const uint16_t* src = (const uint16_t*) g.tensor_data(t);
                for (int r = 0; r < kD; ++r) std::memcpy(&pad[(size_t) r * kFFp], src + (size_t) r * kFF, kFF * 2);
                l.down_w = (uint16_t*) dev_alloc(pad.size() * 2, true);
                ck(hipMemcpy(l.down_w, pad.data(), pad.size() * 2, hipMemcpyHostToDevice), "upload down");
            }
            l.down_b = (float*) up(p + "ffn_down.bias", kF32, kD);
        }
        post_w_ = (float*) up("v.post_ln.weight", kF32, kD);
        post_b_ = (float*) up("v.post_ln.bias", kF32, kD);
        mm0_w_ = (uint16_t*) up("mm.0.weight", kBF16, (uint64_t) 4 * kD * 4 * kD);
        mm0_b_ = (float*) up("mm.0.bias", kF32, 4 * kD);
        mm2_w_ = (uint16_t*) up("mm.2.weight", kBF16, (uint64_t) n_out_ * 4 * kD);
        mm2_b_ = (float*) up("mm.2.bias", kF32, n_out_);
        patch_b_ = (float*) up("v.patch_embd.bias", kF32, kD);
        {   // still image: both temporal kernels see the same frame, so one kernel W0 + W1
            const auto& t0 = need(g, "v.patch_embd.weight", kF32, (uint64_t) kD * 768);
            const auto& t1 = need(g, "v.patch_embd.weight.1", kF32, (uint64_t) kD * 768);
            std::vector<float> w((size_t) kD * 768);
            const float *a = (const float*) g.tensor_data(t0), *b = (const float*) g.tensor_data(t1);
            for (size_t i = 0; i < w.size(); ++i) w[i] = a[i] + b[i];
            patch_w_ = (float*) dev_alloc(w.size() * 4, true);
            ck(hipMemcpy(patch_w_, w.data(), w.size() * 4, hipMemcpyHostToDevice), "upload patch");
        }
        {
            const strata::TensorInfo* t = g.find("v.position_embd.weight");
            if (!t || t->type != kF32 || t->elements() % kD) throw std::runtime_error("vit: bad v.position_embd.weight");
            const int64_t np = (int64_t) (t->elements() / kD);
            ns_ = (int) std::lround(std::sqrt((double) np));
            if ((int64_t) ns_ * ns_ != np) throw std::runtime_error("vit: position table is not square");
            pos_ = (float*) up("v.position_embd.weight", kF32, (uint64_t) np * kD);
        }
    } catch (...) {
        for (void* p : allocs_) (void) hipFree(p);
        allocs_.clear();
        throw;
    }
    // work buffers for max_tokens
    max_n_ = 4 * max_tok_;
    const int npad = (max_n_ + 63) / 64 * 64;
    x_ = (float*) dev_alloc((size_t) max_n_ * kD * 4, false);
    qkv_ = (float*) dev_alloc((size_t) max_n_ * kQKV * 4, false);
    P_ = (float*) dev_alloc((size_t) max_n_ * 768 * 4, false);
    h_ = (uint16_t*) dev_alloc((size_t) max_n_ * kD * 2, false);
    att_ = (uint16_t*) dev_alloc((size_t) max_n_ * kD * 2, false);
    up_ = (uint16_t*) dev_alloc((size_t) max_n_ * kFFp * 2, false);
    mmh_ = (uint16_t*) dev_alloc((size_t) max_tok_ * 4 * kD * 2, false);
    const size_t qk = (size_t) kH * npad * 80;
    Qh_ = (_Float16*) dev_alloc(qk * 2, false);
    Kh_ = (_Float16*) dev_alloc(qk * 2, false);
    Vt_ = (_Float16*) dev_alloc(qk * 2, false);
    ck(hipMemset(Qh_, 0, qk * 2), "memset");   // head-dim padding 72..79 stays zero forever
    ck(hipMemset(Kh_, 0, qk * 2), "memset");
    ck(hipMemset(Vt_, 0, qk * 2), "memset");
    // vision M-RoPE table for positions 0 .. max side, exactly as ggml_mrope_cache_init (theta *= theta_scale in f32)
    cs_npos_ = max_n_ / 2 + 1;
    {
        std::vector<float> cs((size_t) cs_npos_ * 18 * 2);
        const float ts = powf(10000.0f, -2.0f / 36.0f);
        for (int p = 0; p < cs_npos_; ++p) {
            float th = (float) p;
            for (int s = 0; s < 18; ++s) {
                cs[((size_t) p * 18 + s) * 2] = cosf(th);
                cs[((size_t) p * 18 + s) * 2 + 1] = sinf(th);
                th *= ts;
            }
        }
        cs_ = (float*) dev_alloc(cs.size() * 4, false);
        ck(hipMemcpy(cs_, cs.data(), cs.size() * 4, hipMemcpyHostToDevice), "upload rope table");
    }
    {
        const char* r = std::getenv("VIT_ATTN_REF");
        attn_ref_ = r && r[0] == '1';
        const char* a = std::getenv("VIT_DUMP_ALL");
        dump_all_ = a && a[0] == '1';
        const char* f = std::getenv("VIT_FORCE");
        force_ = f ? f : "";
        const char* fo = std::getenv("VIT_FORCE_ONLY");   // comma list of stage kinds; unset = all
        force_only_ = fo ? fo : "";
        const char* ml = std::getenv("VIT_FORCE_MAXL");   // force only stages of layers <= this (then run free)
        force_maxl_ = ml ? std::atoi(ml) : -1;
        const char* m = std::getenv("VIT_FORCE_MERGER");
        force_merger_ = m && m[0] == '1';
    }
    ck(hipDeviceSynchronize(), "load sync");
}

void VitEncoder::dump_f32(const char* name, const float* d, int rows, int cols) {
    if (dump_.empty()) return;
    std::vector<float> h((size_t) rows * cols);
    ck(hipStreamSynchronize(s_), "dump sync");
    ck(hipMemcpy(h.data(), d, h.size() * 4, hipMemcpyDeviceToHost), "dump d2h");
    FILE* f = std::fopen((dump_ + "." + name + ".t").c_str(), "wb");
    if (!f) return;
    const int32_t ne[4] = {cols, rows, 1, 1};
    std::fwrite(ne, 4, 4, f);
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
}

void VitEncoder::dump_bf16(const char* name, const uint16_t* d, int rows, int cols) {
    if (dump_.empty()) return;
    std::vector<uint16_t> b((size_t) rows * cols);
    ck(hipStreamSynchronize(s_), "dump sync");
    ck(hipMemcpy(b.data(), d, b.size() * 2, hipMemcpyDeviceToHost), "dump d2h");
    std::vector<float> h(b.size());
    for (size_t i = 0; i < b.size(); ++i) {
        const uint32_t u = (uint32_t) b[i] << 16;
        std::memcpy(&h[i], &u, 4);
    }
    FILE* f = std::fopen((dump_ + "." + name + ".t").c_str(), "wb");
    if (!f) return;
    const int32_t ne[4] = {cols, rows, 1, 1};
    std::fwrite(ne, 4, 4, f);
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
}

// talus#86 stage diagnosis (env, parity only): VIT_DUMP_ALL=1 dumps every layer's sub-stages (with --dump);
// VIT_FORCE=<prefix> loads the golden's f32 stage files (<prefix>.<name>.t, vhip-dump --stages) after each dump point
// (residual stream f32; LayerNorm and attention outputs as bf16 RNE, what ggml's BF16 matmul rounds them to): teacher
// forcing, so every stage's dump measures only the step that produced it, from the golden's own input; VIT_FORCE_MERGER=1 also feeds bf16(golden norm_b-27) / bf16(golden ffn_gelu) to
// the two merger GEMMs. A missing file throws.
bool VitEncoder::force_kind(const char* name) const {
    std::string k = name;
    const size_t dash = k.rfind('-');
    if (dash != std::string::npos && k.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
        if (force_maxl_ >= 0 && std::atoi(k.c_str() + dash + 1) > force_maxl_) return false;   // VIT_FORCE_MAXL
        k = k.substr(0, dash);
    }
    if (force_only_.empty()) return true;
    return ("," + force_only_ + ",").find("," + k + ",") != std::string::npos;
}
bool VitEncoder::force_f32(const char* name, float* d, int rows, int cols) {
    if (force_.empty() || !force_kind(name)) return false;
    const std::string p = force_ + "." + name + ".t";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) throw std::runtime_error("vit force: cannot open " + p);
    int32_t ne[4];
    std::vector<float> h((size_t) rows * cols);
    const bool ok = std::fread(ne, 4, 4, f) == 4 && ne[0] == cols && (int64_t) ne[1] * ne[2] * ne[3] == rows &&
                    std::fread(h.data(), 4, h.size(), f) == h.size();
    std::fclose(f);
    if (!ok) throw std::runtime_error("vit force: bad shape or short file " + p);
    ck(hipStreamSynchronize(s_), "force sync");
    ck(hipMemcpy(d, h.data(), h.size() * 4, hipMemcpyHostToDevice), "force h2d");
    return true;
}
bool VitEncoder::force_bf16(const char* name, uint16_t* d, int rows, int cols, int ld) {
    if (force_.empty() || !force_kind(name)) return false;
    const std::string p = force_ + "." + name + ".t";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) throw std::runtime_error("vit force: cannot open " + p);
    int32_t ne[4];
    std::vector<float> h((size_t) rows * cols);
    const bool ok = std::fread(ne, 4, 4, f) == 4 && ne[0] == cols && (int64_t) ne[1] * ne[2] * ne[3] == rows &&
                    std::fread(h.data(), 4, h.size(), f) == h.size();
    std::fclose(f);
    if (!ok) throw std::runtime_error("vit force: bad shape or short file " + p);
    std::vector<uint16_t> b((size_t) rows * ld, 0);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {   // RNE, as ggml's f32 -> bf16 (finite inputs)
            uint32_t u;
            std::memcpy(&u, &h[(size_t) r * cols + c], 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            b[(size_t) r * ld + c] = (uint16_t) (u >> 16);
        }
    ck(hipStreamSynchronize(s_), "force sync");
    ck(hipMemcpy(d, b.data(), b.size() * 2, hipMemcpyHostToDevice), "force h2d");
    return true;
}

VitEncoder::~VitEncoder() {
    for (void* p : allocs_) (void) hipFree(p);
}

void VitEncoder::encode(const float* pix, int gx, int gy, float* out, VitTimings* tm) {
    encode_impl(pix, nullptr, gx, gy, out, s_, tm);
}

void VitEncoder::encode_f32(const float* pix, int gx, int gy, float* out, hipStream_t stream, VitTimings* tm) {
    encode_impl(pix, nullptr, gx, gy, out, stream, tm);
}

void VitEncoder::encode_u8(const uint8_t* rgb, int gx, int gy, float* out, hipStream_t stream, VitTimings* tm) {
    encode_impl(nullptr, rgb, gx, gy, out, stream, tm);
}

void VitEncoder::encode_impl(const float* pix_f32, const uint8_t* rgb_u8, int gx, int gy, float* out, hipStream_t s,
                             VitTimings* tm) {
    const int N = gx * gy;
    if (gx < 2 || gy < 2 || gx % 2 || gy % 2 || N > max_n_ || std::max(gx, gy) >= cs_npos_)
        throw std::runtime_error("vit: grid " + std::to_string(gx) + "x" + std::to_string(gy) + " outside the reservation");
    const hipStream_t prev_s = s_;
    s_ = s;
    struct StreamRestore {
        hipStream_t& slot;
        hipStream_t prev;
        ~StreamRestore() { slot = prev; }
    } restore_s{s_, prev_s};

    const int npad = (N + 63) / 64 * 64;
    hipEvent_t ev[5] = {};
    if (tm)
        for (auto& e : ev) ck(hipEventCreate(&e), "event");
    if (tm) ck(hipEventRecord(ev[0], s), "rec");
    if (rgb_u8 != nullptr) {
        ckk(patch_embed_u8(rgb_u8, 16 * gx, gx, gy, P_, patch_w_, patch_b_, pos_, ns_, x_, s), "patch_u8");
    } else {
        ckk(patch_embed(pix_f32, 16 * gx, gx, gy, P_, patch_w_, patch_b_, pos_, ns_, x_, s), "patch");
    }
    if (tm) ck(hipEventRecord(ev[1], s), "rec");
    dump_f32("inp_pos_emb", x_, N, kD);
    float attn_ms = 0;
    int il = 0;
    const float scale = 1.0f / sqrtf((float) kDh);
    for (const Layer& l : L_) {
        const std::string sfx = "-" + std::to_string(il);
        const bool dl = dump_all_ || il == 0 || il == 13 || il == 26;
        if (!dump_.empty()) force_f32(il == 0 ? "inp_pos_emb" : ("layer_out-" + std::to_string(il - 1)).c_str(), x_, N, kD);
        ckk(layernorm(x_, l.ln1_w, l.ln1_b, h_, N, eps_, s), "ln1");
        if (dump_all_) dump_bf16(("ln1" + sfx).c_str(), h_, N, kD);
        if (!dump_.empty()) force_bf16(("ln1" + sfx).c_str(), h_, N, kD, kD);
        ckk(gemm_bf16(h_, kD, l.qkv_w, kD, l.qkv_b, qkv_, kQKV, N, kQKV, kD, kEpiF32, s), "qkv");
        ckk(rope_split(qkv_, cs_, gx, N, npad, Qh_, Kh_, Vt_, s), "rope");
        hipEvent_t a0 = nullptr, a1 = nullptr;
        if (tm) { ck(hipEventCreate(&a0), "ev"); ck(hipEventCreate(&a1), "ev"); ck(hipEventRecord(a0, s), "rec"); }
        if (attn_ref_) ckk(attention_ref(qkv_, cs_, gx, N, scale, att_, s), "attn_ref");
        else ckk(attention(Qh_, Kh_, Vt_, att_, N, npad, scale, s), "attn");
        if (tm) {
            ck(hipEventRecord(a1, s), "rec");
            ck(hipEventSynchronize(a1), "sync");
            float ms = 0;
            ck(hipEventElapsedTime(&ms, a0, a1), "elapsed");
            attn_ms += ms;
            (void) hipEventDestroy(a0); (void) hipEventDestroy(a1);
        }
        if (dump_all_) dump_bf16(("kqv_out" + sfx).c_str(), att_, N, kD);
        if (!dump_.empty()) force_bf16(("kqv_out" + sfx).c_str(), att_, N, kD, kD);
        ckk(gemm_bf16(att_, kD, l.o_w, kD, l.o_b, x_, kD, N, kD, kD, kEpiResid, s), "o");
        if (dump_all_) dump_f32(("ffn_inp" + sfx).c_str(), x_, N, kD);
        if (!dump_.empty()) force_f32(("ffn_inp" + sfx).c_str(), x_, N, kD);
        ckk(layernorm(x_, l.ln2_w, l.ln2_b, h_, N, eps_, s), "ln2");
        if (dump_all_) dump_bf16(("ffn_inp_normed" + sfx).c_str(), h_, N, kD);
        if (!dump_.empty()) force_bf16(("ffn_inp_normed" + sfx).c_str(), h_, N, kD, kD);
        ckk(gemm_bf16(h_, kD, l.up_w, kD, l.up_b, up_, kFFp, N, kFFp, kD, kEpiGeluBf16, s), "up");
        ckk(gemm_bf16(up_, kFFp, l.down_w, kFFp, l.down_b, x_, kD, N, kD, kFFp, kEpiResid, s), "down");
        if (dl) dump_f32(("layer_out" + sfx).c_str(), x_, N, kD);
        ++il;
    }
    if (tm) ck(hipEventRecord(ev[2], s), "rec");
    if (!dump_.empty()) force_f32("layer_out-26", x_, N, kD);
    ckk(layernorm(x_, post_w_, post_b_, h_, N, eps_, s), "post_ln");
    dump_bf16("norm_b-27", h_, N, kD);
    // merger: 4 consecutive rows (one 2x2 block) = one 4608 input row
    if (!dump_.empty() && force_merger_) force_bf16("norm_b-27", h_, N, kD, kD);
    ckk(gemm_bf16(h_, 4 * kD, mm0_w_, 4 * kD, mm0_b_, mmh_, 4 * kD, N / 4, 4 * kD, 4 * kD, kEpiGeluBf16, s), "mm0");
    if (dump_all_) dump_bf16("ffn_gelu", mmh_, N / 4, 4 * kD);
    if (!dump_.empty() && force_merger_) force_bf16("ffn_gelu", mmh_, N / 4, 4 * kD, 4 * kD);
    ckk(gemm_bf16(mmh_, 4 * kD, mm2_w_, 4 * kD, mm2_b_, out, n_out_, N / 4, n_out_, 4 * kD, kEpiF32, s), "mm2");
    if (tm) {
        ck(hipEventRecord(ev[3], s), "rec");
        ck(hipEventSynchronize(ev[3]), "sync");
        ck(hipEventElapsedTime(&tm->patch_ms, ev[0], ev[1]), "el");
        ck(hipEventElapsedTime(&tm->layers_ms, ev[1], ev[2]), "el");
        ck(hipEventElapsedTime(&tm->merger_ms, ev[2], ev[3]), "el");
        ck(hipEventElapsedTime(&tm->total_ms, ev[0], ev[3]), "el");
        tm->attn_ms = attn_ms;
        for (auto& e : ev)
            if (e) (void) hipEventDestroy(e);
    }
}

}  // namespace talus::vision

struct talus_vit_ctx {
    talus::vision::VitEncoder enc;
    talus_vit_ctx(const std::string& mmproj, int max_tokens, hipStream_t stream) : enc(mmproj, max_tokens, stream) {}
};

static void vit_write_err(char* buf, size_t cap, const char* msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

#define TALUS_VIT_API __attribute__((visibility("default")))

extern "C" {

TALUS_VIT_API talus_vit_ctx_t* talus_vit_create(const char* mmproj_path, int32_t max_tokens, void* stream,
                                                char* err_buf, size_t err_cap) {
    if (!mmproj_path || !mmproj_path[0]) {
        vit_write_err(err_buf, err_cap, "vit: mmproj_path is empty");
        return nullptr;
    }
    if (max_tokens <= 0) {
        vit_write_err(err_buf, err_cap, "vit: max_tokens must be positive");
        return nullptr;
    }
    try {
        return new talus_vit_ctx(std::string(mmproj_path), (int) max_tokens, (hipStream_t) stream);
    } catch (const std::exception& e) {
        vit_write_err(err_buf, err_cap, e.what());
        return nullptr;
    } catch (...) {
        vit_write_err(err_buf, err_cap, "vit: unknown exception in create");
        return nullptr;
    }
}

TALUS_VIT_API int talus_vit_info(const talus_vit_ctx_t* ctx, talus_vit_info_t* out_info) {
    if (!ctx || !out_info) return -1;
    out_info->n_embd_out = ctx->enc.n_embd_out();
    out_info->max_tokens = ctx->enc.max_tokens();
    out_info->patch_size = 16;
    out_info->spatial_merge = 2;
    out_info->weight_bytes = (uint64_t) ctx->enc.weight_bytes();
    out_info->work_bytes = (uint64_t) ctx->enc.work_bytes();
    return 0;
}

TALUS_VIT_API int talus_vit_encode(talus_vit_ctx_t* ctx, const uint8_t* rgb_dev, int32_t gx, int32_t gy,
                                   float* out_dev, void* stream, char* err_buf, size_t err_cap) {
    if (!ctx || !rgb_dev || !out_dev) {
        vit_write_err(err_buf, err_cap, "vit: null argument in talus_vit_encode");
        return -1;
    }
    try {
        ctx->enc.encode_u8(rgb_dev, (int) gx, (int) gy, out_dev, (hipStream_t) stream, nullptr);
        return 0;
    } catch (const std::exception& e) {
        vit_write_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        vit_write_err(err_buf, err_cap, "vit: unknown exception in encode");
        return -1;
    }
}

TALUS_VIT_API int talus_vit_encode_f32(talus_vit_ctx_t* ctx, const float* pix_dev, int32_t gx, int32_t gy,
                                       float* out_dev, void* stream, char* err_buf, size_t err_cap) {
    if (!ctx || !pix_dev || !out_dev) {
        vit_write_err(err_buf, err_cap, "vit: null argument in talus_vit_encode_f32");
        return -1;
    }
    try {
        ctx->enc.encode_f32(pix_dev, (int) gx, (int) gy, out_dev, (hipStream_t) stream, nullptr);
        return 0;
    } catch (const std::exception& e) {
        vit_write_err(err_buf, err_cap, e.what());
        return -1;
    } catch (...) {
        vit_write_err(err_buf, err_cap, "vit: unknown exception in encode_f32");
        return -1;
    }
}

TALUS_VIT_API void talus_vit_destroy(talus_vit_ctx_t* ctx) {
    delete ctx;
}

}  // extern "C"

