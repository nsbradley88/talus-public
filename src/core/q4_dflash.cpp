// src/core/q4_dflash.cpp - Qwen4-35B-A3B DFlash2 block-parallel speculative drafter (Talus 2.0).
#include "strata/core/q4_dflash.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "../qwen35/q36_dflash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace strata::core {
namespace {

constexpr int kGgmlTypeQ4_0 = 2;
constexpr int kGgmlTypeQ8_0 = 8;

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 float32 -> float16 (round-to-nearest-even)
inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7c00u);                          // Inf
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);  // underflow to 0
        const uint32_t shift = 125u - (abs_x >> 23);
        const uint32_t mant = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t rounded = (mant + ((1u << (shift - 1u)) - 1u) + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = abs_x & 0x007fffffu;
    const uint32_t rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    return static_cast<uint16_t>(sign | (exp + (rounded >> 13)));
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {   // subnormal: normalise
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            u = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Requantize one row of GGUF Q8_0 blocks (34 B / 32 values) to Q4_0 blocks (18 B / 32), the pack_q4_0_row rule.
void q8_0_row_to_q4_0(const uint8_t* src, uint8_t* dst, int n_in) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* in = src + static_cast<size_t>(b) * 34;
        uint16_t hd;
        std::memcpy(&hd, in, 2);
        const float d8 = fp16_to_f32(hd);
        const int8_t* q8 = reinterpret_cast<const int8_t*>(in + 2);
        float vals[32];
        float amax = 0.0f, max_v = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = d8 * static_cast<float>(q8[i]);
            if (std::fabs(vals[i]) > amax) { amax = std::fabs(vals[i]); max_v = vals[i]; }
        }
        const float d = max_v / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h4 = f32_to_fp16(d);
        uint8_t* out = dst + static_cast<size_t>(b) * 18;
        std::memcpy(out, &h4, 2);
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, std::max(0, static_cast<int>(vals[j] * id + 8.5f)));
            const int q1 = std::min(15, std::max(0, static_cast<int>(vals[j + 16] * id + 8.5f)));
            out[2 + j] = static_cast<uint8_t>((q0 & 0x0f) | (q1 << 4));
        }
    }
}

// Pack one row of `n_in` BF16 values into GGUF Q4_0 blocks (18 bytes per 32 values: fp16 d + 16 packed nibbles).
void pack_q4_0_row(const uint16_t* src, uint8_t* dst, int n_in) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        float max_v = 0.0f;
        const uint16_t* s = src + b * 32;
        for (int i = 0; i < 32; ++i) {
            const float v = bf16_to_f32(s[i]);
            vals[i] = v;
            const float av = std::fabs(v);
            if (av > amax) {
                amax = av;
                max_v = v;
            }
        }
        const float d = max_v / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t hd = f32_to_fp16(d);
        uint8_t* out = dst + static_cast<size_t>(b) * 18;
        std::memcpy(out, &hd, 2);
        uint8_t* qs = out + 2;
        for (int j = 0; j < 16; ++j) {
            const int q0 = std::min(15, std::max(0, static_cast<int>(vals[j] * id + 8.5f)));
            const int q1 = std::min(15, std::max(0, static_cast<int>(vals[j + 16] * id + 8.5f)));
            qs[j] = static_cast<uint8_t>((q0 & 0x0f) | (q1 << 4));
        }
    }
}

// Pack one row of `n_in` BF16 values into GGUF Q8_0 blocks (34 bytes per 32 values: fp16 d + 32 int8).
void pack_q8_0_row(const uint16_t* src, uint8_t* dst, int n_in) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        const uint16_t* s = src + b * 32;
        for (int i = 0; i < 32; ++i) {
            const float v = bf16_to_f32(s[i]);
            vals[i] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t hd = f32_to_fp16(d);
        uint8_t* out = dst + static_cast<size_t>(b) * 34;
        std::memcpy(out, &hd, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int i = 0; i < 32; ++i) {
            const int q = static_cast<int>(std::lround(vals[i] * id));
            qs[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

struct SafeTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

// Minimal JSON string/object parser tailored to safetensors headers.
bool parse_safetensors_header(const std::string& hdr, std::unordered_map<std::string, SafeTensorInfo>& out,
                              std::string& err) {
    size_t p = 0;
    const size_t N = hdr.size();
    auto skip_ws = [&] {
        while (p < N && (hdr[p] == ' ' || hdr[p] == '\t' || hdr[p] == '\n' || hdr[p] == '\r')) ++p;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (p >= N || hdr[p] != '"') return false;
        ++p;
        s.clear();
        while (p < N && hdr[p] != '"') {
            if (hdr[p] == '\\' && p + 1 < N) {
                ++p;
                s.push_back(hdr[p++]);
            } else {
                s.push_back(hdr[p++]);
            }
        }
        if (p >= N || hdr[p] != '"') return false;
        ++p;
        return true;
    };
    auto parse_u64 = [&](uint64_t& v) -> bool {
        skip_ws();
        if (p >= N || (hdr[p] < '0' || hdr[p] > '9')) return false;
        v = 0;
        while (p < N && hdr[p] >= '0' && hdr[p] <= '9') {
            v = v * 10 + static_cast<uint64_t>(hdr[p++] - '0');
        }
        return true;
    };
    std::function<bool()> skip_val;
    skip_val = [&]() -> bool {
        skip_ws();
        if (p >= N) return false;
        if (hdr[p] == '"') {
            std::string tmp;
            return parse_str(tmp);
        }
        if (hdr[p] == '{') {
            ++p;
            skip_ws();
            if (p < N && hdr[p] == '}') { ++p; return true; }
            while (p < N) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= N || hdr[p] != ':') return false;
                ++p;
                if (!skip_val()) return false;
                skip_ws();
                if (p < N && hdr[p] == ',') { ++p; continue; }
                if (p < N && hdr[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (hdr[p] == '[') {
            ++p;
            skip_ws();
            if (p < N && hdr[p] == ']') { ++p; return true; }
            while (p < N) {
                if (!skip_val()) return false;
                skip_ws();
                if (p < N && hdr[p] == ',') { ++p; continue; }
                if (p < N && hdr[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        while (p < N && hdr[p] != ',' && hdr[p] != '}' && hdr[p] != ']' && hdr[p] != ' ' && hdr[p] != '\n' &&
               hdr[p] != '\r' && hdr[p] != '\t') {
            ++p;
        }
        return true;
    };

    skip_ws();
    if (p >= N || hdr[p] != '{') {
        err = "q4_dflash: safetensors header does not start with '{'";
        return false;
    }
    ++p;
    skip_ws();
    while (p < N && hdr[p] != '}') {
        std::string name;
        if (!parse_str(name)) {
            err = "q4_dflash: safetensors header expected tensor name";
            return false;
        }
        skip_ws();
        if (p >= N || hdr[p] != ':') {
            err = "q4_dflash: safetensors header expected ':'";
            return false;
        }
        ++p;
        if (name == "__metadata__") {
            if (!skip_val()) {
                err = "q4_dflash: failed to skip __metadata__";
                return false;
            }
        } else {
            skip_ws();
            if (p >= N || hdr[p] != '{') {
                err = "q4_dflash: expected object for tensor " + name;
                return false;
            }
            ++p;
            SafeTensorInfo info;
            skip_ws();
            while (p < N && hdr[p] != '}') {
                std::string field;
                if (!parse_str(field)) {
                    err = "q4_dflash: expected field in " + name;
                    return false;
                }
                skip_ws();
                if (p >= N || hdr[p] != ':') return false;
                ++p;
                if (field == "dtype") {
                    if (!parse_str(info.dtype)) return false;
                } else if (field == "shape") {
                    skip_ws();
                    if (p >= N || hdr[p] != '[') return false;
                    ++p;
                    skip_ws();
                    while (p < N && hdr[p] != ']') {
                        uint64_t dim = 0;
                        if (!parse_u64(dim)) return false;
                        info.shape.push_back(static_cast<int64_t>(dim));
                        skip_ws();
                        if (p < N && hdr[p] == ',') ++p;
                        skip_ws();
                    }
                    if (p >= N || hdr[p] != ']') return false;
                    ++p;
                } else if (field == "data_offsets") {
                    skip_ws();
                    if (p >= N || hdr[p] != '[') return false;
                    ++p;
                    if (!parse_u64(info.begin)) return false;
                    skip_ws();
                    if (p >= N || hdr[p] != ',') return false;
                    ++p;
                    if (!parse_u64(info.end)) return false;
                    skip_ws();
                    if (p >= N || hdr[p] != ']') return false;
                    ++p;
                } else {
                    if (!skip_val()) return false;
                }
                skip_ws();
                if (p < N && hdr[p] == ',') { ++p; skip_ws(); }
            }
            if (p >= N || hdr[p] != '}') return false;
            ++p;
            out.emplace(std::move(name), std::move(info));
        }
        skip_ws();
        if (p < N && hdr[p] == ',') { ++p; skip_ws(); }
    }
    return true;
}

template <typename T>
bool gpu_alloc(T*& ptr, size_t count, const char* what, std::string& err) {
    ptr = nullptr;
    const cudaError_t rc = cudaMalloc(&ptr, count * sizeof(T));
    if (rc != cudaSuccess) {
        err = std::string("q4_dflash: cudaMalloc failed for ") + what + ": " + cudaGetErrorString(rc);
        return false;
    }
    return true;
}

template <typename T>
void gpu_free(T*& ptr) {
    if (ptr != nullptr) {
        (void) cudaFree(ptr);
        ptr = nullptr;
    }
}

}  // namespace

Q4DFlash::~Q4DFlash() { unload(); }

void Q4DFlash::unload() {
    for (int i = 0; i <= kBlockSize; ++i) {
        if (inject_exec_[i] != nullptr) {
            (void) cudaGraphExecDestroy(inject_exec_[i]);
            inject_exec_[i] = nullptr;
        }
    }
    if (draft_exec_ != nullptr) {
        (void) cudaGraphExecDestroy(draft_exec_);
        draft_exec_ = nullptr;
    }
    if (draft_exec_q_ != nullptr) {
        (void) cudaGraphExecDestroy(draft_exec_q_);
        draft_exec_q_ = nullptr;
    }
    gpu_free(tau_d_);
    gpu_free(seed_d_);
    gpu_free(ctr_d_);
    gpu_free(q_d_);
    for (void** hp : {(void**) &h_cand_, (void**) &h_qd_, (void**) &h_samp_, (void**) &h_samp_u_}) {
        if (*hp != nullptr) { (void) cudaFreeHost(*hp); *hp = nullptr; }
    }
    prob_on_ = false;
    if (ev_sync_ != nullptr) {
        (void) cudaEventDestroy(ev_sync_);
        ev_sync_ = nullptr;
    }
    if (stream_ != nullptr) {
        (void) cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    if (h_stage_ != nullptr) {
        (void) cudaFreeHost(h_stage_);
        h_stage_ = nullptr;
    }
    if (h_score_ != nullptr) {
        (void) cudaFreeHost(h_score_);
        h_score_ = nullptr;
    }
    for (int j = 0; j < kTaps; ++j) {
        gpu_free(fc_proj_[j].data);
        gpu_free(verify_taps_[j]);
        gpu_free(prefill_taps_[j]);
        gpu_free(ctx_part_[j]);
    }
    gpu_free(hidden_norm_);
    gpu_free(out_norm_);
    gpu_free(sel_hidden_.data);
    gpu_free(pred_codebook_);
    gpu_free(succ_codebook_);
    for (int l = 0; l < kMaxLayers; ++l) {
        auto& L = layers_[l];
        gpu_free(L.input_ln);
        gpu_free(L.post_ln);
        gpu_free(L.attn_conv_base);
        gpu_free(L.mlp_conv_base);
        gpu_free(L.q_norm);
        gpu_free(L.k_norm);
        gpu_free(L.attn_kproj.data);
        gpu_free(L.wq.data);
        gpu_free(L.wk.data);
        gpu_free(L.wv.data);
        gpu_free(L.wo.data);
        gpu_free(L.mlp_kproj.data);
        gpu_free(L.w_gate.data);
        gpu_free(L.w_up.data);
        gpu_free(L.w_down.data);
        gpu_free(k_ring_[l]);
        gpu_free(v_ring_[l]);
    }
    gpu_free(ctx_vec_);
    gpu_free(x_);
    gpu_free(h_q_);
    gpu_free(conv_out_);
    gpu_free(dyn_w_);
    gpu_free(q_);
    gpu_free(k_);
    gpu_free(v_);
    gpu_free(att_);
    gpu_free(att_part_);
    gpu_free(g_);
    gpu_free(u_);
    gpu_free(s_buf_);
    gpu_free(ffn_out_);
    gpu_free(x_q8_);
    gpu_free(logits_);
    gpu_free(dvocab_);
    if (dhead_ != nullptr) { cudaFree(dhead_); dhead_ = nullptr; }
    n_dvocab_ = 0;
    gpu_free(trans_gate_);
    gpu_free(block_tok_);
    gpu_free(cand_id_);
    gpu_free(cand_u_);
    gpu_free(chain_sc_);
    gpu_free(out_d_);
    gpu_free(anchor_d_);
    gpu_free(pos_d_);
    gpu_free(inj_pos_d_);
    gpu_free(lo_d_);
    ring_lo_ = ring_hi_ = 0;
    loaded_ = false;
    prefill_tap_cap_ = 0;
}

bool Q4DFlash::load(const std::string& dir, const NativeEmbed* embed, const NativeHead* head, std::string& err) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();
    if (embed == nullptr || head == nullptr || !head->loaded()) {
        err = "q4_dflash: requires loaded NativeEmbed and NativeHead";
        return false;
    }
    embed_ = embed;
    head_ = head;
    cudaGetDevice(&device_);

    // Diagnostic tap mode switch: attn_in_next (default: layers 20,24,28,32,36) vs attn_in_cur (19,23,27,31,35)
    static constexpr int kBaseTargets[kTaps] = {19, 23, 27, 31, 35};
    tap_mode_ = 0;
    if (const char* env = std::getenv("TALUS_Q4_DFLASH_TAP_MODE"); env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "attn_in_cur") == 0) {
            tap_mode_ = 1;
        } else if (std::strcmp(env, "attn_in_next") == 0) {
            tap_mode_ = 0;
        }
    }
    for (int j = 0; j < kTaps; ++j) {
        tap_layers_[j] = kBaseTargets[j] + (tap_mode_ == 0 ? 1 : 0);
    }

    // Fixed verified hyperparameters for RadixArk/Qwen4-35B-A3B-Dflash2 (validated against tensor shapes below)
    n_layers_ = 5;
    E_ = 2048;
    F_ = 6144;
    H_ = 16;
    H_kv_ = 2;
    HD_ = 128;
    window_ = 2048;
    ring_len_ = window_ + 64;
    block_size_ = 8;
    conv_group_ = 16;
    sel_rank_ = 256;
    mask_token_id_ = 248077;
    vocab_size_ = 248320;
    rms_eps_ = 1e-6f;
    rope_theta_ = 10000000.0f;

    const std::string st_path = dir + "/model.safetensors";
    const int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "q4_dflash: cannot open " + st_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        err = "q4_dflash: invalid safetensors file " + st_path;
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        err = "q4_dflash: mmap failed for " + st_path;
        return false;
    }
    struct MunmapGuard {
        void* p;
        size_t sz;
        ~MunmapGuard() { if (p) ::munmap(p, sz); }
    } guard{mapped, file_size};

    const uint8_t* base = static_cast<const uint8_t*>(mapped);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, 8);
    if (hdr_len == 0 || 8 + hdr_len > file_size) {
        err = "q4_dflash: corrupt safetensors header length";
        return false;
    }
    std::string hdr(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hdr_len));
    std::unordered_map<std::string, SafeTensorInfo> tensors;
    if (!parse_safetensors_header(hdr, tensors, err)) return false;

    const uint8_t* payload = base + 8 + hdr_len;
    const size_t payload_size = file_size - 8 - static_cast<size_t>(hdr_len);

    auto get_tensor = [&](const std::string& name, const std::vector<int64_t>& expect_shape) -> const uint16_t* {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            err = "q4_dflash: missing tensor " + name;
            return nullptr;
        }
        const auto& info = it->second;
        if (info.dtype != "BF16") {
            err = "q4_dflash: expected BF16 for " + name + ", got " + info.dtype;
            return nullptr;
        }
        if (info.shape != expect_shape) {
            err = "q4_dflash: unexpected shape for " + name;
            return nullptr;
        }
        if (info.end > payload_size || info.begin > info.end) {
            err = "q4_dflash: out-of-range offsets for " + name;
            return nullptr;
        }
        return reinterpret_cast<const uint16_t*>(payload + info.begin);
    };

    // Helper: upload BF16 tensor converted to FP32 on GPU
    auto upload_f32 = [&](const std::string& name, const std::vector<int64_t>& shape, float*& dst) -> bool {
        const uint16_t* src = get_tensor(name, shape);
        if (!src) return false;
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32(src[i]);
        if (!gpu_alloc(dst, n, name.c_str(), err)) return false;
        const cudaError_t rc = cudaMemcpy(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) {
            err = "q4_dflash: H2D failed for " + name + ": " + cudaGetErrorString(rc);
            return false;
        }
        return true;
    };

    // Helper: pack BF16 2D matrix [n_out, n_in] -> Q4_0 (default, 148 MB) or Q8_0 (TALUS_Q4_DFLASH_Q8=1, 279 MB)
    const bool use_q4 = [] {
        if (const char* e = std::getenv("TALUS_Q4_DFLASH_Q8"); e != nullptr && e[0] == '1') return false;
        if (const char* e = std::getenv("TALUS_Q4_DFLASH_Q4"); e != nullptr && e[0] == '0') return false;
        return true;
    }();
    const int lin_type = use_q4 ? kGgmlTypeQ4_0 : kGgmlTypeQ8_0;
    const size_t blk_bytes = use_q4 ? 18 : 34;
    const unsigned n_threads = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    auto upload_q8_0 = [&](const std::string& name, int n_out, int n_in, QMat& dst) -> bool {
        const uint16_t* src = get_tensor(name, {n_out, n_in});
        if (!src) return false;
        const size_t row_bytes = static_cast<size_t>(n_in / 32) * blk_bytes;
        std::vector<uint8_t> packed(static_cast<size_t>(n_out) * row_bytes);
        auto pack_row = [&](int r) {
            const uint16_t* s = src + static_cast<size_t>(r) * n_in;
            uint8_t* d = packed.data() + static_cast<size_t>(r) * row_bytes;
            if (use_q4) pack_q4_0_row(s, d, n_in);
            else pack_q8_0_row(s, d, n_in);
        };
        if (n_threads > 1 && n_out >= 512) {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) {
                const int r0 = static_cast<int>((static_cast<int64_t>(n_out) * t) / n_threads);
                const int r1 = static_cast<int>((static_cast<int64_t>(n_out) * (t + 1)) / n_threads);
                pool.emplace_back([&, r0, r1] {
                    for (int r = r0; r < r1; ++r) pack_row(r);
                });
            }
            for (auto& th : pool) th.join();
        } else {
            for (int r = 0; r < n_out; ++r) pack_row(r);
        }
        void* d_ptr = nullptr;
        const cudaError_t rc_m = cudaMalloc(&d_ptr, packed.size());
        if (rc_m != cudaSuccess) {
            err = "q4_dflash: cudaMalloc failed for " + name + ": " + cudaGetErrorString(rc_m);
            return false;
        }
        const cudaError_t rc_c = cudaMemcpy(d_ptr, packed.data(), packed.size(), cudaMemcpyHostToDevice);
        if (rc_c != cudaSuccess) {
            cudaFree(d_ptr);
            err = "q4_dflash: H2D failed for " + name + ": " + cudaGetErrorString(rc_c);
            return false;
        }
        dst.data = d_ptr;
        dst.n_in = n_in;
        dst.n_out = n_out;
        dst.ggml_type = lin_type;
        return true;
    };

    // 1. fc.weight [2048, 10240] -> split along columns into 5 x [2048, 2048]
    {
        const uint16_t* fc_src = get_tensor("fc.weight", {E_, kTaps * E_});
        if (!fc_src) return false;
        const size_t row_bytes = static_cast<size_t>(E_ / 32) * blk_bytes;
        std::vector<uint8_t> packed(static_cast<size_t>(E_) * row_bytes);
        for (int j = 0; j < kTaps; ++j) {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (unsigned t = 0; t < n_threads; ++t) {
                const int r0 = static_cast<int>((static_cast<int64_t>(E_) * t) / n_threads);
                const int r1 = static_cast<int>((static_cast<int64_t>(E_) * (t + 1)) / n_threads);
                pool.emplace_back([&, j, r0, r1] {
                    for (int r = r0; r < r1; ++r) {
                        const uint16_t* row_slice = fc_src + static_cast<size_t>(r) * (kTaps * E_) + static_cast<size_t>(j) * E_;
                        uint8_t* dst_row = packed.data() + static_cast<size_t>(r) * row_bytes;
                        if (use_q4) pack_q4_0_row(row_slice, dst_row, E_);
                        else pack_q8_0_row(row_slice, dst_row, E_);
                    }
                });
            }
            for (auto& th : pool) th.join();
            void* d_ptr = nullptr;
            if (cudaMalloc(&d_ptr, packed.size()) != cudaSuccess ||
                cudaMemcpy(d_ptr, packed.data(), packed.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d_ptr) cudaFree(d_ptr);
                err = "q4_dflash: failed to upload fc.weight slice";
                return false;
            }
            fc_proj_[j] = {d_ptr, E_, E_, lin_type};
        }
    }

    // 2. Global norms + candidate selector
    if (!upload_f32("hidden_norm.weight", {E_}, hidden_norm_)) return false;
    if (!upload_f32("norm.weight", {E_}, out_norm_)) return false;
    if (!upload_q8_0("candidate_selector.hidden_projection.weight", sel_rank_, E_, sel_hidden_)) return false;

    // Upload predecessor & successor codebooks as raw BF16 [248320, 256]
    {
        const size_t cb_elems = static_cast<size_t>(vocab_size_) * sel_rank_;
        const uint16_t* pred_src = get_tensor("candidate_selector.predecessor_codebook", {vocab_size_, sel_rank_});
        const uint16_t* succ_src = get_tensor("candidate_selector.successor_codebook", {vocab_size_, sel_rank_});
        if (!pred_src || !succ_src) return false;
        if (!gpu_alloc(pred_codebook_, cb_elems, "predecessor_codebook", err)) return false;
        if (!gpu_alloc(succ_codebook_, cb_elems, "successor_codebook", err)) return false;
        if (cudaMemcpy(pred_codebook_, pred_src, cb_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(succ_codebook_, succ_src, cb_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "q4_dflash: failed to upload selector codebooks";
            return false;
        }
    }

    // 3. Per-layer weights (5 layers)
    const int dyn_dim = 4 * (E_ / conv_group_);  // 512
    const int q_dim = H_ * HD_;                  // 2048
    const int kv_dim = H_kv_ * HD_;              // 256
    for (int l = 0; l < n_layers_; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        auto& L = layers_[l];
        if (!upload_f32(pfx + "input_layernorm.weight", {E_}, L.input_ln)) return false;
        if (!upload_f32(pfx + "post_attention_layernorm.weight", {E_}, L.post_ln)) return false;
        if (!upload_f32(pfx + "attention_conv.base_kernel", {2, 2, E_}, L.attn_conv_base)) return false;
        if (!upload_f32(pfx + "mlp_conv.base_kernel", {2, 2, E_}, L.mlp_conv_base)) return false;
        if (!upload_f32(pfx + "self_attn.q_norm.weight", {HD_}, L.q_norm)) return false;
        if (!upload_f32(pfx + "self_attn.k_norm.weight", {HD_}, L.k_norm)) return false;
        if (!upload_q8_0(pfx + "attention_conv.kernel_projection.weight", dyn_dim, E_, L.attn_kproj)) return false;
        if (!upload_q8_0(pfx + "self_attn.q_proj.weight", q_dim, E_, L.wq)) return false;
        if (!upload_q8_0(pfx + "self_attn.k_proj.weight", kv_dim, E_, L.wk)) return false;
        if (!upload_q8_0(pfx + "self_attn.v_proj.weight", kv_dim, E_, L.wv)) return false;
        if (!upload_q8_0(pfx + "self_attn.o_proj.weight", E_, q_dim, L.wo)) return false;
        if (!upload_q8_0(pfx + "mlp_conv.kernel_projection.weight", dyn_dim, E_, L.mlp_kproj)) return false;
        if (!upload_q8_0(pfx + "mlp.gate_proj.weight", F_, E_, L.w_gate)) return false;
        if (!upload_q8_0(pfx + "mlp.up_proj.weight", F_, E_, L.w_up)) return false;
        if (!upload_q8_0(pfx + "mlp.down_proj.weight", E_, F_, L.w_down)) return false;

        if (!gpu_alloc(k_ring_[l], static_cast<size_t>(ring_len_) * kv_dim, "k_ring", err)) return false;
        if (!gpu_alloc(v_ring_[l], static_cast<size_t>(ring_len_) * kv_dim, "v_ring", err)) return false;
        cudaMemset(k_ring_[l], 0, static_cast<size_t>(ring_len_) * kv_dim * sizeof(float));
        cudaMemset(v_ring_[l], 0, static_cast<size_t>(ring_len_) * kv_dim * sizeof(float));
    }

    // 4. Tap buffers + scratch
    prefill_tap_cap_ = window_;
    for (int j = 0; j < kTaps; ++j) {
        if (!gpu_alloc(verify_taps_[j], static_cast<size_t>(block_size_) * E_, "verify_taps", err)) return false;
        if (!gpu_alloc(prefill_taps_[j], static_cast<size_t>(prefill_tap_cap_) * E_, "prefill_taps", err)) return false;
        if (!gpu_alloc(ctx_part_[j], static_cast<size_t>(block_size_) * E_, "ctx_part", err)) return false;
    }
    const size_t att_scratch = talus::q36::dflash::attn_scratch_floats(H_, HD_, window_);
    const size_t q8_bytes = strata::kernels::native_q8_1_bytes(std::max(E_, F_), block_size_);
    if (!gpu_alloc(ctx_vec_, static_cast<size_t>(block_size_) * E_, "ctx_vec", err) ||
        !gpu_alloc(x_, static_cast<size_t>(block_size_) * E_, "x", err) ||
        !gpu_alloc(h_q_, static_cast<size_t>(block_size_) * E_, "h_q", err) ||
        !gpu_alloc(conv_out_, static_cast<size_t>(block_size_) * E_, "conv_out", err) ||
        !gpu_alloc(dyn_w_, static_cast<size_t>(block_size_) * dyn_dim, "dyn_w", err) ||
        !gpu_alloc(q_, static_cast<size_t>(block_size_) * q_dim, "q", err) ||
        !gpu_alloc(k_, static_cast<size_t>(block_size_) * kv_dim, "k", err) ||
        !gpu_alloc(v_, static_cast<size_t>(block_size_) * kv_dim, "v", err) ||
        !gpu_alloc(att_, static_cast<size_t>(block_size_) * q_dim, "att", err) ||
        !gpu_alloc(att_part_, att_scratch, "att_part", err) ||
        !gpu_alloc(g_, static_cast<size_t>(block_size_) * F_, "g", err) ||
        !gpu_alloc(u_, static_cast<size_t>(block_size_) * F_, "u", err) ||
        !gpu_alloc(s_buf_, static_cast<size_t>(block_size_) * F_, "s_buf", err) ||
        !gpu_alloc(ffn_out_, static_cast<size_t>(block_size_) * E_, "ffn_out", err) ||
        cudaMalloc(&x_q8_, q8_bytes) != cudaSuccess ||
        !gpu_alloc(logits_, static_cast<size_t>(block_size_) * vocab_size_, "logits", err) ||
        !gpu_alloc(trans_gate_, static_cast<size_t>(block_size_) * sel_rank_, "trans_gate", err) ||
        !gpu_alloc(block_tok_, block_size_, "block_tok", err) ||
        !gpu_alloc(cand_id_, static_cast<size_t>(block_size_) * 16, "cand_id", err) ||
        !gpu_alloc(cand_u_, static_cast<size_t>(block_size_) * 16, "cand_u", err) ||
        !gpu_alloc(chain_sc_, block_size_, "chain_sc", err) ||
        !gpu_alloc(out_d_, block_size_, "out_d", err) ||
        !gpu_alloc(anchor_d_, 1, "anchor_d", err) ||
        !gpu_alloc(pos_d_, 1, "pos_d", err) ||
        !gpu_alloc(inj_pos_d_, 1, "inj_pos_d", err) || !gpu_alloc(lo_d_, 1, "lo_d", err)) {
        if (err.empty()) err = "q4_dflash: scratch allocation failed";
        return false;
    }

    // Pass 2: the draft head over a token subset (opt-in). Rows are copied verbatim from the target head, so a token's
    // draft logit is the same number the full head gives it; only which tokens can be drafted changes.
    if (const char* dv = std::getenv("TALUS_Q4_DFLASH_DV"); dv != nullptr && dv[0] != '\0') {
        std::ifstream f(dv, std::ios::binary | std::ios::ate);
        const std::streamsize sz = f ? static_cast<std::streamsize>(f.tellg()) : -1;
        if (sz < 4 || sz % 4 != 0) {
            err = std::string("q4_dflash: TALUS_Q4_DFLASH_DV: cannot read ") + dv;
            return false;
        }
        std::vector<int32_t> ids(static_cast<size_t>(sz / 4));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(ids.data()), sz);
        for (const int32_t t : ids) {
            if (t < 0 || t >= vocab_size_) {
                err = std::string("q4_dflash: TALUS_Q4_DFLASH_DV: token id out of range in ") + dv;
                return false;
            }
        }
        const size_t rb = head_->row_bytes();
        n_dvocab_ = static_cast<int>(ids.size());
        if (!gpu_alloc(dvocab_, ids.size(), "dvocab", err) ||
            cudaMalloc(&dhead_, rb * ids.size()) != cudaSuccess) {
            if (err.empty()) err = "q4_dflash: the draft head subset does not fit";
            return false;
        }
        cudaMemcpy(dvocab_, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        strata::kernels::gather_rows(static_cast<const uint8_t*>(head_->weights()), static_cast<int64_t>(rb), dvocab_,
                                     n_dvocab_, static_cast<uint8_t*>(dhead_), nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "q4_dflash: draft head gather failed";
            return false;
        }
        dhead_type_ = head_->type();
        size_t dbytes = rb * ids.size();
        // TALUS_Q4_DFLASH_DV_Q4=1 (opt-in, pre-registered A/B 12-08): the subset rows requantized Q8_0 -> Q4_0 on the host
        // (draft-side only: verify always scores the full target head, so output cannot change)
        if (const char* q4 = std::getenv("TALUS_Q4_DFLASH_DV_Q4"); q4 != nullptr && q4[0] == '1') {
            if (dhead_type_ != kGgmlTypeQ8_0 || rb != static_cast<size_t>(E_ / 32) * 34) {
                std::fprintf(stderr, "talus q4_dflash: TALUS_Q4_DFLASH_DV_Q4 needs a Q8_0 head (type %d): kept as is\n",
                             dhead_type_);
            } else {
                std::vector<uint8_t> h8(rb * ids.size());
                cudaMemcpy(h8.data(), dhead_, h8.size(), cudaMemcpyDeviceToHost);
                const size_t rb4 = static_cast<size_t>(E_ / 32) * 18;
                std::vector<uint8_t> h4(rb4 * ids.size());
                for (size_t r = 0; r < ids.size(); ++r) q8_0_row_to_q4_0(h8.data() + r * rb, h4.data() + r * rb4, E_);
                cudaFree(dhead_);
                dhead_ = nullptr;
                if (cudaMalloc(&dhead_, h4.size()) != cudaSuccess) {
                    err = "q4_dflash: the Q4_0 draft head does not fit";
                    return false;
                }
                cudaMemcpy(dhead_, h4.data(), h4.size(), cudaMemcpyHostToDevice);
                dhead_type_ = kGgmlTypeQ4_0;
                dbytes = h4.size();
            }
        }
        std::fprintf(stderr, "talus q4_dflash: draft head over %d of %d tokens (%s, %s, %.1f MiB)\n", n_dvocab_, vocab_size_,
                     dv, dhead_type_ == kGgmlTypeQ4_0 ? "Q4_0" : "target type", static_cast<double>(dbytes) / 1048576.0);
    }

    if (const char* e = std::getenv("TALUS_Q4_DFLASH_PROB"); e != nullptr && e[0] == '1') prob_env_ = true;
    if (!gpu_alloc(tau_d_, 1, "tau", err) || !gpu_alloc(seed_d_, 1, "seed", err) || !gpu_alloc(ctr_d_, 1, "ctr", err) ||
        !gpu_alloc(q_d_, static_cast<size_t>(block_size_) * 16, "q", err) ||
        cudaHostAlloc((void**) &h_cand_, static_cast<size_t>(block_size_) * 16 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_qd_, static_cast<size_t>(block_size_) * 16 * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_samp_, sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_samp_u_, 2 * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
        if (err.empty()) err = "q4_dflash: sampled-path buffers do not fit";
        return false;
    }
    spec_q_.assign(static_cast<size_t>(block_size_ - 1) * strata::core::kSpecQStride, -1);
    if (cudaHostAlloc(&h_stage_, 16 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_score_, 8 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "q4_dflash: pinned host staging allocation failed";
        return false;
    }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_sync_, cudaEventDisableTiming) != cudaSuccess) {
        err = "q4_dflash: failed to create stream/event";
        return false;
    }

    loaded_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "talus q4_dflash: loaded %s (5L %s + BF16 selector, tap_mode=%s [%d,%d,%d,%d,%d], B=%d, W=%d) in %.1f ms\n",
                 dir.c_str(), use_q4 ? "Q4_0" : "Q8_0", tap_mode_ == 0 ? "attn_in_next" : "attn_in_cur",
                 tap_layers_[0], tap_layers_[1], tap_layers_[2], tap_layers_[3], tap_layers_[4],
                 block_size_, window_, ms);
    return true;
}

void Q4DFlash::apply_mm(const QMat& m, const float* x_f32, float* y, int ncols, cudaStream_t s) {
    strata::kernels::native_quantize_q8_1(x_f32, x_q8_, m.n_in, ncols, s);
    strata::kernels::native_mmvq(m.ggml_type, m.data, x_q8_, y, m.n_in, m.n_out, ncols, s);
}

void Q4DFlash::apply_mm_q8(const QMat& m, float* y, int ncols, cudaStream_t s) {
    strata::kernels::native_mmvq(m.ggml_type, m.data, x_q8_, y, m.n_in, m.n_out, ncols, s);
}

void Q4DFlash::record_inject(const float* const* taps, int n_rows, int row_offset, const int32_t* pos_d,
                             cudaStream_t s) {
    namespace df = talus::q36::dflash;
    for (int j = 0; j < kTaps; ++j) {
        const float* src = taps[j] + static_cast<size_t>(row_offset) * E_;
        apply_mm(fc_proj_[j], src, ctx_part_[j], n_rows, s);
    }
    const float* ys[kTaps] = {ctx_part_[0], ctx_part_[1], ctx_part_[2], ctx_part_[3], ctx_part_[4]};
    df::sum5_rms(ys, hidden_norm_, ctx_vec_, E_, n_rows, rms_eps_, s, x_q8_);
    const int kv_dim = H_kv_ * HD_;
    for (int l = 0; l < n_layers_; ++l) {
        const auto& L = layers_[l];
        const void* wkv[2] = {L.wk.data, L.wv.data};
        float* ykv[2] = {k_, v_};
        const int nkv[2] = {L.wk.n_out, L.wv.n_out};
        if (!strata::kernels::native_mmvq_w32_multi(L.wk.ggml_type, 2, wkv, ykv, nkv, x_q8_, E_, n_rows, s)) {
            apply_mm_q8(L.wk, k_, n_rows, s);
            apply_mm_q8(L.wv, v_, n_rows, s);
        }
        df::qk_norm_rope(k_, L.k_norm, H_kv_, HD_, n_rows, pos_d, rope_theta_, rms_eps_, s);
        df::kv_store(k_, v_, k_ring_[l], v_ring_[l], kv_dim, n_rows, pos_d, ring_len_, s);
    }
}

void Q4DFlash::record_draft(const int32_t* anchor_d, const int32_t* pos_d, cudaStream_t s, bool sampled) {
    namespace df = talus::q36::dflash;
    const int B = block_size_;
    const int kv_dim = H_kv_ * HD_;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD_));

    df::block_tokens(anchor_d, block_tok_, B, mask_token_id_, s);
    embed_->gather_dev(block_tok_, B, x_, s);

    for (int l = 0; l < n_layers_; ++l) {
        const auto& L = layers_[l];
        // Attention sublayer
        df::rms_rows(x_, L.input_ln, h_q_, E_, B, rms_eps_, s, x_q8_);
        apply_mm_q8(L.attn_kproj, dyn_w_, B, s);
        df::dyn_conv(h_q_, dyn_w_, L.attn_conv_base, conv_out_, E_, B, conv_group_, 0, s, x_q8_);
        {
            const void* wqkv[3] = {L.wq.data, L.wk.data, L.wv.data};
            float* yqkv[3] = {q_, k_, v_};
            const int nqkv[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
            if (!strata::kernels::native_mmvq_w32_multi(L.wq.ggml_type, 3, wqkv, yqkv, nqkv, x_q8_, E_, B, s)) {
                apply_mm_q8(L.wq, q_, B, s);
                apply_mm_q8(L.wk, k_, B, s);
                apply_mm_q8(L.wv, v_, B, s);
            }
        }
        df::qk_norm_rope(q_, L.q_norm, H_, HD_, B, pos_d, rope_theta_, rms_eps_, s);
        df::qk_norm_rope(k_, L.k_norm, H_kv_, HD_, B, pos_d, rope_theta_, rms_eps_, s);
        df::kv_store(k_, v_, k_ring_[l], v_ring_[l], kv_dim, B, pos_d, ring_len_, s);
        df::block_attn_lo(q_, k_ring_[l], v_ring_[l], pos_d, lo_d_, H_, H_kv_, HD_, ring_len_, window_, scale, att_part_,
                          att_, s);
        apply_mm(L.wo, att_, ffn_out_, B, s);
        df::dyn_conv(ffn_out_, dyn_w_, L.attn_conv_base, conv_out_, E_, B, conv_group_, 1, s, nullptr);
        df::add_inplace(x_, conv_out_, static_cast<int64_t>(B) * E_, s);

        // MLP sublayer
        df::rms_rows(x_, L.post_ln, h_q_, E_, B, rms_eps_, s, x_q8_);
        apply_mm_q8(L.mlp_kproj, dyn_w_, B, s);
        df::dyn_conv(h_q_, dyn_w_, L.mlp_conv_base, conv_out_, E_, B, conv_group_, 0, s, x_q8_);
        {
            const void* wgu[2] = {L.w_gate.data, L.w_up.data};
            float* ygu[2] = {g_, u_};
            const int ngu[2] = {L.w_gate.n_out, L.w_up.n_out};
            if (!strata::kernels::native_mmvq_w32_multi(L.w_gate.ggml_type, 2, wgu, ygu, ngu, x_q8_, E_, B, s)) {
                apply_mm_q8(L.w_gate, g_, B, s);
                apply_mm_q8(L.w_up, u_, B, s);
            }
        }
        df::swiglu(g_, u_, s_buf_, static_cast<int64_t>(B) * F_, s, x_q8_);
        apply_mm_q8(L.w_down, ffn_out_, B, s);
        df::dyn_conv(ffn_out_, dyn_w_, L.mlp_conv_base, conv_out_, E_, B, conv_group_, 1, s, nullptr);
        df::add_inplace(x_, conv_out_, static_cast<int64_t>(B) * E_, s);
    }

    // Final norm + shared target lm_head + candidate selector on the 7 mask rows (rows 1..7 only)
    const int n_pred = B - 1;  // 7
    df::rms_rows(x_ + E_, out_norm_, h_q_ + E_, E_, n_pred, rms_eps_, s, x_q8_);
    const int nv = draft_vocab();
    strata::kernels::native_mmvq(dhead_ != nullptr ? dhead_type_ : head_->type(), dhead_ != nullptr ? dhead_ : head_->weights(),
                                 x_q8_, logits_ + nv, E_, nv, n_pred, s);
    apply_mm_q8(sel_hidden_, trans_gate_ + sel_rank_, n_pred, s);
    df::top16(logits_, nv, B, dvocab_, cand_id_, cand_u_, s);
    if (sampled) {
        df::select_chain_q_bf16(cand_id_, cand_u_, trans_gate_, pred_codebook_, succ_codebook_, anchor_d, out_d_, chain_sc_,
                                q_d_, tau_d_, seed_d_, ctr_d_, n_pred, s);
        cudaMemcpyAsync(h_cand_, cand_id_, static_cast<size_t>(B) * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(h_qd_, q_d_, static_cast<size_t>(n_pred) * 16 * sizeof(float), cudaMemcpyDeviceToHost, s);
    } else {
        df::select_chain_bf16(cand_id_, cand_u_, trans_gate_, pred_codebook_, succ_codebook_, anchor_d, out_d_, chain_sc_,
                              n_pred, s);
    }
    cudaMemcpyAsync(h_stage_ + 3, out_d_, static_cast<size_t>(n_pred) * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_score_, chain_sc_, static_cast<size_t>(n_pred) * sizeof(float), cudaMemcpyDeviceToHost, s);
}

void Q4DFlash::on_resume(int64_t read_from, const int64_t* toks, int64_t n_toks) {
    static const bool prof = [] { const char* e = std::getenv("TALUS_Q4_DFLASH_PROF"); return e && e[0] == '1'; }();
    const int64_t old_lo = ring_lo_, old_hi = ring_hi_;
    bool same = followed_ok_ && toks != nullptr && read_from >= 0 && read_from <= n_toks &&
                read_from <= static_cast<int64_t>(followed_.size()) && static_cast<int64_t>(followed_.size()) == ring_hi_;
    for (int64_t i = 0; same && i < read_from; ++i) same = static_cast<int64_t>(followed_[(size_t) i]) == toks[i];
    if (same) {
        // rows below read_from were computed from toks[0 .. row]; positions written after them (the discarded tail
        // read_from .. old_hi and the last block's tentative rows up to old_hi + block - 1) reused the slots of
        // positions ring_len earlier, so those are excluded
        ring_lo_ = std::min(read_from, std::max(ring_lo_, ring_hi_ + block_size_ - ring_len_));
    } else {
        ring_lo_ = read_from;
    }
    ring_hi_ = read_from;
    followed_ok_ = false;   // re-recorded at the end of this request
    if (prof)
        std::fprintf(stderr, "talus q4_dflash: resume at %lld: %s, draft attention from %lld (ring held [%lld, %lld))\n",
                     (long long) read_from, same ? "same conversation (prefix proven)" : "ring reset",
                     (long long) ring_lo_, (long long) old_lo, (long long) old_hi);
}

void Q4DFlash::note_followed(const int32_t* toks, int64_t n) {
    if (toks != nullptr && n == ring_hi_) {
        followed_.assign(toks, toks + n);
        followed_ok_ = true;
    } else {
        forget();
    }
}

bool Q4DFlash::inject_prefill(int n_rows, int64_t pos0, cudaStream_t stream, std::string& err) {
    if (!loaded_ || n_rows <= 0) return true;
    note_inject(pos0, pos0 + n_rows);
    namespace df = talus::q36::dflash;
    for (int r = 0; r < n_rows; r += block_size_) {
        const int cnt = std::min(block_size_, n_rows - r);
        df::set_i32(inj_pos_d_, static_cast<int32_t>(pos0 + r), stream);
        record_inject(prefill_taps_, cnt, r, inj_pos_d_, stream);
    }
    const cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) {
        err = std::string("q4_dflash: inject_prefill failed: ") + cudaGetErrorString(rc);
        return false;
    }
    return true;
}

bool Q4DFlash::inject_verify(int n_rows, int64_t pos0, cudaStream_t wait_stream, std::string& err) {
    if (!loaded_ || n_rows <= 0) return true;
    if (n_rows > block_size_) {
        err = "q4_dflash: inject_verify n_rows > block_size";
        return false;
    }
    note_inject(pos0, pos0 + n_rows);
    if (wait_stream != nullptr && wait_stream != stream_) {
        cudaEventRecord(ev_sync_, wait_stream);
        cudaStreamWaitEvent(stream_, ev_sync_, 0);
    }
    h_stage_[0] = static_cast<int32_t>(pos0);
    cudaMemcpyAsync(inj_pos_d_, h_stage_ + 0, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (inject_exec_[n_rows] == nullptr) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            record_inject(verify_taps_, n_rows, 0, inj_pos_d_, stream_);
            return true;
        }
        record_inject(verify_taps_, n_rows, 0, inj_pos_d_, stream_);
        if (cudaStreamEndCapture(stream_, &graph) != cudaSuccess ||
            cudaGraphInstantiate(&inject_exec_[n_rows], graph, nullptr, nullptr, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = "q4_dflash: inject graph capture failed";
            return false;
        }
        cudaGraphDestroy(graph);
    }
    const cudaError_t rc = cudaGraphLaunch(inject_exec_[n_rows], stream_);
    if (rc != cudaSuccess) {
        err = std::string("q4_dflash: inject graph launch failed: ") + cudaGetErrorString(rc);
        return false;
    }
    return true;
}

void Q4DFlash::set_sampling(float temperature, uint64_t seed, bool greedy) {
    prob_on_ = loaded_ && prob_env_ && !greedy && temperature > 0.0f;
    if (!prob_on_) return;
    *h_samp_ = temperature * strata::core::spec_draft_temp_scale();
    h_samp_u_[0] = static_cast<uint32_t>(seed ^ (seed >> 32));
    cudaMemcpyAsync(tau_d_, h_samp_, sizeof(float), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(seed_d_, h_samp_u_, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_);
    cudaStreamSynchronize(stream_);
}

bool Q4DFlash::draft(int32_t anchor, int64_t pos, int32_t* out_drafts, float* out_scores, std::string& err) {
    if (!loaded_) {
        err = "q4_dflash: not loaded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool sampled = prob_on_;
    h_stage_[1] = static_cast<int32_t>(pos);
    h_stage_[2] = anchor;
    cudaMemcpyAsync(pos_d_, h_stage_ + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(anchor_d_, h_stage_ + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    h_stage_[11] = static_cast<int32_t>(ring_lo_);   // the oldest position this conversation's ring holds
    cudaMemcpyAsync(lo_d_, h_stage_ + 11, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    if (sampled) {   // the draws are keyed by (seed, the round's anchor position, slot): one stream per position
        h_samp_u_[1] = static_cast<uint32_t>(pos);
        cudaMemcpyAsync(ctr_d_, h_samp_u_ + 1, sizeof(uint32_t), cudaMemcpyHostToDevice, stream_);
    }

    cudaGraphExec_t& exec = sampled ? draft_exec_q_ : draft_exec_;
    if (exec == nullptr) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            record_draft(anchor_d_, pos_d_, stream_, sampled);
        } else {
            record_draft(anchor_d_, pos_d_, stream_, sampled);
            if (cudaStreamEndCapture(stream_, &graph) != cudaSuccess ||
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                err = "q4_dflash: draft graph capture failed";
                return false;
            }
            cudaGraphDestroy(graph);
            if (cudaGraphLaunch(exec, stream_) != cudaSuccess) {
                err = "q4_dflash: draft graph launch failed";
                return false;
            }
        }
    } else if (cudaGraphLaunch(exec, stream_) != cudaSuccess) {
        err = "q4_dflash: draft graph launch failed";
        return false;
    }

    const cudaError_t rc = cudaStreamSynchronize(stream_);
    if (rc != cudaSuccess) {
        err = std::string("q4_dflash: draft sync failed: ") + cudaGetErrorString(rc);
        return false;
    }
    const int n_pred = block_size_ - 1;
    for (int i = 0; i < n_pred; ++i) {
        out_drafts[i] = h_stage_[3 + i];
        if (out_scores != nullptr) out_scores[i] = h_score_[i];
    }
    if (sampled) {
        // draft i's q: the selector softmax over row i + 1's 16 candidates. Duplicate ids (a short candidate list
        // pads with token 0) are merged so the list is a distribution over distinct ids.
        constexpr int E = strata::core::kSpecQEntries;
        for (int i = 0; i < n_pred; ++i) {
            int32_t* row = spec_q_.data() + static_cast<size_t>(i) * strata::core::kSpecQStride;
            float* prob = reinterpret_cast<float*>(row + E);
            int n = 0;
            float qtop = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const int32_t id = h_cand_[(i + 1) * 16 + j];
                const float qv = h_qd_[i * 16 + j];
                if (!(qv > 0.0f)) continue;
                int k = 0;
                while (k < n && row[k] != id) ++k;
                if (k == n) { row[n] = id; prob[n] = 0.0f; ++n; }
                prob[k] += qv;
            }
            for (int k = 0; k < n; ++k) qtop = std::max(qtop, prob[k]);
            if (n < E) row[n] = -1;
            // The --spec-min-p gate value must not depend on this row's own draw d_i (draft/CUMGATE-EXACTNESS.md: a row
            // kept because its own draw was likely biases the kept drafts away from q; 7f8d80727 gated on q(d_i) and
            // failed the A1 PIT test, acceptance z +31). q's top probability depends only on the context and d_{<i}.
            if (out_scores != nullptr) out_scores[i] = qtop;
        }
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Q4DFlash::inject_and_draft(int n_keep, int64_t pos0, int32_t anchor, cudaStream_t verify_stream,
                                int32_t* out_drafts, float* out_scores, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!inject_verify(n_keep, pos0, verify_stream, err)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    ms_inject += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return draft(anchor, pos0 + n_keep, out_drafts, out_scores, err);
}

}  // namespace strata::core
