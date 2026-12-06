// src/kernels/cuda/loop_adapter.cu - Looped qwen4exp (Flash-Next, Qwen4-35B-A3B) adapter: the checkpoint loader, the
// execution schedule and the device kernels.  See include/strata/kernels/loop_adapter.hpp and docs/LOOPED.md.
//
// Ported from alesha-pro/Strata (feat/looped-qwen4exp, src/kernels/cuda/loop_adapter.cu; MIT).  Talus changes:
//   * HIP-portable reductions (shared-memory trees; no 32-lane warp shuffles), so the file builds for wave32 and
//     wave64 targets alike;
//   * the fixed-order kernels read each weight once per window (a tile of up to kTokTile rows per block) instead of
//     once per row, and give every row the same bits whatever the window's width;
//   * BLAS only from kLoopBlasMinTok rows (the prompt path), never inside a captured decode graph;
//   * one LoRA scratch per target, so projections recorded on side streams never share a scratch buffer;
//   * the sidecar's `loop_config` block is read (the v3 checkpoints nest core_start / t_max / loop_cd_* there),
//     LoopCD follows the reference (global per-token RMS match, "prev" or "first" reference);
//   * every LoRA's shape is checked against the model's geometry and its layer's kind before anything is uploaded.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/core/model_desc.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include "loop4hc_bridge.cuh"   // Loop4-HC's depth-attention bridges (shared with our Strata fork)

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;       // every kernel's block (the reductions assume it)
constexpr int kTokTile = 8;         // rows per block in the fixed-order kernels (each weight read once per tile)
constexpr int kChunkTok = 256;      // rows per pass over the scratch buffers
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr float kRmsEps = 1e-6f;

// ================================ checkpoint parsing (host) ================================

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// A minimal JSON reader for the safetensors header and the sidecar.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
    const JsonVal* get(const char* k) const {
        if (type != kObj) return nullptr;
        const auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;
    int depth = 0;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':   // keys and values here are ASCII; keep the escape verbatim
                        out += "\\u";
                        break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end) return false;
        ++p;
        return true;
    }
    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end || ++depth > 64) return false;
        bool ok = false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            ok = parse_str(out.str);
        } else if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; ok = true; }
            else for (;;) {
                std::string k;
                if (!parse_str(k)) break;
                skip_ws();
                if (p >= end || *p != ':') break;
                ++p;
                JsonVal v;
                if (!parse_val(v)) break;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; ok = true; }
                break;
            }
        } else if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; ok = true; }
            else for (;;) {
                JsonVal v;
                if (!parse_val(v)) break;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; ok = true; }
                break;
            }
        } else if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; ok = true;
        } else if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; ok = true;
        } else if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; ok = true;
        } else {
            char* ep = nullptr;
            out.type = JsonVal::kNum;
            out.num = std::strtod(p, &ep);
            ok = ep != p;
            if (ok) p = ep;
        }
        --depth;
        return ok;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop adapter: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t) f.tellg();
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || 8ull + hdr_len > file_size) {
        err = "loop adapter: " + path + " is not a safetensors file (bad header length)";
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(&hdr[0], (std::streamsize) hdr_len);
    if (!f) { err = "loop adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop adapter: cannot parse the safetensors header of " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        const JsonVal* dt = val.get("dtype");
        const JsonVal* sh = val.get("shape");
        const JsonVal* of = val.get("data_offsets");
        if (dt == nullptr || sh == nullptr || of == nullptr || dt->type != JsonVal::kStr || sh->type != JsonVal::kArr ||
            of->type != JsonVal::kArr || of->arr.size() != 2) {
            err = "loop adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const uint64_t off0 = (uint64_t) of->arr[0].num, off1 = (uint64_t) of->arr[1].num;
        if (off1 < off0 || data_base + off1 > file_size) {
            err = "loop adapter: tensor '" + name + "' lies outside " + path;
            return false;
        }
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : sh->arr) {
            if (d.num < 0 || d.num > 1e9) { err = "loop adapter: bad shape for " + name; return false; }
            ht.shape.push_back((int64_t) d.num);
            nelem *= (uint64_t) d.num;
        }
        const uint64_t nbytes = off1 - off0;
        const std::string& dtype = dt->str;
        const uint64_t esz = dtype == "F32" ? 4 : (dtype == "BF16" || dtype == "F16") ? 2 : 0;
        if (esz == 0) { err = "loop adapter: unsupported dtype '" + dtype + "' for " + name; return false; }
        if (nbytes != nelem * esz) { err = "loop adapter: byte size mismatch for " + name; return false; }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop adapter: truncated tensor data for " + name; return false; }
        ht.data.resize((size_t) nelem);
        if (esz == 4) {
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            if (dtype == "BF16")
                for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
            else
                for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

// ================================ device state ================================

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (tanh folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

// Loop4-HC: one bridge (the workspace entry, or the mixer after one core step), its per-pass parts pre-folded.
struct L4BridgeDev {
    float* q_proj = nullptr;     // [hc, n_embd, Q]
    float* k_proj_t = nullptr;   // [hc, Q, n_embd] (transposed)
    float* norm1 = nullptr;      // [hc_dim] 1 + norm_s.weight (entry) / 1 + norm.weight (mixer)
    float* norm2 = nullptr;      // [hc_dim] 1 + norm_a.weight (entry only)
    float* a = nullptr;          // [rank, 2 * hc_dim] (entry) / [rank, hc_dim] (mixer)
    float* b = nullptr;          // [hc_dim, rank]
    int rank = 0;
    std::vector<float*> q_hor;   // per extra pass [hc, Q]: q_pass_emb[p-1] + q_rem_emb[T-1-p]
    std::vector<float*> bias;    // per extra pass [p + 1, hc]: the anchor / self bias, then slot_bias[0 .. p-1]
    std::vector<float*> g1;      // per extra pass [hc_dim]: tanh(g_open | g_state: base + pass + rem)
    std::vector<float*> g2;      // per extra pass [hc_dim]: tanh(g_mix | gamma: base + pass + rem)
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    bool blas_tried = false;
    std::vector<void*> dev_allocs;
    uint64_t bytes = 0;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;   // [core_len]
    std::vector<LoopLoraPair> core_loras;        // [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> coda_loras;        // [coda_lora_layers][kCount]
    L4BridgeDev l4_entry;                        // Loop4-HC
    std::vector<L4BridgeDev> l4_mix;             // Loop4-HC, [core_len] (a == nullptr: no mixer after that step)
    float* d_ws_st = nullptr;                    // Loop4-HC [kChunkTok, hc_dim]: the depth attention's s

    // fixed scratch (no allocation on the token path; graph-safe)
    float* d_lora_tmp[(int) LoopTarget::kCount] = {};   // per target [kChunkTok, kMaxRank]
    float* d_mix_tmp = nullptr;                          // [kChunkTok, kMaxRank] (entry / mixer)
    float* d_f16_tmp = nullptr;                          // [kChunkTok, max_f16_in_dim] (BLAS fp16 -> fp32 staging)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;                            // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;                            // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;                           // [kChunkTok, hc]

    void* alloc_dev(size_t nbytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, nbytes);
        if (e != cudaSuccess) {
            err = std::string("loop adapter: device allocation of ") + std::to_string(nbytes >> 20) + " MiB failed: " +
                  cudaGetErrorString(e);
            (void) cudaGetLastError();
            return nullptr;
        }
        dev_allocs.push_back(p);
        bytes += nbytes;
        return p;
    }
    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (p == nullptr) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop adapter: upload failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }
    void reset() {
        int prev = -1;
        if (device >= 0) {
            cudaGetDevice(&prev);
            cudaSetDevice(device);
        }
        if (blas != nullptr) cublasDestroy(blas);
        blas = nullptr;
        blas_tried = false;
        for (void* p : dev_allocs) cudaFree(p);
        if (prev >= 0 && prev != device) cudaSetDevice(prev);
        *this = LoopAdapterStore{};
    }
};

LoopAdapter g_pub;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}
LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

bool blas_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("TALUS_LOOP_BLAS");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

// The BLAS handle is created on first use (the prompt path, never inside a graph capture); null = fixed kernels.
cublasHandle_t blas_for(LoopAdapterStore& st, int n_tok, cudaStream_t cs) {
    if (n_tok < kLoopBlasMinTok || !blas_enabled()) return nullptr;
    if (!st.blas_tried) {
        st.blas_tried = true;
        if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
            st.blas = nullptr;
            std::fprintf(stderr, "talus loop: BLAS handle unavailable, the prompt path uses the fixed kernels\n");
        }
    }
    if (st.blas != nullptr && cublasSetStream(st.blas, cs) != CUBLAS_STATUS_SUCCESS) return nullptr;
    return st.blas;
}

// ================================ kernels ================================
//
// All reductions are fixed-order shared-memory trees over kThreads lanes: the same bits on every launch, every
// wave size, and every row whatever else shares its block.

template <int NV>
__device__ __forceinline__ void block_sum_n(float (&v)[NV], float* smem /* [NV * kThreads] */) {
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

__device__ __forceinline__ float load_x(const float* p) { return *p; }
__device__ __forceinline__ float load_x(const uint16_t* p) { return f32_from_f16(*p); }

// Grouped RMSNorm per (row, stream): out = x * rsqrt(mean(x^2) + eps) * w; rms_out[t, c] = sqrt(mean(x^2) + eps).
// grid(hc, n_tok)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                       float* __restrict__ rms_out, int n_embd, int hc, float eps) {
    __shared__ float smem[kThreads];
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float sum[1] = {0.0f};
    for (int i = tid; i < n_embd; i += kThreads) sum[0] += xr[i] * xr[i];
    block_sum_n<1>(sum, smem);
    const float ms = sum[0] / (float) n_embd + eps;
    const float inv = rsqrtf(ms);
    if (tid == 0 && rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
    for (int i = tid; i < n_embd; i += kThreads) out[base + i] = xr[i] * inv * wr[i];
}

// tmp[t, r] = sum_k x[t, k] * A[r, k] (+ sum_k x2[t, k] * A[r, a2_off + k] when x2 is set: the workspace entry's
// concatenated [ns | na] input).  grid(rank, ceil(n_tok / kTokTile)); every weight row is read once per tile.
template <typename TX>
__global__ void proj_a_kernel(const TX* __restrict__ x, int x_ld, const float* __restrict__ x2, int x2_ld,
                              const float* __restrict__ a, int a_ld, int a2_off, float* __restrict__ tmp, int in_dim,
                              int rank, int n_tok) {
    __shared__ float smem[kTokTile * kThreads];
    const int r = blockIdx.x, tid = threadIdx.x;
    const int t0 = blockIdx.y * kTokTile;
    const int nt = min(kTokTile, n_tok - t0);
    const float* ar = a + (size_t) r * (size_t) a_ld;
    float acc[kTokTile];
#pragma unroll
    for (int i = 0; i < kTokTile; ++i) acc[i] = 0.0f;
    for (int k = tid; k < in_dim; k += kThreads) {
        const float av = ar[k];
        const float av2 = x2 != nullptr ? ar[a2_off + k] : 0.0f;
#pragma unroll
        for (int i = 0; i < kTokTile; ++i) {
            if (i < nt) {
                float s = load_x(x + (size_t) (t0 + i) * (size_t) x_ld + k) * av;
                if (x2 != nullptr) s += x2[(size_t) (t0 + i) * (size_t) x2_ld + k] * av2;
                acc[i] += s;
            }
        }
    }
    block_sum_n<kTokTile>(acc, smem);
    if (tid == 0)
        for (int i = 0; i < nt; ++i) tmp[(size_t) (t0 + i) * (size_t) rank + (size_t) r] = acc[i];
}

// The low-rank product's B side for a tile of rows: delta[t, j] = sum_r tmp[t, r] * B[j, r], then
//   mode 0 (LoRA):      y[t, j] += delta
//   mode 1 (mixer):     out[t, j] = x[t, j] + dk[j] * x[t, j] + g[j] * delta
//   mode 2 (entry):     out[t, j] = a + gs[j] * (ns[t, j] * rms[t, j / n_embd] - a) + gm[j] * delta, a = anchor[t, j]
// grid(ceil(out_dim / kThreads), ceil(n_tok / kTokTile)); B's row j is read once per tile.
struct ProjBArgs {
    const float* tmp; const float* b; int out_dim; int rank; int n_tok;
    float* y; int y_ld;                                   // mode 0
    const float* x; const float* g; const float* dk;      // mode 1 (x: [n_tok, out_dim])
    const float* anchor; const float* ns; const float* rms; const float* gs; const float* gm; int n_embd; int hc;  // mode 2
};

template <int MODE>
__global__ void proj_b_kernel(ProjBArgs p) {
    __shared__ float s_tmp[kTokTile * kMaxRank];
    const int j = blockIdx.x * kThreads + threadIdx.x;
    const int t0 = blockIdx.y * kTokTile;
    const int nt = min(kTokTile, p.n_tok - t0);
    for (int i = threadIdx.x; i < nt * p.rank; i += kThreads)
        s_tmp[i] = p.tmp[(size_t) (t0 + i / p.rank) * (size_t) p.rank + (size_t) (i % p.rank)];
    __syncthreads();
    if (j >= p.out_dim) return;
    const float* br = p.b + (size_t) j * (size_t) p.rank;
    float acc[kTokTile];
#pragma unroll
    for (int i = 0; i < kTokTile; ++i) acc[i] = 0.0f;
    for (int r = 0; r < p.rank; ++r) {
        const float bv = br[r];
#pragma unroll
        for (int i = 0; i < kTokTile; ++i)
            if (i < nt) acc[i] += s_tmp[i * p.rank + r] * bv;
    }
    for (int i = 0; i < nt; ++i) {
        const int t = t0 + i;
        if (MODE == 0) {
            p.y[(size_t) t * (size_t) p.y_ld + (size_t) j] += acc[i];
        } else if (MODE == 1) {
            const size_t idx = (size_t) t * (size_t) p.out_dim + (size_t) j;
            const float xv = p.x[idx];
            p.y[idx] = xv + p.dk[j] * xv + p.g[j] * acc[i];
        } else {
            const size_t idx = (size_t) t * (size_t) p.out_dim + (size_t) j;
            const float a = p.anchor[idx];
            const float s_hat = p.ns[idx] * p.rms[(size_t) t * (size_t) p.hc + (size_t) (j / p.n_embd)];
            p.y[idx] = a + p.gs[j] * (s_hat - a) + p.gm[j] * acc[i];
        }
    }
}

// The BLAS path's elementwise combines (delta already in `delta`, [n_tok, hc_dim]).  grid(ceil(hc_dim/256), n_tok)
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g, const float* __restrict__ dk,
                                           float* __restrict__ out, int hc_dim) {
    const int j = blockIdx.x * kThreads + threadIdx.x;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    out[idx] = xv + dk[j] * xv + g[j] * delta[idx];
}

__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms, const float* __restrict__ delta,
                                               const float* __restrict__ gs, const float* __restrict__ gm,
                                               float* __restrict__ out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * kThreads + threadIdx.x;
    if (j >= hc_dim) return;
    const int t = blockIdx.y;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms[(size_t) t * (size_t) hc + (size_t) (j / n_embd)];
    out[idx] = a + gs[j] * (s_hat - a) + gm[j] * delta[idx];
}

// The reference's RMS-matched forms (loopedqwen-next loop_math.py: s_hat_mode "rms_match", delta_rms_match), one
// block per (stream, row), `delta` already computed ([n_tok, hc_dim]):
//   ENTRY: out = a + gs * (s_hat - a) + gm * d,  s_hat = ns * rms(a) [/ rms(ns) when s_hat_rms]
//   MIXER: out = x + dk * x + g * d
//   d = delta [* rms(ref) / rms(delta) when delta_rms], ref = a (entry) or x (mixer); every rms per stream.
// The gates arrive with their tanh folded in.  `out` may alias `base` (each block owns its segment).  grid(hc, n_tok)
template <bool ENTRY>
__global__ void stream_combine_kernel(const float* base, const float* __restrict__ ns, const float* __restrict__ delta,
                                      const float* __restrict__ g1, const float* __restrict__ g2, float* out, int n_embd,
                                      int hc, int s_hat_rms, int delta_rms) {
    __shared__ float smem[3 * kThreads];
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const size_t off = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    float s[3] = {0.0f, 0.0f, 0.0f};
    for (int i = tid; i < n_embd; i += kThreads) {
        const float bv = base[off + i], dv = delta[off + i];
        s[0] += bv * bv;
        s[2] += dv * dv;
        if (ENTRY) { const float nv = ns[off + i]; s[1] += nv * nv; }
    }
    block_sum_n<3>(s, smem);
    const float rms_b = sqrtf(s[0] / (float) n_embd + kRmsEps);
    const float sh = ENTRY ? (s_hat_rms ? rms_b / sqrtf(s[1] / (float) n_embd + kRmsEps) : rms_b) : 0.0f;
    const float ds = delta_rms ? rms_b / sqrtf(s[2] / (float) n_embd + kRmsEps) : 1.0f;
    for (int i = tid; i < n_embd; i += kThreads) {
        const size_t idx = off + i;
        const int j = c * n_embd + i;
        const float bv = base[idx];
        if (ENTRY) out[idx] = bv + g1[j] * (ns[idx] * sh - bv) + g2[j] * delta[idx] * ds;
        else out[idx] = bv + g1[j] * bv + g2[j] * delta[idx] * ds;
    }
}

__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst, int cols,
                                       int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) kThreads + (size_t) threadIdx.x;
    if (idx >= (size_t) rows * (size_t) cols) return;
    const size_t r = idx / (size_t) cols, c = idx % (size_t) cols;
    dst[idx] = f32_from_f16(src[r * (size_t) src_ld + c]);
}

__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv, int n) {
    const int idx = blockIdx.x * kThreads + threadIdx.x;
    if (idx >= n) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    beta_out[idx] = 1.0f / (1.0f + expf(-beta[idx]));
}

// LoopCD-Hidden, one block per (segment, row): a segment is a row's hc streams together (the v3 default, "global"
// RMS match) or one stream ("per_stream").  grid(hc_dim / seg, n_tok)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ out, float omega, int hc_dim, int seg, int rms_match) {
    __shared__ float smem[2 * kThreads];
    const int t = blockIdx.y, tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim + (size_t) blockIdx.x * (size_t) seg;
    hc_dim = seg;   // the loops below run over the segment
    float s[2] = {0.0f, 0.0f};
    if (rms_match) {
        for (int i = tid; i < hc_dim; i += kThreads) {
            const float cv = m_cur[base + i];
            const float bv = cv + omega * (cv - m_ref[base + i]);
            s[0] += cv * cv;
            s[1] += bv * bv;
        }
        block_sum_n<2>(s, smem);
    }
    const float scale = rms_match ? sqrtf(s[0] / (float) hc_dim + kRmsEps) / sqrtf(s[1] / (float) hc_dim + kRmsEps) : 1.0f;
    for (int i = tid; i < hc_dim; i += kThreads) {
        const float cv = m_cur[base + i];
        out[base + i] = (cv + omega * (cv - m_ref[base + i])) * scale;
    }
}

unsigned tiles(int n, int per) { return (unsigned) ((n + per - 1) / per); }

// ================================ loading ================================

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool is_gdn_target(LoopTarget t) { return (int) t <= (int) LoopTarget::kGdnOut; }
bool is_qsa_target(LoopTarget t) { return (int) t >= (int) LoopTarget::kQsaQ && (int) t <= (int) LoopTarget::kQsaO; }

// The (in, out) widths of each target's base projection in Talus's layouts (verify.cpp / prefill.cpp buffers).
void target_dims(const core::ModelGeometry& g, LoopTarget t, int64_t& in, int64_t& out) {
    const int64_t N = g.n_embd;
    switch (t) {
        case LoopTarget::kGdnQkv: in = N; out = g.ssm_conv_channels; return;
        case LoopTarget::kGdnZ: in = N; out = g.ssm_value_dim; return;
        case LoopTarget::kGdnA:
        case LoopTarget::kGdnB: in = N; out = g.ssm_v_heads; return;
        case LoopTarget::kGdnOut: in = g.ssm_value_dim; out = N; return;
        case LoopTarget::kQsaQ: in = N; out = g.n_head * 2 * g.head_dim; return;   // q | gate rows per head
        case LoopTarget::kQsaK:
        case LoopTarget::kQsaV: in = N; out = g.n_head_kv * g.head_dim; return;
        case LoopTarget::kQsaO: in = g.n_head * g.head_dim; out = N; return;
        case LoopTarget::kMoeGate: in = N; out = g.n_expert; return;
        case LoopTarget::kShGate:
        case LoopTarget::kShUp: in = N; out = g.n_ff_shexp; return;
        case LoopTarget::kShDown: in = g.n_ff_shexp; out = N; return;
        default: in = out = 0; return;
    }
}

// GDN value-head order.  The adapters were trained on the HF checkpoint, whose value heads are GROUPED by key head
// (v = k * R + r, R = HV / HK; HF / vLLM repeat_interleave the q/k heads), while the GGUF this engine reads holds them
// TILED (v = r * HK + k: the GDN kernels take value head v's key head as v % HK, llama.cpp's v-head reorder).  The
// LoRAs that touch value heads follow the GGUF: the V block of qkv's rows, z's rows, a's / b's rows, and out's input
// columns.  TALUS_LOOP_VHEAD_ORDER=asis keeps the checkpoint's order (what Strata's port did, which is wrong:
// tools/loop_vhead_check.py, docs/LOOPED.md "Value-head order").
bool vhead_tile_on() {
    static const bool v = [] {
        const char* e = std::getenv("TALUS_LOOP_VHEAD_ORDER");
        return !(e != nullptr && std::string(e) == "asis");
    }();
    return v;
}
/// The GGUF (tiled) position of HF (grouped) value head `v_hf`.
int64_t vhead_tiled(int64_t v_hf, int64_t hk, int64_t hv) {
    const int64_t R = hv / hk, k = v_hf / R, r = v_hf % R;
    return r * hk + k;
}
/// Reorder a row-major [rows, cols] matrix's value-head blocks: rows [row0, row0 + hv * dv) (by_rows) or columns
/// [0, hv * dv) (by columns), each head a block of `dv` rows / columns.
void vhead_reorder(std::vector<float>& m, int64_t rows, int64_t cols, bool by_rows, int64_t row0, int64_t hk, int64_t hv,
                   int64_t dv) {
    if (hk <= 0 || hv <= hk || hv % hk != 0 || dv <= 0) return;
    std::vector<float> src = m;
    for (int64_t v = 0; v < hv; ++v) {
        const int64_t t = vhead_tiled(v, hk, hv);
        if (by_rows) {
            for (int64_t d = 0; d < dv; ++d)
                std::copy_n(src.begin() + (row0 + v * dv + d) * cols, cols, m.begin() + (row0 + t * dv + d) * cols);
        } else {
            for (int64_t r = 0; r < rows; ++r)
                std::copy_n(src.begin() + r * cols + v * dv, dv, m.begin() + r * cols + t * dv);
        }
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors, const std::string& pfx,
                        const core::ModelGeometry& g, int64_t layer, LoopTarget target, float lora_alpha, int p_idx,
                        int rem_idx, bool per_pass, int max_slot, LoopLoraPair& dst, std::set<std::string>& seen,
                        int& zero_loras, std::string& err) {
    const auto ita = tensors.find(pfx + ".lora_a");
    const auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() && itb == tensors.end()) return true;   // absent is normal (GDN vs QSA, the targets set)
    if (ita == tensors.end() || itb == tensors.end()) { err = "loop adapter: " + pfx + " has only one of lora_a / lora_b"; return false; }
    const bool qsa_layer = core::is_qsa_layer(g, layer);
    if ((is_gdn_target(target) && qsa_layer) || (is_qsa_target(target) && !qsa_layer)) {
        err = "loop adapter: " + pfx + " targets layer " + std::to_string(layer) + ", which is a " +
              (qsa_layer ? "QSA" : "GDN") + " layer in this model";
        return false;
    }
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int64_t in_dim = ta.shape[1], out_dim = tb.shape[0];
    int64_t want_in = 0, want_out = 0;
    target_dims(g, target, want_in, want_out);
    if (in_dim != want_in || out_dim != want_out) {
        err = "loop adapter: " + pfx + " is [" + std::to_string(out_dim) + " x " + std::to_string(in_dim) +
              "], the model's projection is [" + std::to_string(want_out) + " x " + std::to_string(want_in) + "]";
        return false;
    }
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = lora_alpha > 0.0f ? lora_alpha / (float) rank : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        const auto itp = tensors.find(pfx + ".pass_delta");
        const auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end()) {
            const HostTensor& tp = itp->second;
            const HostTensor& tr = itr->second;
            if (tp.shape.size() != 2 || tr.shape.size() != 2 || tp.shape[1] != rank || tr.shape[1] != rank ||
                tp.shape[0] < 1 || tr.shape[0] < 1) {
                err = "loop adapter: invalid pass gate shapes for " + pfx;
                return false;
            }
            const int pi = clamp_slot(p_idx, (int) tp.shape[0], max_slot);
            const int ri = clamp_slot(rem_idx, (int) tr.shape[0], max_slot);
            for (int r = 0; r < rank; ++r)
                gate[(size_t) r] += tp.data[(size_t) pi * rank + r] + tr.data[(size_t) ri * rank + r];
            seen.insert(itp->first);
            seen.insert(itr->first);
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int64_t o = 0; o < out_dim; ++o)
        for (int r = 0; r < rank; ++r)
            b_eff[(size_t) o * rank + r] = tb.data[(size_t) o * rank + r] * (gate[(size_t) r] * scale);
    if (std::all_of(b_eff.begin(), b_eff.end(), [](float v) { return v == 0.0f; })) {   // a no-op: not uploaded
        ++zero_loras;
        seen.insert(ita->first);
        seen.insert(itb->first);
        return true;
    }
    std::vector<float> a_ord;   // out's A with its input columns in the GGUF's value-head order
    if (vhead_tile_on() && is_gdn_target(target)) {
        const int64_t HK = g.ssm_k_heads, HV = g.ssm_v_heads, DV = HV > 0 ? g.ssm_value_dim / HV : 0;
        const int64_t KD = g.ssm_k_heads * g.ssm_state_size;   // q and k blocks of qkv: key heads, untouched
        switch (target) {
            case LoopTarget::kGdnQkv: vhead_reorder(b_eff, out_dim, rank, true, 2 * KD, HK, HV, DV); break;
            case LoopTarget::kGdnZ: vhead_reorder(b_eff, out_dim, rank, true, 0, HK, HV, DV); break;
            case LoopTarget::kGdnA:
            case LoopTarget::kGdnB: vhead_reorder(b_eff, out_dim, rank, true, 0, HK, HV, 1); break;
            case LoopTarget::kGdnOut:
                a_ord = ta.data;
                vhead_reorder(a_ord, rank, in_dim, false, 0, HK, HV, DV);
                break;
            default: break;
        }
    }
    dst.a = st.upload_f32(a_ord.empty() ? ta.data : a_ord, err);
    if (dst.a == nullptr) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (dst.b_eff == nullptr) return false;
    dst.in_dim = (int) in_dim;
    dst.out_dim = (int) out_dim;
    dst.rank = rank;
    seen.insert(ita->first);
    seen.insert(itb->first);
    return true;
}

// Per-pass vector gates (workspace entry and mixers): base + pass[pi] + rem[ri] when per-pass conditioning is on.
bool fold_vec(const std::map<std::string, HostTensor>& tensors, const HostTensor& base, const std::string& pass_name,
              const std::string& rem_name, bool per_pass, int p_idx, int rem_idx, int max_slot, int64_t width,
              std::vector<float>& out, std::set<std::string>& seen, std::string& err) {
    out = base.data;
    if (!per_pass) return true;
    const auto itp = tensors.find(pass_name);
    const auto itr = tensors.find(rem_name);
    if (itp == tensors.end() || itr == tensors.end()) return true;
    const HostTensor& tp = itp->second;
    const HostTensor& tr = itr->second;
    if (tp.shape.size() != 2 || tr.shape.size() != 2 || tp.shape[1] != width || tr.shape[1] != width ||
        tp.shape[0] < 1 || tr.shape[0] < 1) {
        err = "loop adapter: invalid shapes for " + pass_name + " / " + rem_name;
        return false;
    }
    const int pi = clamp_slot(p_idx, (int) tp.shape[0], max_slot);
    const int ri = clamp_slot(rem_idx, (int) tr.shape[0], max_slot);
    for (int64_t j = 0; j < width; ++j)
        out[(size_t) j] += tp.data[(size_t) pi * width + j] + tr.data[(size_t) ri * width + j];
    seen.insert(itp->first);
    seen.insert(itr->first);
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors,
                     const core::ModelGeometry& g, LoopAdapter& cfg, std::set<std::string>& seen, std::string& err) {
    st.reset();
    st.device = dev;
    auto req = [&](const std::string& name, int64_t want_elems) -> const HostTensor* {
        const auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop adapter: missing tensor '" + name + "'"; return nullptr; }
        if (want_elems >= 0 && (int64_t) it->second.data.size() != want_elems) {
            err = "loop adapter: '" + name + "' has " + std::to_string(it->second.data.size()) + " values, expected " +
                  std::to_string(want_elems);
            return nullptr;
        }
        seen.insert(name);
        return &it->second;
    };
    // T = 1 (the reference's control_t1) keeps one core copy, folded for pass slot (0, 0) and used on pass 0
    const int T = cfg.num_passes, extra_p = T - 1, core_len = cfg.core_len(), core_copies = std::max(1, extra_p);
    const int max_slot = cfg.t_max >= 2 ? std::max(0, cfg.t_max - 2) : -1;
    const int64_t D = cfg.hc_dim;

    // 1. the workspace entry
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight", D);
        const HostTensor* na_w = ns_w ? req("workspace_entry.norm_a.weight", D) : nullptr;
        const HostTensor* ea = na_w ? req("workspace_entry.entry_a", -1) : nullptr;
        const HostTensor* eb = ea ? req("workspace_entry.entry_b", -1) : nullptr;
        const HostTensor* gsb = eb ? req("workspace_entry.g_state_base", D) : nullptr;
        const HostTensor* gmb = gsb ? req("workspace_entry.g_mix_base", D) : nullptr;
        if (gmb == nullptr) return false;
        if (ea->shape.size() != 2 || ea->shape[1] != 2 * D || eb->shape.size() != 2 || eb->shape[0] != D ||
            eb->shape[1] != ea->shape[0] || ea->shape[0] < 1 || ea->shape[0] > kMaxRank) {
            err = "loop adapter: workspace_entry shapes do not match hc_dim " + std::to_string(D) + " (rank <= " +
                  std::to_string(kMaxRank) + ")";
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.we.norm_s_w ? st.upload_f32(na_w->data, err) : nullptr;
        st.we.entry_a = st.we.norm_a_w ? st.upload_f32(ea->data, err) : nullptr;
        st.we.entry_b = st.we.entry_a ? st.upload_f32(eb->data, err) : nullptr;
        if (st.we.entry_b == nullptr) return false;
        for (int p = 1; p < T; ++p) {
            std::vector<float> gs, gm;
            if (!fold_vec(tensors, *gsb, "workspace_entry.g_state_pass", "workspace_entry.g_state_rem",
                          cfg.per_pass_conditioning, p - 1, T - 1 - p, max_slot, D, gs, seen, err) ||
                !fold_vec(tensors, *gmb, "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem",
                          cfg.per_pass_conditioning, p - 1, T - 1 - p, max_slot, D, gm, seen, err))
                return false;
            for (float& v : gs) v = std::tanh(v);
            if (cfg.delta_rms_match)
                for (float& v : gm) v = std::tanh(v);
            st.we.gs_eff.push_back(st.upload_f32(gs, err));
            st.we.gm_eff.push_back(st.upload_f32(gm, err));
            if (st.we.gs_eff.back() == nullptr || st.we.gm_eff.back() == nullptr) return false;
        }
    }
    // 2. the cross-pass mixers: one per core step (alesha's v3), or on the steps that have one (Titus's mixer_layers)
    st.mixers.resize((size_t) core_len);
    cfg.mixer_mask = 0;
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        if (tensors.count(pfx + "norm.weight") == 0) continue;
        if (i < 64) cfg.mixer_mask |= 1ull << i;
        const HostTensor* nw = req(pfx + "norm.weight", D);
        const HostTensor* ma = nw ? req(pfx + "mix_a", -1) : nullptr;
        const HostTensor* mb = ma ? req(pfx + "mix_b", -1) : nullptr;
        const HostTensor* gm = mb ? req(pfx + "gamma", D) : nullptr;
        const HostTensor* dk = gm ? req(pfx + "delta_kappa", D) : nullptr;
        if (dk == nullptr) return false;
        if (ma->shape.size() != 2 || ma->shape[1] != D || mb->shape.size() != 2 || mb->shape[0] != D ||
            mb->shape[1] != ma->shape[0] || ma->shape[0] < 1 || ma->shape[0] > kMaxRank) {
            err = "loop adapter: the mixer of core step " + std::to_string(i) + " does not match hc_dim " + std::to_string(D);
            return false;
        }
        if (cfg.mixer_mask != (1ull << i) && (int) ma->shape[0] != cfg.mixer_rank) {
            err = "loop adapter: the mixers' ranks differ (core step " + std::to_string(i) + ")";
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        CrossPassMixerStepDev& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = mx.norm_w ? st.upload_f32(ma->data, err) : nullptr;
        mx.mix_b = mx.mix_a ? st.upload_f32(mb->data, err) : nullptr;
        if (mx.mix_b == nullptr) return false;
        for (int p = 1; p < T; ++p) {
            std::vector<float> gv, dv;
            if (!fold_vec(tensors, *gm, pfx + "gamma_pass", pfx + "gamma_rem", cfg.per_pass_conditioning, p - 1,
                          T - 1 - p, max_slot, D, gv, seen, err) ||
                !fold_vec(tensors, *dk, pfx + "dkappa_pass", pfx + "dkappa_rem", cfg.per_pass_conditioning, p - 1,
                          T - 1 - p, max_slot, D, dv, seen, err))
                return false;
            if (cfg.delta_rms_match) {
                for (float& v : gv) v = std::tanh(v);
                for (float& v : dv) v = std::tanh(v);
            }
            mx.g_eff.push_back(st.upload_f32(gv, err));
            mx.dk_eff.push_back(st.upload_f32(dv, err));
            if (mx.g_eff.back() == nullptr || mx.dk_eff.back() == nullptr) return false;
        }
    }
    // 3. the core's per-pass LoRAs; 4. the coda's LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    int hooks = 0, max_in = (int) cfg.n_embd;
    st.core_loras.assign((size_t) core_copies * (size_t) core_len * n_tgt, LoopLoraPair{});
    for (int p = 1; p <= core_copies; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                // one folded copy per pass: B carries that pass's gate (the A side is the same for every pass)
                LoopLoraPair& dst = st.core_loras[((size_t) (p - 1) * core_len + i) * n_tgt + t];
                if (!upload_folded_lora(st, tensors, "core_steps." + std::to_string(i) + ".layer." + target_suffix((LoopTarget) t),
                                        g, cfg.core_start + i, (LoopTarget) t, cfg.lora_alpha, p - 1, std::max(0, T - 1 - p),
                                        cfg.per_pass_conditioning, max_slot, dst, seen, cfg.zero_loras, err))
                    return false;
                if (dst.valid()) { ++hooks; max_in = std::max(max_in, dst.in_dim); }
            }
    const int n_coda = std::max(0, std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end)));
    cfg.coda_lora_layers = n_coda;
    st.coda_loras.assign((size_t) n_coda * n_tgt, LoopLoraPair{});
    for (int j = 0; j < n_coda; ++j)
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + t];
            if (!upload_folded_lora(st, tensors, "coda." + std::to_string(j) + "." + target_suffix((LoopTarget) t), g,
                                    cfg.core_end + j, (LoopTarget) t, cfg.lora_alpha, -1, -1, false, max_slot, dst, seen,
                                    cfg.zero_loras, err))
                return false;
            if (dst.valid()) { ++hooks; max_in = std::max(max_in, dst.in_dim); }
        }
    // 5. fixed scratch (the BLAS handle is made on first use, outside any capture)
    for (auto& p : st.d_lora_tmp) {
        p = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
        if (p == nullptr) return false;
    }
    st.max_f16_in_dim = max_in;
    st.d_mix_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = st.d_mix_tmp ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * max_in * sizeof(float), err)) : nullptr;
    st.d_ws_ns = st.d_f16_tmp ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * D * sizeof(float), err)) : nullptr;
    st.d_ws_na = st.d_ws_ns ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * D * sizeof(float), err)) : nullptr;
    st.d_ws_rms = st.d_ws_na ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * cfg.hc * sizeof(float), err)) : nullptr;
    if (st.d_ws_rms == nullptr) return false;
    cfg.total_lora_hooks = hooks;
    cfg.device_bytes = st.bytes;
    st.ready = true;
    return true;
}

// Reads the sidecar `<stem>.json`.  The v3 checkpoints keep the loop's settings under "loop_config" (Strata's loader
// read only the top level and fell back to its defaults); both places are read here, loop_config winning.
bool read_sidecar(const std::string& st_path, LoopAdapter& cfg, float& ckpt_omega, int& trained_passes,
                  std::vector<int>& mixer_layers, std::string& note, std::string& err) {
    std::string jpath = st_path;
    const std::string ext = ".safetensors";
    if (jpath.size() > ext.size() && jpath.compare(jpath.size() - ext.size(), ext.size(), ext) == 0)
        jpath.replace(jpath.size() - ext.size(), ext.size(), ".json");
    else
        jpath += ".json";
    std::ifstream jf(jpath);
    if (!jf) {
        note = "no sidecar " + jpath + ": Strata's defaults (core [16,32), coda 8, alpha 32, gated_workspace)";
        return true;
    }
    cfg.sidecar_path = jpath;
    const std::string txt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) {
        err = "loop adapter: cannot parse " + jpath;
        return false;
    }
    const JsonVal* lc = root.get("loop_config");
    auto find = [&](const char* k) -> const JsonVal* {
        const JsonVal* v = lc ? lc->get(k) : nullptr;
        return v ? v : root.get(k);
    };
    auto get_int = [&](const char* k, int& dst) {
        const JsonVal* v = find(k);
        if (v && v->type == JsonVal::kNum) dst = (int) v->num;
    };
    if (const JsonVal* v = root.get("version"); v && v->type == JsonVal::kNum) cfg.format_version = (int) v->num;
    if (const JsonVal* v = root.get("arch"); v && v->type == JsonVal::kStr && v->str != "qwen4_exp") {
        err = "loop adapter: " + jpath + " is for arch '" + v->str + "', not qwen4_exp";
        return false;
    }
    get_int("core_start", cfg.core_start);
    get_int("core_end", cfg.core_end);
    get_int("coda_lora_layers", cfg.coda_lora_layers);
    get_int("num_passes", trained_passes);
    // T_max: top level (merged checkpoints), then loop_config's T_max / t_max; null or absent = no cap
    for (const JsonVal* v : {root.get("T_max"), lc ? lc->get("T_max") : nullptr, lc ? lc->get("t_max") : nullptr})
        if (v && v->type == JsonVal::kNum) { cfg.t_max = (int) v->num; break; }
    if (const JsonVal* v = find("lora_alpha"); v && v->type == JsonVal::kNum) cfg.lora_alpha = (float) v->num;
    if (const JsonVal* v = find("per_pass_conditioning"); v && v->type == JsonVal::kBool) cfg.per_pass_conditioning = v->b;
    if (const JsonVal* v = find("mode"); v && v->type == JsonVal::kStr) cfg.mode = v->str;
    if (const JsonVal* v = find("loop_cd_omega"); v && v->type == JsonVal::kNum) ckpt_omega = (float) v->num;
    if (const JsonVal* v = find("loop_cd_ref"); v && v->type == JsonVal::kStr) {
        if (v->str != "prev" && v->str != "first") { err = "loop adapter: unknown loop_cd_ref '" + v->str + "'"; return false; }
        cfg.cd_ref_first = v->str == "first";
    }
    if (const JsonVal* v = find("loop_cd_rms_match"); v && v->type == JsonVal::kBool) cfg.cd_rms_match = v->b;
    // Titus's v3 exports (loopedqwen-next) name their forms; absent = alesha's v3 defaults (mul_ref_rms, global, no
    // delta RMS match), as loopedqwen-next's own v3 reader assumes
    if (const JsonVal* v = find("loop_cd_rms_mode"); v && v->type == JsonVal::kStr) {
        if (v->str != "global" && v->str != "per_stream") { err = "loop adapter: unknown loop_cd_rms_mode '" + v->str + "'"; return false; }
        cfg.cd_rms_per_stream = v->str == "per_stream";
    }
    if (const JsonVal* v = find("s_hat_mode"); v && v->type == JsonVal::kStr) {
        if (v->str != "rms_match" && v->str != "mul_ref_rms") { err = "loop adapter: unknown s_hat_mode '" + v->str + "'"; return false; }
        cfg.s_hat_rms_match = v->str == "rms_match";
    }
    if (const JsonVal* v = find("delta_rms_match"); v && v->type == JsonVal::kBool) cfg.delta_rms_match = v->b;
    if (const JsonVal* v = find("mixer_source"); v && v->type == JsonVal::kStr && v->str != "core_exit") {
        err = "loop adapter: mixer_source '" + v->str + "' is not implemented (only core_exit, the v3 form)";
        return false;
    }
    if (const JsonVal* v = find("mixer_layers"); v && v->type == JsonVal::kArr)
        for (const JsonVal& e : v->arr)
            if (e.type == JsonVal::kNum) mixer_layers.push_back((int) e.num);
    int hidden = 0, hc_count = 0;
    get_int("hidden_size", hidden);
    get_int("hc_count", hc_count);
    if ((hidden > 0 && hidden != cfg.n_embd) || (hc_count > 0 && hc_count != cfg.hc)) {
        err = "loop adapter: " + jpath + " was trained for hidden_size " + std::to_string(hidden) + " x " +
              std::to_string(hc_count) + " streams; the model has " + std::to_string(cfg.n_embd) + " x " +
              std::to_string(cfg.hc);
        return false;
    }
    note = "sidecar " + jpath;
    return true;
}


// ================================ Loop4-HC v3.0 ================================
//
// 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B (Apache-2.0): the sidecar's "version" is "loop4-hc-v3.0-zero-lora".  76 FP32
// (or BF16) tensors: workspace_entry.* (16) and cross_pass_mixers.<layer>.* (15 per mixer layer); zero LoRA anywhere.
constexpr const char* kLoop4hcVersion = "loop4-hc-v3.0-zero-lora";

/// The sidecar's "version" when it is a string ("" otherwise, or without a sidecar).
std::string sidecar_version_string(const std::string& st_path) {
    std::string jpath = st_path;
    const std::string ext = ".safetensors";
    if (jpath.size() > ext.size() && jpath.compare(jpath.size() - ext.size(), ext.size(), ext) == 0)
        jpath.replace(jpath.size() - ext.size(), ext.size(), ".json");
    else
        jpath += ".json";
    std::ifstream jf(jpath);
    if (!jf) return "";
    const std::string txt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) return "";
    const JsonVal* v = root.get("version");
    return v && v->type == JsonVal::kStr ? v->str : "";
}

bool read_sidecar_l4(const std::string& st_path, const core::ModelGeometry& g, LoopAdapter& cfg,
                     std::vector<int>& mixer_layers, int& trained_passes, std::string& err) {
    std::string jpath = st_path;
    const std::string ext = ".safetensors";
    if (jpath.size() > ext.size() && jpath.compare(jpath.size() - ext.size(), ext.size(), ext) == 0)
        jpath.replace(jpath.size() - ext.size(), ext.size(), ".json");
    else
        jpath += ".json";
    std::ifstream jf(jpath);
    if (!jf) { err = "loop adapter: Loop4-HC needs its sidecar " + jpath; return false; }
    const std::string txt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) { err = "loop adapter: cannot parse " + jpath; return false; }
    cfg.sidecar_path = jpath;
    auto num = [&](const char* k, double& out) -> bool {
        const JsonVal* v = root.get(k);
        if (v == nullptr || v->type != JsonVal::kNum) { err = "loop adapter: " + jpath + ": '" + k + "' is missing"; return false; }
        out = v->num;
        return true;
    };
    double layers = 0, hidden = 0, hcc = 0, cs = 0, ce = 0, er = 0, mr = 0, qd = 0, tp = 0, eps = 0, lr = 0, clr = 0, rlr = 0;
    if (!num("num_hidden_layers", layers) || !num("hidden_size", hidden) || !num("hc_count", hcc) || !num("core_start", cs) ||
        !num("core_end", ce) || !num("entry_rank", er) || !num("mixer_rank", mr) || !num("query_dim", qd) ||
        !num("max_trained_passes", tp) || !num("rms_eps", eps) || !num("lora_rank", lr) || !num("coda_lora_rank", clr) ||
        !num("router_lora_rank", rlr))
        return false;
    if ((int64_t) layers != g.n_layers || (int64_t) hidden != g.n_embd || (int64_t) hcc != g.hc) {
        err = "loop adapter: " + jpath + " is for " + std::to_string((int64_t) layers) + " layers x " +
              std::to_string((int64_t) hidden) + " x " + std::to_string((int64_t) hcc) + " streams; the model has " +
              std::to_string(g.n_layers) + " x " + std::to_string(g.n_embd) + " x " + std::to_string(g.hc);
        return false;
    }
    if (const JsonVal* v = root.get("num_experts"); v && v->type == JsonVal::kNum && g.n_expert > 0 && (int64_t) v->num != g.n_expert) {
        err = "loop adapter: " + jpath + " is for " + std::to_string((int64_t) v->num) + " experts; the model has " + std::to_string(g.n_expert);
        return false;
    }
    if (lr != 0 || clr != 0 || rlr != 0) {
        err = "loop adapter: " + jpath + " has LoRA ranks " + std::to_string((int) lr) + " / " + std::to_string((int) clr) + " / " +
              std::to_string((int) rlr) + "; only the zero-LoRA Loop4-HC v3.0 export is implemented";
        return false;
    }
    if ((int) qd != loop4hc::kQ) { err = "loop adapter: Loop4-HC query_dim " + std::to_string((int) qd) + " (only 64 is implemented)"; return false; }
    if (er < 1 || er > kMaxRank || mr < 1 || mr > kMaxRank) { err = "loop adapter: Loop4-HC ranks must be 1.." + std::to_string(kMaxRank); return false; }
    if (std::fabs(eps - (double) kRmsEps) > 1e-12) { err = "loop adapter: Loop4-HC rms_eps " + std::to_string(eps) + " (only 1e-6 is implemented)"; return false; }
    if (tp < 2) { err = "loop adapter: Loop4-HC max_trained_passes must be >= 2"; return false; }
    cfg.core_start = (int) cs;
    cfg.core_end = (int) ce;
    cfg.entry_rank = (int) er;
    cfg.mixer_rank = (int) mr;
    cfg.query_dim = (int) qd;
    cfg.max_extra_slots = (int) tp - 1;
    trained_passes = (int) tp;
    const JsonVal* ml = root.get("mixer_layers");
    if (ml == nullptr || ml->type != JsonVal::kArr || ml->arr.empty()) { err = "loop adapter: " + jpath + ": 'mixer_layers' is missing"; return false; }
    for (const JsonVal& e : ml->arr) {
        if (e.type != JsonVal::kNum) { err = "loop adapter: " + jpath + ": bad 'mixer_layers'"; return false; }
        mixer_layers.push_back((int) e.num);
    }
    std::sort(mixer_layers.begin(), mixer_layers.end());
    if (std::adjacent_find(mixer_layers.begin(), mixer_layers.end()) != mixer_layers.end()) { err = "loop adapter: repeated mixer_layers"; return false; }
    if (const JsonVal* v = root.get("loop_cd_omega"); v && v->type == JsonVal::kNum) cfg.cd_omega = (float) v->num;
    return true;
}

// Check the checkpoint's tensors against the format (every missing, extra or wrong-shaped tensor is named), then
// pre-fold every pass's parts and upload.
bool upload_l4(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
               const std::vector<int>& mixer_layers, std::set<std::string>& seen, std::string& err) {
    st.reset();
    st.device = dev;
    const int64_t HC = cfg.hc, N = cfg.n_embd, D = cfg.hc_dim, Q = cfg.query_dim, E = cfg.max_extra_slots;
    // the format: name -> shape
    std::map<std::string, std::vector<int64_t>> want;
    auto common = [&](const std::string& p, int64_t rank, int64_t a_in, const char* self_bias, const char* g1, const char* g2) {
        want[p + "q_proj"] = {HC, N, Q};
        want[p + "k_proj"] = {HC, N, Q};
        want[p + "q_pass_emb"] = {E, HC, Q};
        want[p + "q_rem_emb"] = {E, HC, Q};
        want[p + self_bias] = {HC};
        want[p + "slot_bias"] = {E, HC};
        for (const char* gn : {g1, g2}) {
            want[p + gn + "_base"] = {HC, N};
            want[p + gn + "_pass"] = {E, HC, N};
            want[p + gn + "_rem"] = {E, HC, N};
        }
        (void) rank; (void) a_in;
    };
    common("workspace_entry.", cfg.entry_rank, 2 * D, "anchor_logit_bias", "g_open", "g_mix");
    want["workspace_entry.norm_s.weight"] = {HC, N};
    want["workspace_entry.norm_a.weight"] = {HC, N};
    want["workspace_entry.entry_a"] = {cfg.entry_rank, 2 * D};
    want["workspace_entry.entry_b"] = {D, cfg.entry_rank};
    for (int l : mixer_layers) {
        const std::string p = "cross_pass_mixers." + std::to_string(l) + ".";
        common(p, cfg.mixer_rank, D, "self_logit_bias", "g_state", "gamma");
        want[p + "norm.weight"] = {HC, N};
        want[p + "mix_a"] = {cfg.mixer_rank, D};
        want[p + "mix_b"] = {D, cfg.mixer_rank};
    }
    auto shape_str = [](const std::vector<int64_t>& s) {
        std::string r = "[";
        for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
        return r + "]";
    };
    std::string missing, extra, bad;
    int n_missing = 0, n_extra = 0, n_bad = 0;
    for (const auto& [name, shp] : want) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) { if (n_missing++ < 4) missing += (missing.empty() ? "" : ", ") + name; continue; }
        if (it->second.shape != shp) {
            if (n_bad++ < 4) bad += (bad.empty() ? "" : ", ") + name + " " + shape_str(it->second.shape) + " (want " + shape_str(shp) + ")";
        }
    }
    for (const auto& kv : tensors)
        if (want.count(kv.first) == 0 && n_extra++ < 4) extra += (extra.empty() ? "" : ", ") + kv.first;
    if (n_missing || n_extra || n_bad) {
        err = "loop adapter: not a Loop4-HC v3.0 checkpoint for this model:";
        if (n_missing) err += " " + std::to_string(n_missing) + " missing (" + missing + (n_missing > 4 ? ", ..." : "") + ");";
        if (n_extra) err += " " + std::to_string(n_extra) + " unexpected (" + extra + (n_extra > 4 ? ", ..." : "") + ");";
        if (n_bad) err += " " + std::to_string(n_bad) + " wrong shape (" + bad + (n_bad > 4 ? ", ..." : "") + ");";
        return false;
    }
    for (const auto& kv : want) seen.insert(kv.first);   // every tensor checked by name and shape (T = 1 folds none of them)
    auto T_ = [&](const std::string& n) -> const std::vector<float>& { return tensors.at(n).data; };
    const int T = cfg.num_passes;
    auto slot = [&](int i) { return std::max(0, std::min(i, (int) E - 1)); };   // vllm_loop4hc's _clamp_slot
    auto load_bridge = [&](const std::string& p, bool entry, L4BridgeDev& b) -> bool {
        b.rank = entry ? cfg.entry_rank : cfg.mixer_rank;
        b.q_proj = st.upload_f32(T_(p + "q_proj"), err);
        if (b.q_proj == nullptr) return false;
        {
            const std::vector<float>& kp = T_(p + "k_proj");
            std::vector<float> kt((size_t) HC * Q * N);
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t d = 0; d < N; ++d)
                    for (int64_t q = 0; q < Q; ++q) kt[((size_t) c * Q + q) * N + d] = kp[((size_t) c * N + d) * Q + q];
            if ((b.k_proj_t = st.upload_f32(kt, err)) == nullptr) return false;
        }
        auto one_plus = [&](const std::string& n, float*& dst) -> bool {
            std::vector<float> w = T_(n);
            for (float& v : w) v += 1.0f;
            return (dst = st.upload_f32(w, err)) != nullptr;
        };
        if (!one_plus(p + (entry ? "norm_s.weight" : "norm.weight"), b.norm1)) return false;
        if (entry && !one_plus(p + "norm_a.weight", b.norm2)) return false;
        if ((b.a = st.upload_f32(T_(p + (entry ? "entry_a" : "mix_a")), err)) == nullptr) return false;
        if ((b.b = st.upload_f32(T_(p + (entry ? "entry_b" : "mix_b")), err)) == nullptr) return false;
        const std::vector<float>& qpe = T_(p + "q_pass_emb");
        const std::vector<float>& qre = T_(p + "q_rem_emb");
        const std::vector<float>& sb0 = T_(p + (entry ? "anchor_logit_bias" : "self_logit_bias"));
        const std::vector<float>& sb = T_(p + "slot_bias");
        const char* gn[2] = {entry ? "g_open" : "g_state", entry ? "g_mix" : "gamma"};
        for (int pass = 1; pass < T; ++pass) {
            const int pi = slot(pass - 1), ri = slot(T - 1 - pass);
            std::vector<float> qh((size_t) (HC * Q));
            for (int64_t i = 0; i < HC * Q; ++i) qh[(size_t) i] = qpe[(size_t) (pi * HC * Q + i)] + qre[(size_t) (ri * HC * Q + i)];
            std::vector<float> bias((size_t) (pass + 1) * HC);
            for (int64_t c = 0; c < HC; ++c) bias[(size_t) c] = sb0[(size_t) c];
            for (int j = 1; j <= pass; ++j)
                for (int64_t c = 0; c < HC; ++c) bias[(size_t) (j * HC + c)] = sb[(size_t) (slot(j - 1) * HC + c)];
            float* dq = st.upload_f32(qh, err);
            float* db = dq ? st.upload_f32(bias, err) : nullptr;
            if (db == nullptr) return false;
            b.q_hor.push_back(dq);
            b.bias.push_back(db);
            for (int k = 0; k < 2; ++k) {
                const std::vector<float>& gb = T_(p + gn[k] + "_base");
                const std::vector<float>& gp = T_(p + gn[k] + "_pass");
                const std::vector<float>& gr = T_(p + gn[k] + "_rem");
                std::vector<float> gv((size_t) D);
                for (int64_t j = 0; j < D; ++j)
                    gv[(size_t) j] = std::tanh(gb[(size_t) j] + gp[(size_t) (pi * D + j)] + gr[(size_t) (ri * D + j)]);
                float* dg = st.upload_f32(gv, err);
                if (dg == nullptr) return false;
                (k == 0 ? b.g1 : b.g2).push_back(dg);
            }
        }
        return true;
    };
    if (!load_bridge("workspace_entry.", true, st.l4_entry)) return false;
    st.l4_mix.assign((size_t) cfg.core_len(), L4BridgeDev{});
    cfg.mixer_mask = 0;
    for (int l : mixer_layers) {
        const int i = l - cfg.core_start;
        if (!load_bridge("cross_pass_mixers." + std::to_string(l) + ".", false, st.l4_mix[(size_t) i])) return false;
        cfg.mixer_mask |= 1ull << i;
    }
    cfg.tap_mask = cfg.mixer_mask | (1ull << (cfg.core_len() - 1));   // the mixer steps and the core exit
    cfg.n_taps = __builtin_popcountll(cfg.tap_mask);
    // scratch: the low-rank product's (as the v3 bridges') and the depth attention's s
    st.max_f16_in_dim = (int) N;
    st.d_mix_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_ws_ns = st.d_mix_tmp ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * D * sizeof(float), err)) : nullptr;
    st.d_ws_na = st.d_ws_ns ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * D * sizeof(float), err)) : nullptr;
    st.d_ws_st = st.d_ws_na ? static_cast<float*>(st.alloc_dev((size_t) kChunkTok * D * sizeof(float), err)) : nullptr;
    if (st.d_ws_st == nullptr) return false;
    cfg.device_bytes = st.bytes;
    st.ready = true;
    return true;
}

int l4_slot(const LoopAdapter& la, int tap, int pass) { return 1 + tap * (la.num_passes - 1) + pass; }
}  // namespace

// ================================ public API ================================

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    if (in_core(layer) && ((pass >= 1 && pass < num_passes) || (pass == 0 && num_passes == 1))) {
        const size_t copy = pass >= 1 ? (size_t) (pass - 1) : 0;   // T = 1: pass 0 carries slot (0, 0)
        const size_t idx = (copy * (size_t) core_len() + (size_t) (layer - core_start)) * n_tgt + ti;
        return idx < st.core_loras.size() && st.core_loras[idx].valid() ? &st.core_loras[idx] : nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * n_tgt + ti;
        return idx < st.coda_loras.size() && st.coda_loras[idx].valid() ? &st.coda_loras[idx] : nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (auto& s : g_stores) s.reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const std::string& path, int num_passes, float cd_omega, const core::ModelGeometry& g,
                       std::string& summary, std::string& err, bool prompt_split) {
    loop_adapter_free();
    if (num_passes < 1 || num_passes > 8) {
        err = "loop adapter: --loop-passes must be 1..8 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if ((!g.arch.empty() && g.arch != "qwen4exp") || g.hc <= 0 || g.n_layers <= 0) {
        err = "loop adapter: needs a qwen4exp model (Qwen3.8-Flash-Next, Qwen4-35B-A3B); this model is '" + g.arch + "'";
        return false;
    }
    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.n_layers = g.n_layers;
    cfg.n_embd = g.n_embd;
    cfg.hc = g.hc;
    cfg.hc_dim = g.n_embd * g.hc;
    cfg.ckpt_path = path;
    float ckpt_omega = 0.0f;
    int trained = 0;
    std::string note;
    std::vector<int> mixer_layers;
    if (const std::string ver = sidecar_version_string(path); ver == kLoop4hcVersion) {
        // ---- Loop4-HC v3.0
        cfg.loop4hc = true;
        cfg.format = "loop4hc-v3.0";
        cfg.mode = "depth_attnres";
        cfg.prompt_split = prompt_split;
        cfg.coda_lora_layers = 0;
        cfg.cd_ref_first = true;        // apply_loop_cd_hidden: extrapolate away from pass 0's exit,
        cfg.cd_rms_per_stream = true;   // RMS-matched per stream
        cfg.cd_rms_match = true;
        if (!read_sidecar_l4(path, g, cfg, mixer_layers, trained, err)) return false;
        if (cd_omega >= 0.0f) cfg.cd_omega = cd_omega;
        if (!std::isfinite(cfg.cd_omega)) { err = "loop adapter: --loop-cd-omega must be finite"; return false; }
        if (num_passes > loop4hc::kMaxCand) {
            err = "loop adapter: Loop4-HC runs at most " + std::to_string(loop4hc::kMaxCand) + " passes";
            return false;
        }
        if (cfg.core_start < 2 || cfg.core_end <= cfg.core_start || cfg.core_end > g.n_layers || cfg.core_len() > 64) {
            err = "loop adapter: core [" + std::to_string(cfg.core_start) + ", " + std::to_string(cfg.core_end) +
                  ") does not fit a " + std::to_string(g.n_layers) + "-layer model";
            return false;
        }
        for (int l : mixer_layers)
            if (!cfg.in_core(l)) { err = "loop adapter: mixer layer " + std::to_string(l) + " is outside the core"; return false; }
        std::map<std::string, HostTensor> tensors;
        if (!load_safetensors_cpu(path, tensors, err)) return false;
        const int dev = current_dev();
        std::set<std::string> seen;
        if (!upload_l4(g_stores[dev], dev, tensors, cfg, mixer_layers, seen, err)) {
            g_stores[dev].reset();
            return false;
        }
        std::string ml;
        for (int l : mixer_layers) ml += (ml.empty() ? "" : ",") + std::to_string(l);
        char buf[768];
        std::snprintf(buf, sizeof buf,
                      "Loop4-HC v3.0 T=%d%s (trained %d) core=[%d,%d) entry rank %d, mixers after %s (rank %d), query %d, "
                      "%s, cd_omega=%.3f; %.1f MiB on device; %zu tensors checked and read, 0 unread; sidecar %s",
                      cfg.num_passes, cfg.num_passes == 1 ? " (= the stock model: checked, not run)" : "", trained,
                      cfg.core_start, cfg.core_end, cfg.entry_rank, ml.c_str(), cfg.mixer_rank, cfg.query_dim,
                      cfg.prompt_split ? "Prompt-Split (prompt T=1, generation T)" : "Uniform (prompt and generation T)",
                      cfg.cd_omega, (double) cfg.device_bytes / 1048576.0, seen.size(), cfg.sidecar_path.c_str());
        summary = buf;
        if (cfg.num_passes == 1) {   // T = 1 is the stock model exactly: nothing stays loaded, the stock path runs
            g_stores[dev].reset();
            return true;
        }
        cfg.is_loaded = true;
        cfg.vhead_tiled = vhead_tile_on();
        g_pub = cfg;
        return true;
    } else if (!ver.empty()) {
        err = "loop adapter: sidecar version '" + ver + "' is not a format this engine knows (v3, " + kLoop4hcVersion + ")";
        return false;
    }
    if (prompt_split) { err = "loop adapter: --loop-prompt-split needs a Loop4-HC v3.0 adapter"; return false; }
    if (!read_sidecar(path, cfg, ckpt_omega, trained, mixer_layers, note, err)) return false;
    cfg.cd_omega = cd_omega >= 0.0f ? cd_omega : ckpt_omega;
    if (cfg.format_version != 0 && cfg.format_version != 3) {
        err = "loop adapter: checkpoint format version " + std::to_string(cfg.format_version) +
              " (only version 3, Strata's --loop-adapter format, is supported)";
        return false;
    }
    if (cfg.mode != "gated_workspace") {
        err = "loop adapter: only mode 'gated_workspace' is implemented (the checkpoint says '" + cfg.mode + "')";
        return false;
    }
    // the PLE block (layer 1) and the stock prelude must precede the core
    if (cfg.core_start < 2 || cfg.core_end <= cfg.core_start || cfg.core_end > g.n_layers) {
        err = "loop adapter: core [" + std::to_string(cfg.core_start) + ", " + std::to_string(cfg.core_end) +
              ") does not fit a " + std::to_string(g.n_layers) + "-layer model (it must start at layer 2 or later)";
        return false;
    }
    if (!std::isfinite(cfg.cd_omega)) { err = "loop adapter: --loop-cd-omega must be finite"; return false; }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(path, tensors, err)) return false;
    const int dev = current_dev();
    std::set<std::string> seen;
    if (!upload_to_store(g_stores[dev], dev, tensors, g, cfg, seen, err)) {
        g_stores[dev].reset();
        return false;
    }
    if (!mixer_layers.empty()) {   // the sidecar's mixer_layers must be exactly the core steps that have mixer tensors
        uint64_t want = 0;
        for (int l : mixer_layers)
            if (cfg.in_core(l) && l - cfg.core_start < 64) want |= 1ull << (l - cfg.core_start);
        if (want != cfg.mixer_mask) {
            g_stores[dev].reset();
            err = "loop adapter: the sidecar's mixer_layers do not match the checkpoint's core_steps.*.mixer tensors";
            return false;
        }
    }
    if (cfg.num_passes == 1)   // T = 1 runs no entry or mixer: their per-pass gates are not folded, but not unread either
        for (const auto& kv : tensors)
            if (kv.first.rfind("workspace_entry.", 0) == 0 || kv.first.find(".mixer.") != std::string::npos)
                seen.insert(kv.first);
    cfg.is_loaded = true;
    cfg.vhead_tiled = vhead_tile_on();
    g_pub = cfg;
    // tensors the engine does not read: the training run's DFlash bridges, anything newer
    int ignored_bridges = 0, unread = 0;
    std::string unread_first;
    for (const auto& kv : tensors) {
        if (seen.count(kv.first)) continue;
        if (kv.first.rfind("dflash_bridges.", 0) == 0) { ++ignored_bridges; continue; }
        if (unread++ == 0) unread_first = kv.first;
    }
    char buf[768];
    std::snprintf(buf, sizeof buf,
                  "T=%d%s (trained %d) core=[%d,%d) coda=%d mixers=%d hooks=%d (%d all-zero LoRAs skipped) t_max=%d v%d "
                  "s_hat=%s delta_rms=%d cd_omega=%.3f cd_ref=%s cd_rms=%s vheads=%s; "
                  "%.1f MiB on device; %zu tensors read, %d DFlash bridge tensors ignored, %d unread%s%s; %s",
                  cfg.num_passes, cfg.num_passes == 1 ? " (control: one pass, core slot-0 + coda LoRAs)" : "", trained,
                  cfg.core_start, cfg.core_end, cfg.coda_lora_layers, __builtin_popcountll(cfg.mixer_mask),
                  cfg.total_lora_hooks, cfg.zero_loras, cfg.t_max, cfg.format_version,
                  cfg.s_hat_rms_match ? "rms_match" : "mul_ref_rms", cfg.delta_rms_match ? 1 : 0, cfg.cd_omega,
                  cfg.cd_ref_first ? "first" : "prev", cfg.cd_rms_per_stream ? "per_stream" : "global",
                  vhead_tile_on() ? "tiled" : "asis",
                  (double) cfg.device_bytes / 1048576.0, seen.size(), ignored_bridges, unread,
                  unread > 0 ? " (first: " : "", unread > 0 ? (unread_first + ")").c_str() : "", note.c_str());
    summary = buf;
    return true;
}

int64_t loop_extra_gdn_slots(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    int64_t n = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l)
        if (!core::is_qsa_layer(g, l)) ++n;
    return n * la.extra_passes();
}

int64_t loop_extra_qsa_slots(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    int64_t n = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l)
        if (core::is_qsa_layer(g, l)) ++n;
    return n * la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    const int64_t L = g.n_layers;
    if (layer_hi < 0 || layer_hi > L) layer_hi = L;
    if (layer_lo < 0) layer_lo = 0;
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        if (core::is_qsa_layer(g, l)) s.qsa_slot = g.qsa_layers_below(l);
        else s.gdn_slot = g.gdn_layers_below(l);
        return s;
    };
    std::vector<LoopStep> out;
    const LoopAdapter& la = g_pub;
    if (!la.looped()) {   // unloaded, or T = 1: the stock order (T = 1's LoRAs hang off pass 0)
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s = base_step(l);
            s.materialize_after = l == L - 1 || (l == layer_hi - 1 && layer_hi < L);
            s.pending_before = l > layer_lo;
            out.push_back(s);
        }
        return out;
    }
    // Loop4-HC: the index of core step i among the kept steps (the mixer steps and the core exit), -1 if not kept
    auto tap_of = [&](int64_t i) -> int {
        if (!la.loop4hc || i < 0 || i >= 64 || ((la.tap_mask >> i) & 1ull) == 0) return -1;
        return __builtin_popcountll(la.tap_mask & ((1ull << i) - 1ull));
    };
    // the extra passes' slots follow the range's base slots: [ord0, ord0 + base) then (pass, core layer) in order
    int64_t next_gdn = g.gdn_layers_below(layer_hi), next_qsa = g.qsa_layers_below(layer_hi);
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, la.core_end); ++l) {   // prelude + core pass 0
        LoopStep s = base_step(l);
        s.save_anchor_before = layer_lo == la.core_start && l == la.core_start;
        s.save_anchor_after = l == la.core_start - 1 && layer_hi >= la.core_end;
        s.save_mprev_after = !la.loop4hc && l == la.core_end - 1 && layer_lo <= la.core_start;
        if (la.in_core(l) && layer_lo <= la.core_start) s.tap = tap_of(l - la.core_start);
        out.push_back(s);
    }
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p)
            for (int i = 0; i < la.core_len(); ++i) {
                LoopStep s;
                s.layer = la.core_start + i;
                s.pass = p;
                s.core_step = i;
                if (core::is_qsa_layer(g, s.layer)) s.qsa_slot = next_qsa++;
                else s.gdn_slot = next_gdn++;
                s.run_workspace_entry = i == 0;
                s.run_cross_pass_mixer = !la.loop4hc && la.has_mixer(i);   // Loop4-HC's mixers run after the step
                s.save_mprev_after = !la.loop4hc && i == la.core_len() - 1;
                s.tap = tap_of(i);
                out.push_back(s);
            }
    }
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_end); l < layer_hi; ++l) out.push_back(base_step(l));   // coda
    for (size_t i = 0; i < out.size(); ++i) {
        LoopStep& cur = out[i];
        const bool next_needs_r = i + 1 < out.size() && (out[i + 1].run_workspace_entry ||
                                                         out[i + 1].run_cross_pass_mixer || out[i + 1].save_anchor_before);
        const bool stage_exit = i + 1 == out.size() && layer_hi < L;
        cur.materialize_after = (cur.layer == L - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || cur.tap >= 0 || next_needs_r;
        cur.pending_before = i > 0 && !out[i - 1].materialize_after;
    }
    return out;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0 || pass_idx < 0 || pass_idx >= la.extra_passes()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int D = (int) la.hc_dim, N = (int) la.n_embd, HC = (int) la.hc, rank = la.entry_rank;
    cublasHandle_t blas = blas_for(st, n_tok, cs);
    const float one = 1.0f, zero = 0.0f;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * D;
        const float* s_ptr = m_prev + (size_t) t0 * D;
        float* o_ptr = R_out + (size_t) t0 * D;
        grouped_rmsnorm_kernel<<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(s_ptr, st.we.norm_s_w, st.d_ws_ns,
                                                                                         nullptr, N, HC, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(a_ptr, st.we.norm_a_w, st.d_ws_na,
                                                                                         st.d_ws_rms, N, HC, kRmsEps);
        const bool rms_form = la.s_hat_rms_match || la.delta_rms_match;
        if (rms_form) {   // delta into d_ws_na (its normed anchor is consumed by the A product), then the per-stream combine
            if (blas != nullptr && nt >= kLoopBlasMinTok) {
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, st.we.entry_a, 2 * D, st.d_ws_ns, D, &zero,
                            st.d_mix_tmp, rank);
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, st.we.entry_a + D, 2 * D, st.d_ws_na, D,
                            &one, st.d_mix_tmp, rank);
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, nt, rank, &one, st.we.entry_b, rank, st.d_mix_tmp, rank,
                            &zero, st.d_ws_na, D);
            } else {
                proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                    st.d_ws_ns, D, st.d_ws_na, D, st.we.entry_a, 2 * D, D, st.d_mix_tmp, D, rank, nt);
                cudaMemsetAsync(st.d_ws_na, 0, (size_t) nt * D * sizeof(float), cs);
                ProjBArgs p{};
                p.tmp = st.d_mix_tmp; p.b = st.we.entry_b; p.out_dim = D; p.rank = rank; p.n_tok = nt;
                p.y = st.d_ws_na; p.y_ld = D;
                proj_b_kernel<0><<<dim3(tiles(D, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
            }
            stream_combine_kernel<true><<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx], st.we.gm_eff[(size_t) pass_idx], o_ptr, N,
                HC, la.s_hat_rms_match ? 1 : 0, la.delta_rms_match ? 1 : 0);
        } else if (blas != nullptr && nt >= kLoopBlasMinTok) {
            // entry_a is [rank, 2*D] row-major: its left half reads ns, its right half na (lda = 2*D)
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, st.we.entry_a, 2 * D, st.d_ws_ns, D, &zero,
                        st.d_mix_tmp, rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, st.we.entry_a + D, 2 * D, st.d_ws_na, D, &one,
                        st.d_mix_tmp, rank);
            // delta [nt, D] into d_ws_na (its normed anchor is consumed above)
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, nt, rank, &one, st.we.entry_b, rank, st.d_mix_tmp, rank, &zero,
                        st.d_ws_na, D);
            workspace_combine_delta_kernel<<<dim3(tiles(D, kThreads), (unsigned) nt), kThreads, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx], st.we.gm_eff[(size_t) pass_idx],
                o_ptr, N, HC, D);
        } else {
            proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                st.d_ws_ns, D, st.d_ws_na, D, st.we.entry_a, 2 * D, D, st.d_mix_tmp, D, rank, nt);
            ProjBArgs p{};
            p.tmp = st.d_mix_tmp; p.b = st.we.entry_b; p.out_dim = D; p.rank = rank; p.n_tok = nt;
            p.y = o_ptr; p.anchor = a_ptr; p.ns = st.d_ws_ns; p.rms = st.d_ws_rms;
            p.gs = st.we.gs_eff[(size_t) pass_idx]; p.gm = st.we.gm_eff[(size_t) pass_idx]; p.n_embd = N; p.hc = HC;
            proj_b_kernel<2><<<dim3(tiles(D, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0 || pass_idx < 0 || pass_idx >= la.extra_passes()) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready || core_step < 0 || core_step >= (int) st.mixers.size() || !la.has_mixer(core_step)) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const CrossPassMixerStepDev& mx = st.mixers[(size_t) core_step];
    const int D = (int) la.hc_dim, N = (int) la.n_embd, HC = (int) la.hc, rank = la.mixer_rank;
    cublasHandle_t blas = blas_for(st, n_tok, cs);
    const float one = 1.0f, zero = 0.0f;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * D;
        const float* mp_ptr = m_prev + (size_t) t0 * D;
        float* o_ptr = R_out + (size_t) t0 * D;
        grouped_rmsnorm_kernel<<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(mp_ptr, mx.norm_w, st.d_ws_ns,
                                                                                         nullptr, N, HC, kRmsEps);
        if (la.delta_rms_match) {   // delta into d_ws_na, then the per-stream combine (RMS-matched to x)
            if (blas != nullptr && nt >= kLoopBlasMinTok) {
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, mx.mix_a, D, st.d_ws_ns, D, &zero,
                            st.d_mix_tmp, rank);
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, nt, rank, &one, mx.mix_b, rank, st.d_mix_tmp, rank, &zero,
                            st.d_ws_na, D);
            } else {
                proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                    st.d_ws_ns, D, nullptr, 0, mx.mix_a, D, 0, st.d_mix_tmp, D, rank, nt);
                cudaMemsetAsync(st.d_ws_na, 0, (size_t) nt * D * sizeof(float), cs);
                ProjBArgs p{};
                p.tmp = st.d_mix_tmp; p.b = mx.mix_b; p.out_dim = D; p.rank = rank; p.n_tok = nt;
                p.y = st.d_ws_na; p.y_ld = D;
                proj_b_kernel<0><<<dim3(tiles(D, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
            }
            stream_combine_kernel<false><<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(
                x_ptr, nullptr, st.d_ws_na, mx.dk_eff[(size_t) pass_idx], mx.g_eff[(size_t) pass_idx], o_ptr, N, HC, 0, 1);
        } else if (blas != nullptr && nt >= kLoopBlasMinTok) {
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, mx.mix_a, D, st.d_ws_ns, D, &zero, st.d_mix_tmp,
                        rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, nt, rank, &one, mx.mix_b, rank, st.d_mix_tmp, rank, &zero,
                        st.d_ws_na, D);
            mixer_combine_delta_kernel<<<dim3(tiles(D, kThreads), (unsigned) nt), kThreads, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, D);
        } else {
            proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                st.d_ws_ns, D, nullptr, 0, mx.mix_a, D, 0, st.d_mix_tmp, D, rank, nt);
            ProjBArgs p{};
            p.tmp = st.d_mix_tmp; p.b = mx.mix_b; p.out_dim = D; p.rank = rank; p.n_tok = nt;
            p.y = o_ptr; p.x = x_ptr; p.g = mx.g_eff[(size_t) pass_idx]; p.dk = mx.dk_eff[(size_t) pass_idx];
            proj_b_kernel<1><<<dim3(tiles(D, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
        }
    }
}

namespace {
template <typename TX>
void lora_add_impl(const TX* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target, int n_tok,
                   void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (lp == nullptr || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = st.d_lora_tmp[(int) target];   // one per target: side-stream projections never share it
    constexpr bool kF16 = sizeof(TX) == 2;
    cublasHandle_t blas = blas_for(st, n_tok, cs);
    if (kF16 && lp->in_dim > st.max_f16_in_dim) blas = nullptr;
    const float one = 1.0f, zero = 0.0f;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const TX* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (blas != nullptr && nt >= kLoopBlasMinTok) {
            const float* xf = reinterpret_cast<const float*>(xp);
            int xf_ld = x_ld;
            if (kF16) {
                const size_t total = (size_t) nt * (size_t) lp->in_dim;
                f16_to_f32_rows_kernel<<<(unsigned) ((total + kThreads - 1) / kThreads), kThreads, 0, cs>>>(
                    reinterpret_cast<const uint16_t*>(xp), x_ld, st.d_f16_tmp, lp->in_dim, nt);
                xf = st.d_f16_tmp;
                xf_ld = lp->in_dim;
            }
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xf, xf_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            proj_a_kernel<TX><<<dim3((unsigned) lp->rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                xp, x_ld, nullptr, 0, lp->a, lp->in_dim, 0, tmp, lp->in_dim, lp->rank, nt);
            ProjBArgs p{};
            p.tmp = tmp; p.b = lp->b_eff; p.out_dim = lp->out_dim; p.rank = lp->rank; p.n_tok = nt;
            p.y = yp; p.y_ld = y_ld;
            proj_b_kernel<0><<<dim3(tiles(lp->out_dim, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
        }
    }
}
}  // namespace

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target, int n_tok,
                   void* stream) {
    lora_add_impl<float>(x, x_ld, y, y_ld, pass, layer, target, n_tok, stream);
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                       int n_tok, void* stream) {
    lora_add_impl<uint16_t>(x_f16, x_ld, y, y_ld, pass, layer, target, n_tok, stream);
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate_out,
                          float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<tiles(n, kThreads), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(alpha, beta, dt, ssm_a,
                                                                                                   gate_out, beta_out, hv, n);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || omega == 0.0f || n_tok <= 0) return;
    const int seg = la.cd_rms_per_stream ? (int) la.n_embd : (int) la.hc_dim;
    loop_cd_hidden_kernel<<<dim3((unsigned) (la.hc_dim / seg), (unsigned) n_tok), kThreads, 0,
                            static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega, (int) la.hc_dim, seg,
                                                                 la.cd_rms_match ? 1 : 0);
}


// ================================ step hooks (v3 and Loop4-HC) ================================

namespace {
int64_t g_prompt_end = -1;
}  // namespace

void loop_set_prompt_end(int64_t pos) { g_prompt_end = pos; }
int64_t loop_prompt_end() { return g_prompt_end; }

int loop_ckpt_slots() {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    if (!la.loop4hc) return 3;   // anchor, m_prev, pass 0's output
    return la.looped() ? 1 + la.n_taps * (la.num_passes - 1) : 0;
}

void loop4hc_bridge(int kind, int pass, int core_step, const float* base, const float* const* prev, float* out,
                    int n_tok, const int* prompt, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || !la.loop4hc || n_tok <= 0 || pass < 1 || pass >= la.num_passes) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    if (kind != 0 && (core_step < 0 || core_step >= (int) st.l4_mix.size())) return;
    const L4BridgeDev& b = kind == 0 ? st.l4_entry : st.l4_mix[(size_t) core_step];
    if (b.a == nullptr) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int D = (int) la.hc_dim, N = (int) la.n_embd, HC = (int) la.hc, rank = b.rank, pi = pass - 1;
    cublasHandle_t blas = blas_for(st, n_tok, cs);
    const float one = 1.0f, zero = 0.0f;
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* b_ptr = base + (size_t) t0 * D;
        float* o_ptr = out + (size_t) t0 * D;
        loop4hc::AttnArgs a;
        a.base = b_ptr;
        for (int j = 0; j < pass; ++j) a.prev[j] = prev[j] + (size_t) t0 * D;
        a.K = pass + 1;
        a.q_proj = b.q_proj;
        a.k_proj_t = b.k_proj_t;
        a.q_hor = b.q_hor[(size_t) pi];
        a.bias = b.bias[(size_t) pi];
        a.norm_w = b.norm1;
        a.s_out = st.d_ws_st;
        a.ns_out = st.d_ws_ns;
        a.n = nt; a.D = N; a.hc = HC; a.eps = kRmsEps;
        loop4hc::launch_depth_attn(a, cs);
        // delta = B (A [ns | na]) (entry) or B (A ns) (mixer), into d_ws_na
        if (kind == 0)
            grouped_rmsnorm_kernel<<<dim3((unsigned) HC, (unsigned) nt), kThreads, 0, cs>>>(b_ptr, b.norm2, st.d_ws_na,
                                                                                             nullptr, N, HC, kRmsEps);
        if (blas != nullptr && nt >= kLoopBlasMinTok) {
            if (kind == 0) {
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, b.a, 2 * D, st.d_ws_ns, D, &zero,
                            st.d_mix_tmp, rank);
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, b.a + D, 2 * D, st.d_ws_na, D, &one,
                            st.d_mix_tmp, rank);
            } else {
                cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, D, &one, b.a, D, st.d_ws_ns, D, &zero,
                            st.d_mix_tmp, rank);
            }
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, nt, rank, &one, b.b, rank, st.d_mix_tmp, rank, &zero,
                        st.d_ws_na, D);
        } else {
            if (kind == 0)
                proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                    st.d_ws_ns, D, st.d_ws_na, D, b.a, 2 * D, D, st.d_mix_tmp, D, rank, nt);
            else
                proj_a_kernel<float><<<dim3((unsigned) rank, tiles(nt, kTokTile)), kThreads, 0, cs>>>(
                    st.d_ws_ns, D, nullptr, 0, b.a, D, 0, st.d_mix_tmp, D, rank, nt);
            cudaMemsetAsync(st.d_ws_na, 0, (size_t) nt * D * sizeof(float), cs);
            ProjBArgs p{};
            p.tmp = st.d_mix_tmp; p.b = b.b; p.out_dim = D; p.rank = rank; p.n_tok = nt;
            p.y = st.d_ws_na; p.y_ld = D;
            proj_b_kernel<0><<<dim3(tiles(D, kThreads), tiles(nt, kTokTile)), kThreads, 0, cs>>>(p);
        }
        loop4hc::launch_combine(b_ptr, st.d_ws_st, st.d_ws_na, b.g1[(size_t) pi], b.g2[(size_t) pi], o_ptr,
                                prompt != nullptr ? prompt + t0 : nullptr, nt, N, HC, kRmsEps, cs);
    }
}

void loop_step_before(const LoopStep& s, float* R, float* ck, size_t ck_stride, int n_tok, const int* prompt_dev,
                      bool prompt_host, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t bytes = (size_t) n_tok * (size_t) la.hc_dim * sizeof(float);
    auto slot = [&](int k) { return ck + (size_t) k * ck_stride; };
    if (s.save_anchor_before) cudaMemcpyAsync(slot(0), R, bytes, cudaMemcpyDeviceToDevice, cs);
    if (!la.loop4hc) {   // v3: slot 0 the anchor, 1 m_prev
        if (s.run_workspace_entry) loop_workspace_entry(slot(0), slot(1), R, s.pass - 1, n_tok, stream);
        if (s.run_cross_pass_mixer) loop_cross_pass_mixer(R, slot(1), R, s.pass - 1, s.core_step, n_tok, stream);
        return;
    }
    if (!s.run_workspace_entry) return;
    if (prompt_host) {   // Prompt-Split, prompt rows: the extra pass starts from the anchor
        cudaMemcpyAsync(R, slot(0), bytes, cudaMemcpyDeviceToDevice, cs);
        return;
    }
    const float* prev[loop4hc::kMaxCand] = {};
    const int exit_tap = la.n_taps - 1;
    for (int k = 0; k < s.pass; ++k) prev[k] = slot(l4_slot(la, exit_tap, k));
    loop4hc_bridge(0, s.pass, -1, slot(0), prev, R, n_tok, prompt_dev, stream);
}

void loop_step_after(const LoopStep& s, float* R, float* ck, size_t ck_stride, int n_tok, const int* prompt_dev,
                     bool prompt_host, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const size_t bytes = (size_t) n_tok * (size_t) la.hc_dim * sizeof(float);
    auto slot = [&](int k) { return ck + (size_t) k * ck_stride; };
    const int pass = s.pass;
    if (s.save_anchor_after) cudaMemcpyAsync(slot(0), R, bytes, cudaMemcpyDeviceToDevice, cs);
    if (!la.loop4hc) {   // v3: slot 0 the anchor, 1 m_prev, 2 pass 0's output (the LoopCD reference "first")
        if (s.save_mprev_after) {
            const bool cd = la.cd_omega != 0.0f;
            if (cd && pass == 0 && la.cd_ref_first) cudaMemcpyAsync(slot(2), R, bytes, cudaMemcpyDeviceToDevice, cs);
            if (cd && pass == la.num_passes - 1)   // ref: pass 0's output ("first") or the previous pass's ("prev")
                loop_cd_hidden(R, la.cd_ref_first ? slot(2) : slot(1), R, la.cd_omega, n_tok, stream);
            if (pass < la.num_passes - 1)   // the last pass's output is never read as m_prev
                cudaMemcpyAsync(slot(1), R, bytes, cudaMemcpyDeviceToDevice, cs);
        }
        return;
    }
    if (s.tap < 0) return;
    const int T = la.num_passes, exit_tap = la.n_taps - 1;
    const int cstep = (int) (s.layer - la.core_start);
    if (pass >= 1 && la.has_mixer(cstep) && !prompt_host) {   // the mixer after this layer, over its earlier passes
        const float* prev[loop4hc::kMaxCand] = {};
        for (int k = 0; k < pass; ++k) prev[k] = slot(l4_slot(la, s.tap, k));
        loop4hc_bridge(1, pass, cstep, R, prev, R, n_tok, prompt_dev, stream);
    }
    if (pass < T - 1) {
        if (!prompt_host || (pass == 0 && s.tap == exit_tap))   // prompt rows only need pass 0's exit (m0)
            cudaMemcpyAsync(slot(l4_slot(la, s.tap, pass)), R, bytes, cudaMemcpyDeviceToDevice, cs);
    } else if (s.tap == exit_tap) {   // the last pass's core exit: LoopCD, then Prompt-Split's exit (prompt rows: m0)
        const float* m0 = slot(l4_slot(la, exit_tap, 0));
        if (prompt_host) {
            cudaMemcpyAsync(R, m0, bytes, cudaMemcpyDeviceToDevice, cs);
            return;
        }
        if (la.cd_omega != 0.0f) loop_cd_hidden(R, m0, R, la.cd_omega, n_tok, stream);
        if (prompt_dev != nullptr) loop4hc::launch_prompt_exit(R, m0, prompt_dev, (size_t) n_tok, (size_t) la.hc_dim, cs);
    }
}

}  // namespace strata::kernels
