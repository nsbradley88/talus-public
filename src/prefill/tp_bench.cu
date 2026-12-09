// src/prefill/tp_bench.cu - talus-pf-bench: parity and timing of the Talus prefill kernels against the kernels they
// replace, on synthetic data at Qwen3.8-27B's shapes.
//
//   talus-pf-bench fa [T] [depth ...]      tp_fa (both variants) vs llama.cpp's fattn-mma-f16 (strata::prefill::fattn)
//   talus-pf-bench i8 [T] [type ...]       tp_i8gemm vs llama.cpp's MMQ at the 27B's projection shapes (bitwise + time)
//   talus-pf-bench w4 [T]                  tp_w4a4 pack + GEMM against a host model of the same arithmetic, time vs MMQ
//   talus-pf-bench fuse [T]                swiglu_q8_mmq vs the engine's k_swiglu + MMQ quantize (bitwise + time)
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include "strata/prefill/fattn_prefill.hpp"
#include "strata/prefill/tp_fa.hpp"
#include "strata/prefill/tp_fuse.hpp"
#include "strata/prefill/tp_i8gemm.hpp"
#include "strata/prefill/tp_w4a4.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/tp_moe.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_w16.hpp"
#include "strata/prefill/gemm.hpp"
#include "wmma_gemm.h"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include <dlfcn.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                 \
    do {                                                                                      \
        hipError_t e_ = (x);                                                                  \
        if (e_ != hipSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

template <class F> float time_ms(hipStream_t s, int reps, F f) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    f();   // warm
    CK(hipStreamSynchronize(s));
    CK(hipEventRecord(a, s));
    for (int i = 0; i < reps; ++i) f();
    CK(hipEventRecord(b, s));
    CK(hipEventSynchronize(b));
    float ms = 0.f;
    CK(hipEventElapsedTime(&ms, a, b));
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    return ms / reps;
}

struct Diff { double max_abs = 0, mean_abs = 0, max_ref = 0; size_t nan = 0; };
Diff diff(const std::vector<float>& ref, const std::vector<float>& x) {
    Diff d;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(x[i])) { ++d.nan; continue; }
        const double e = std::fabs((double) ref[i] - x[i]);
        d.max_abs = std::max(d.max_abs, e);
        d.mean_abs += e;
        d.max_ref = std::max(d.max_ref, (double) std::fabs(ref[i]));
    }
    d.mean_abs /= (double) ref.size();
    return d;
}

int bench_fa(int argc, char** argv) {
    const int H = 24, HKV = 4, D = 256;
    int T = argc > 0 ? std::atoi(argv[0]) : 512;
    std::vector<int> depths;
    for (int i = 1; i < argc; ++i) depths.push_back(std::atoi(argv[i]));
    if (depths.empty()) depths = {0, 2048, 8192, 16384, 31744};
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    for (int p0 : depths) {
        const int64_t ctx = (int64_t) p0 + T + 512;   // + the llama.cpp kernel's 256-key stride padding
        const int64_t vt_cells = (ctx + 31) / 32 * 32;
        std::vector<__half> hk((size_t) HKV * ctx * D), hv((size_t) HKV * ctx * D), hvt((size_t) HKV * vt_cells * D);
        for (auto& x : hk) x = __float2half(nd(rng));
        for (auto& x : hv) x = __float2half(nd(rng));
        for (int kvh = 0; kvh < HKV; ++kvh)
            for (int64_t c = 0; c < ctx; ++c)
                for (int d = 0; d < D; ++d)
                    hvt[(((size_t) kvh * (vt_cells / 16) + c / 16) * D + d) * 16 + c % 16] = hv[((size_t) kvh * ctx + c) * D + d];
        std::vector<float> hq((size_t) T * H * D), hg((size_t) T * H * D);
        for (auto& x : hq) x = nd(rng);
        for (auto& x : hg) x = nd(rng);
        void *k, *v, *vt, *mask;
        float *q, *g, *o_ref, *o_new;
        CK(hipMalloc(&k, hk.size() * 2));
        CK(hipMalloc(&v, hv.size() * 2));
        CK(hipMalloc(&vt, hvt.size() * 2));
        CK(hipMalloc(&q, hq.size() * 4));
        CK(hipMalloc(&g, hg.size() * 4));
        CK(hipMalloc(&o_ref, hq.size() * 4));
        CK(hipMalloc(&o_new, hq.size() * 4));
        CK(hipMalloc(&mask, strata::prefill::fattn::mask_bytes(T, p0 + T)));
        CK(hipMemcpy(k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(v, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(vt, hvt.data(), hvt.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(g, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
        const float scale = 1.0f / 16.0f;
        // the reference zeroes K / V past p0 + T (the new kernel reads them as zeros): run it first
        auto ref = [&] { strata::prefill::fattn::attend(q, k, v, o_ref, T, H, HKV, D, ctx, p0, scale, mask, s); };
        const float t_ref = std::getenv("TP_BENCH_FA_NOREF") ? 1.f : time_ms(s, 5, ref);
        if (std::getenv("TP_BENCH_FA_NOREF")) ref();
        std::vector<float> r(hq.size()), x(hq.size());
        CK(hipMemcpy(r.data(), o_ref, r.size() * 4, hipMemcpyDeviceToHost));
        const double flop = 4.0 * T * H * D * ((double) p0 + (T + 1) / 2.0);
        std::printf("fa T %d depth %6d: llama.cpp fattn %8.3f ms (%5.1f TFLOPS)\n", T, p0, t_ref, flop / t_ref / 1e9);
        std::vector<float> xs[8];
        std::vector<int> vars = {1, 2, 3};
        if (const char* e = std::getenv("TP_BENCH_FA_VARIANTS")) {
            vars.clear();
            for (const char* c = e; *c; ++c)
                if (*c >= '1' && *c <= '7') vars.push_back(*c - '0');
        }
        for (int var : vars) {
            auto run = [&] {
                talus::prefill::fa_prefill(q, k, vt, nullptr, o_new, T, H, HKV, D, ctx, vt_cells, p0, scale, var, s);
            };
            const float t = time_ms(s, 5, run);
            CK(hipMemcpy(x.data(), o_new, x.size() * 4, hipMemcpyDeviceToHost));
            xs[var] = x;
            const Diff d = diff(r, x);
            const bool ok = d.nan == 0 && d.max_abs < 2e-2 * std::max(1.0, d.max_ref);
            fails += !ok;
            std::printf("fa T %d depth %6d: tp_fa v%d      %8.3f ms (%5.1f TFLOPS, x%.2f)  max|d| %.3g mean|d| %.3g max|ref| %.3g nan %zu  %s\n",
                        T, p0, var, t, flop / t / 1e9, t_ref / t, d.max_abs, d.mean_abs, d.max_ref, d.nan, ok ? "ok" : "FAIL");
            if (var != vars[0]) {   // bitwise against the first listed variant (longctx: exact rewrites of v3)
                const bool same = std::memcmp(x.data(), xs[vars[0]].data(), x.size() * 4) == 0;
                std::printf("fa T %d depth %6d: v%d vs v%d: %s\n", T, p0, var, vars[0], same ? "bitwise the same" : "DIFFERS");
                fails += !same && std::getenv("TP_BENCH_FA_EXACT") != nullptr;
            }
        }
        // the fused gate: tp_fa(gate) == tp_fa then x * sigmoid(gate)
        talus::prefill::fa_prefill(q, k, vt, g, o_new, T, H, HKV, D, ctx, vt_cells, p0, scale, vars.back(), s);
        std::vector<float> xg(hq.size());
        CK(hipMemcpy(xg.data(), o_new, xg.size() * 4, hipMemcpyDeviceToHost));
        talus::prefill::fa_prefill(q, k, vt, nullptr, o_new, T, H, HKV, D, ctx, vt_cells, p0, scale, vars.back(), s);
        CK(hipMemcpy(x.data(), o_new, x.size() * 4, hipMemcpyDeviceToHost));
        size_t gbad = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const float want = x[i] * (1.0f / (1.0f + std::exp(-hg[i])));
            if (std::fabs(want - xg[i]) > 1e-5f * std::max(1.0f, std::fabs(want))) ++gbad;
        }
        std::printf("fa T %d depth %6d: fused gate %zu mismatches  %s\n", T, p0, gbad, gbad ? "FAIL" : "ok");
        fails += gbad != 0;
        // determinism: the same output when the cells past the chunk hold other values
        {
            std::vector<__half> junk((size_t) 512 * D);
            for (auto& j : junk) j = __float2half(nd(rng) * 100.f);
            for (int kvh = 0; kvh < HKV; ++kvh) {
                CK(hipMemcpy((__half*) k + ((size_t) kvh * ctx + p0 + T) * D, junk.data(), junk.size() * 2, hipMemcpyHostToDevice));
                for (int c = 0; c < 16 && p0 + T + c < vt_cells; ++c) {
                    const int64_t cell = p0 + T + c;
                    for (int d = 0; d < D; ++d)
                        CK(hipMemcpy((__half*) vt + (((size_t) kvh * (vt_cells / 16) + cell / 16) * D + d) * 16 + cell % 16,
                                     &junk[(size_t) c * D + d], 2, hipMemcpyHostToDevice));
                }
            }
            for (int var : vars) {
                talus::prefill::fa_prefill(q, k, vt, nullptr, o_new, T, H, HKV, D, ctx, vt_cells, p0, scale, var, s);
                std::vector<float> y(hq.size());
                CK(hipMemcpy(y.data(), o_new, y.size() * 4, hipMemcpyDeviceToHost));
                const bool same = std::memcmp(y.data(), xs[var].data(), y.size() * 4) == 0;
                std::printf("fa T %d depth %6d: v%d with junk past the chunk: %s\n", T, p0, var,
                            same ? "bitwise the same" : "DIFFERS");
                fails += !same;
            }
        }
        CK(hipFree(k)); CK(hipFree(v)); CK(hipFree(vt)); CK(hipFree(q)); CK(hipFree(g));
        CK(hipFree(o_ref)); CK(hipFree(o_new)); CK(hipFree(mask));
    }
    std::printf("fa: %d failures\n", fails);
    return fails ? 1 : 0;
}

struct I8Acc { int fails = 0; double t_ref = 0, t_new = 0, ops = 0; };
int i8_block_bytes(int t) {
    switch (t) { case 23: return 136; case 21: return 110; case 18: return 98; case 16: return 66; case 20: return 18;
                 case 11: return 110; case 17: return 74; case 22: return 82; case 12: return 144; case 13: return 176;
                 case 8: return 34; case 6: return 22; case 29: return 56; case 14: return 210; default: return 0; }
}
// one dense case: MMQ (when it covers the type) vs tp_i8gemm, bitwise + time.  ref: compare against MMQ (else only time)
void i8_case(int type, int N, int K, int T, I8Acc& acc, std::mt19937& rng, hipStream_t s) {
    namespace MMQ = strata::prefill::mmq;
    static MMQ::Context ctx;
    const int bb = i8_block_bytes(type);
    const bool has_mmq = MMQ::supported(type);
    if (!bb || !talus::prefill::i8x_supported(type)) {
        std::printf("i8: type %d not covered\n", type);
        return;
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    const size_t wb = (size_t) N * (K / (type == 8 || type == 6 || type == 20 ? 32 : 256)) * bb;
    std::vector<uint8_t> hw(wb + 4096, 0);
    for (size_t i = 0; i < wb; ++i) hw[i] = (uint8_t) (rng() & 0xff);
    for (size_t b = 0; b < wb / bb; ++b) {   // every block's FP16 scale(s) to sane values
        __half d = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng)), m = __float2half(ud(rng));
        if (type == 11 || type == 14) std::memcpy(&hw[b * bb + bb - 2], &d, 2);   // Q3_K / Q6_K: d is the last field
        else if (type == 29) {   // IQ1_M: d in the top nibbles of the 4 scale u16s
            uint16_t u; std::memcpy(&u, &d, 2);
            uint16_t* sc = (uint16_t*) &hw[b * bb + 48];
            for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | (((u >> (4 * j)) & 0xf) << 12));
        } else std::memcpy(&hw[b * bb], &d, 2);
        if (type == 12 || type == 13) std::memcpy(&hw[b * bb + 2], &m, 2);   // Q4_K / Q5_K: dmin
    }
    std::vector<float> hx((size_t) T * K);
    for (auto& v : hx) v = nd(rng);
    void *w, *xq;
    float *x, *d_ref, *d_new;
    int32_t *bounds, *ids;
    CK(hipMalloc(&w, hw.size()));
    CK(hipMalloc(&x, hx.size() * 4));
    CK(hipMalloc(&xq, MMQ::q8_bytes(T, K)));
    CK(hipMalloc(&d_ref, (size_t) T * N * 4));
    CK(hipMalloc(&d_new, (size_t) T * N * 4));
    CK(hipMalloc(&bounds, 8));
    CK(hipMalloc(&ids, (size_t) T * 4));
    CK(hipMemcpy(w, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    const int32_t hb[2] = {0, T};
    CK(hipMemcpy(bounds, hb, 8, hipMemcpyHostToDevice));
    MMQ::iota(ids, T, s);
    MMQ::quantize(x, nullptr, xq, has_mmq ? type : 22, K, K, T, s);   // (IQ1_M: the IQ2_S D4 layout)
    float t_ref = -1.f;
    if (has_mmq) {
        MMQ::Product p;
        p.w = w; p.type = type; p.w_rows = N; p.w_cols = K; p.expert_bytes = wb; p.n = 1; p.xq = xq;
        p.bounds = bounds; p.ids = ids; p.total_rows = T; p.max_rows = T; p.dst = d_ref; p.ld_dst = N;
        t_ref = time_ms(s, 5, [&] { ctx.run(p, s); });
    }
    talus::prefill::I8Cache cache;
    if (!cache.add(w, type, N, K, s)) { std::printf("i8: expansion failed (type %d N %d K %d)\n", type, N, K); ++acc.fails; return; }
    const talus::prefill::I8Mat* m = cache.find(w);
    const float t_new = time_ms(s, 5, [&] { talus::prefill::i8gemm(*m, xq, T, d_new, N, s); });
    size_t ndiff = 0;
    double maxd = 0;
    if (has_mmq) {
        std::vector<float> r((size_t) T * N), y((size_t) T * N);
        CK(hipMemcpy(r.data(), d_ref, r.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(y.data(), d_new, y.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < r.size(); ++i) ndiff += std::memcmp(&r[i], &y[i], 4) != 0;
        maxd = diff(r, y).max_abs;
    }
    const double ops = 2.0 * T * N * K;
    acc.fails += ndiff != 0;
    if (has_mmq) acc.t_ref += t_ref;
    acc.t_new += t_new;
    acc.ops += ops;
    std::printf("i8 type %2d N %5d K %5d T %d: MMQ %7.3f ms (%5.1f TOPS)  tp_i8gemm %7.3f ms (%5.1f TOPS, %4.1f%% of 45, x%.2f)  "
                "%zu of %zu outputs differ (max|d| %.3g)  %s\n",
                type, N, K, T, t_ref, has_mmq ? ops / t_ref / 1e9 : 0.0, t_new, ops / t_new / 1e9, ops / t_new / 1e9 / 45.0 * 100.0,
                has_mmq ? t_ref / t_new : 0.0, ndiff, (size_t) T * N, maxd, !has_mmq ? "no-ref" : ndiff ? "DIFF" : "bitwise");
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(xq)); CK(hipFree(d_ref)); CK(hipFree(d_new));
    CK(hipFree(bounds)); CK(hipFree(ids));
}

int bench_i8(int argc, char** argv) {
    int T = argc > 0 ? std::atoi(argv[0]) : 512;
    std::vector<int> types;
    for (int i = 1; i < argc; ++i) types.push_back(std::atoi(argv[i]));
    if (types.empty()) types = {23, 21, 18, 11, 17, 22, 12, 13};   // IQ4_XS IQ3_S IQ3_XXS Q3_K IQ2_XS IQ2_S Q4_K Q5_K
    const int shapes[][2] = {{17408, 5120}, {5120, 17408}, {10240, 5120}, {6144, 5120}, {5120, 6144}, {12288, 5120}, {1024, 5120}};
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(77);
    I8Acc acc;
    for (int type : types)
        for (const auto& sh : shapes) i8_case(type, sh[0], sh[1], T, acc, rng, s);
    std::printf("i8: MMQ %.2f ms, tp_i8gemm %.2f ms over all shapes (x%.2f, %.1f TOPS); %d failures\n", acc.t_ref, acc.t_new,
                acc.t_ref / std::max(1e-9, acc.t_new), acc.ops / acc.t_new / 1e9, acc.fails);
    return acc.fails ? 1 : 0;
}

// one tp_i8gemm launch after one warmup launch (thread-trace target): talus-pf-bench i8one TYPE N K T [REPS]
int bench_i8one(int argc, char** argv) {
    namespace MMQ = strata::prefill::mmq;
    if (argc < 4) { std::fprintf(stderr, "i8one TYPE N K T [REPS]\n"); return 2; }
    const int type = std::atoi(argv[0]), N = std::atoi(argv[1]), K = std::atoi(argv[2]), T = std::atoi(argv[3]);
    const int reps = argc > 4 ? std::atoi(argv[4]) : 1;
    const int bb = i8_block_bytes(type);
    if (!bb || !talus::prefill::i8x_supported(type)) { std::printf("i8one: type %d not covered\n", type); return 2; }
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t wb = (size_t) N * (K / (type == 8 || type == 6 || type == 20 ? 32 : 256)) * bb;
    std::vector<uint8_t> hw(wb + 4096, 0);
    for (size_t i = 0; i < wb; ++i) hw[i] = (uint8_t) (rng() & 0xff);
    for (size_t b = 0; b < wb / bb; ++b) {
        __half d = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng)), m = __float2half(ud(rng));
        if (type == 11 || type == 14) std::memcpy(&hw[b * bb + bb - 2], &d, 2);
        else std::memcpy(&hw[b * bb], &d, 2);
        if (type == 12 || type == 13) std::memcpy(&hw[b * bb + 2], &m, 2);
    }
    std::vector<float> hx((size_t) T * K);
    for (auto& v : hx) v = nd(rng);
    void *w, *xq;
    float *x, *dst;
    CK(hipMalloc(&w, hw.size()));
    CK(hipMalloc(&x, hx.size() * 4));
    CK(hipMalloc(&xq, MMQ::q8_bytes(T, K)));
    CK(hipMalloc(&dst, (size_t) T * N * 4));
    CK(hipMemcpy(w, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    MMQ::quantize(x, nullptr, xq, MMQ::supported(type) ? type : 22, K, K, T, s);
    talus::prefill::I8Cache cache;
    if (!cache.add(w, type, N, K, s)) { std::printf("i8one: expansion failed\n"); return 1; }
    const talus::prefill::I8Mat* m = cache.find(w);
    const float t = time_ms(s, reps, [&] { talus::prefill::i8gemm(*m, xq, T, dst, N, s); });
    std::printf("i8one type %d N %d K %d T %d: %.3f ms (%.1f TOPS)\n", type, N, K, T, t, 2.0 * T * N * K / t / 1e9);
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(xq)); CK(hipFree(dst));
    return 0;
}

// per-model dense shapes (type N K): talus-pf-bench i8m MODEL [T]
//   MODEL: 27b | fn | glm | laguna | all
int bench_i8m(int argc, char** argv) {
    const std::string model = argc > 0 ? argv[0] : "all";
    const int T = argc > 1 ? std::atoi(argv[1]) : 2048;
    struct C { const char* m; int type, n, k; };
    static const C cases[] = {
        // Qwen3.8-27B (UD-IQ4_XS): ffn gate/up/down, attn output, qkv; the mix of types the model uses
        {"27b", 23, 17408, 5120}, {"27b", 23, 5120, 17408}, {"27b", 21, 17408, 5120}, {"27b", 21, 5120, 17408},
        {"27b", 18, 17408, 5120}, {"27b", 13, 17408, 5120}, {"27b", 13, 5120, 17408}, {"27b", 12, 5120, 17408},
        {"27b", 11, 17408, 5120}, {"27b", 22, 17408, 5120}, {"27b", 17, 17408, 5120},
        {"27b", 23, 5120, 6144}, {"27b", 13, 10240, 5120}, {"27b", 12, 1024, 5120},
        {"27b", 14, 17408, 5120}, {"27b", 14, 5120, 17408}, {"27b", 14, 5120, 6144},
        // Flash-Next (Q8_0 dense): attn qkv / q / output, shared expert gate/up
        {"fn", 8, 10240, 2560}, {"fn", 8, 12288, 2560}, {"fn", 8, 2560, 6144}, {"fn", 8, 640, 2560},
        // GLM-5.3-Flash (Q4_K dense): attn q/k/v, output, shared expert, layer 0-2 FFN, q_a
        {"glm", 12, 8192, 4096}, {"glm", 12, 4096, 8192}, {"glm", 12, 4096, 16384}, {"glm", 12, 2048, 4096},
        {"glm", 12, 4096, 2048}, {"glm", 12, 1536, 4096}, {"glm", 12, 12288, 4096}, {"glm", 12, 4096, 12288},
        // Laguna-S-2.1 (Q5_K attention, Q8_0 layer-0 FFN)
        {"laguna", 13, 9216, 3072}, {"laguna", 13, 3072, 9216}, {"laguna", 13, 6144, 3072}, {"laguna", 13, 3072, 6144},
        {"laguna", 8, 12288, 3072}, {"laguna", 8, 3072, 12288},
        // MiMo-V2.6-Flash dense (Q4_K attention qkv / output, Q6_K layer-0 FFN)
        {"mimo", 12, 13568, 4096}, {"mimo", 12, 14848, 4096}, {"mimo", 12, 4096, 8192}, {"mimo", 14, 16384, 4096},
        {"mimo", 14, 4096, 16384},
        // MiMo IQ1_M (no MMQ reference: time only)
        {"iq1m", 29, 2048, 4096}, {"iq1m", 29, 4096, 2048},
    };
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(77);
    I8Acc all;
    for (const char* mm : {"27b", "fn", "glm", "laguna", "mimo", "iq1m"}) {
        if (model != "all" && model != mm) continue;
        I8Acc acc;
        for (const C& c : cases)
            if (!std::strcmp(c.m, mm)) i8_case(c.type, c.n, c.k, T, acc, rng, s);
        std::printf("i8m %s T %d: MMQ %.2f ms, tp_i8gemm %.2f ms (%.1f TOPS, %.1f%% of 45); %d failures\n", mm, T, acc.t_ref,
                    acc.t_new, acc.ops / acc.t_new / 1e9, acc.ops / acc.t_new / 1e9 / 45.0 * 100.0, acc.fails);
        all.fails += acc.fails;
    }
    return all.fails ? 1 : 0;
}

// host model of tp_w4a4: R = H D / 16 per 256-block, symmetric int4 per (row, group)
static void host_rotate(float* v, const int8_t* sg) {   // 256 values in place
    for (int e = 0; e < 256; ++e) v[e] *= (float) sg[e];
    for (int h = 1; h < 256; h <<= 1)
        for (int i = 0; i < 256; ++i)
            if (!(i & h)) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
    for (int e = 0; e < 256; ++e) v[e] *= 0.0625f;
}
static void host_quant_rows(const float* x, int rows, int k, const int8_t* sg, std::vector<int8_t>& q, std::vector<float>& sc) {
    const int G = k / 256;
    q.assign((size_t) rows * k, 0);
    sc.assign((size_t) rows * G, 0.f);
    std::vector<float> v(256);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < G; ++g) {
            std::memcpy(v.data(), x + (size_t) r * k + g * 256, 1024);
            host_rotate(v.data(), sg + g * 256);
            float amax = 0.f;
            for (float a : v) amax = std::max(amax, std::fabs(a));
            const float inv = amax > 0.f ? 7.0f / amax : 0.f;
            for (int e = 0; e < 256; ++e) q[(size_t) r * k + g * 256 + e] = (int8_t) std::min(7.f, std::max(-7.f, std::rint(v[e] * inv)));
            sc[(size_t) r * G + g] = amax / 7.0f;
        }
}


// the engines' SwiGLU (glm k_swiglu_clamp / laguna silu_mul_kernel expression), the fused gate/up reference
__global__ void k_bench_swiglu(const float* g, const float* __restrict__ u, float* o, int64_t n, float limit) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (limit > 0.0f) { gv = fminf(gv, limit); uv = fminf(fmaxf(uv, -limit), limit); }
    o[i] = gv / (1.0f + expf(-gv)) * uv;
}

// ---------------------------------------------------------------------------------------------------------------------
// Prototype (bench only, not in the library): a W4A16-style grouped expert GEMM for IQ4_NL GGUF
// experts - bf16 activations, the weights decoded per 128-value K step into a bf16 LDS tile as bf16(d * kvalue), bf16
// WMMA accumulating in fp32 over the whole K (no per-block scale epilogue).  Numerics differ from MMQ (bf16 rounding of
// x and of d * q).  Layout as tp_moe v6: block = 128 weight rows x up to 128 routed rows, waves 4 row pairs x 2 token
// groups.  Activations bf16 [rows][k] (sorted by expert).
typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
__constant__ float kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__global__ void __launch_bounds__(256) k_bench_moe_bf16_iq4nl(const uint8_t* __restrict__ w, size_t expert_bytes, int k,
                                                              const __bf16* __restrict__ x, const int32_t* __restrict__ bounds,
                                                              const int32_t* __restrict__ ids, float* __restrict__ dst, int64_t ldd) {
#if defined(__gfx1151__) || defined(__gfx1100__)
    constexpr int SS = 136;   // bf16 per tile row (128 + 8)
    __shared__ __attribute__((aligned(16))) __bf16 tile[128 * SS];
    const int e = blockIdx.z;
    const int r0 = bounds[e] + blockIdx.x * 128, r1 = min(bounds[e + 1], r0 + 128);
    if (r0 >= r1) return;
    const int nt = (r1 - r0 + 15) >> 4;
    const int lane = threadIdx.x, wv = threadIdx.y, l16 = lane & 15, hi = lane >> 4, tid = wv * 32 + lane;
    const int rp = wv & 3, tg = wv >> 2;
    const int ntw = (nt + 1 - tg) >> 1;
    const int row0 = blockIdx.y * 128;
    const size_t rowbytes = (size_t) (k / 32) * 18;
    const uint8_t* we = w + (size_t) e * expert_bytes;
    v8f acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    const __bf16* xr[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) xr[b] = x + (size_t) min(r0 + (2 * b + tg) * 16 + l16, r1 - 1) * k;
    for (int k0 = 0; k0 < k; k0 += 128) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // 512 (row, 32-value block) units
            const int u = tid + 256 * i, row = u >> 2, bl = u & 3;
            const uint8_t* bp = we + (size_t) (row0 + row) * rowbytes + (size_t) (k0 / 32 + bl) * 18;
            const uint16_t* hp = (const uint16_t*) bp;
            const float d = __half2float(__ushort_as_half(hp[0]));
            uint16_t qw[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) qw[j] = hp[1 + j];
            __bf16* o = tile + row * SS + bl * 32;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int q = (qw[j >> 1] >> (8 * (j & 1))) & 0xff;
                o[j] = (__bf16) (d * kIq4nlValues[q & 15]);
                o[j + 16] = (__bf16) (d * kIq4nlValues[q >> 4]);
            }
        }
        __syncthreads();
#pragma unroll 2
        for (int kk = 0; kk < 8; ++kk) {
            v16bf A[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) A[a] = *(const v16bf*) &tile[(rp * 32 + a * 16 + l16) * SS + kk * 16];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b >= ntw) break;
                const v16bf B = *(const v16bf*) (xr[b] + k0 + kk * 16);
#pragma unroll
                for (int a = 0; a < 2; ++a) acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(A[a], B, acc[a][b]);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b >= ntw) break;
        const int r = r0 + (2 * b + tg) * 16 + l16;
        if (r >= r1) continue;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int64_t o = (int64_t) (ids ? ids[r] : r) * ldd + row0 + rp * 32 + a * 16 + hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[o + 2 * i] = acc[a][b][i];
        }
    }
#else
    (void) w; (void) expert_bytes; (void) k; (void) x; (void) bounds; (void) ids; (void) dst; (void) ldd;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Flash-Next's native-pack prompt experts (gate/up IQ3_S, down IQ4_NL, n_embd 2560, n_ff 640, top 10 of 512)
// on the int8 kernels (fused::experts_native: native_w11) against the bf16 ones (experts_native_w16), with an FP64
// reference for a few rows of one expert.
//   talus-pf-bench w16 T [E TOPK]
namespace w16b {
constexpr int NE = 2560, NF = 640, GU_ROW = 1100, D_ROW = 360;
constexpr size_t UP_OFF = (size_t) NF * GU_ROW, DOWN_OFF = 2 * UP_OFF, BLOB = DOWN_OFF + (size_t) NE * D_ROW;
constexpr int KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
double h2d(const uint8_t* p) { __half h; std::memcpy(&h, p, 2); return (double) __half2float(h); }
// ggml's dequantize_row_iq3_s / iq4_nl of one row
void deq_iq3s(const uint8_t* row, int k, const uint32_t* grid, double* y) {
    for (int i = 0; i < k / 256; ++i) {
        const uint8_t* x = row + 110 * i;
        const double d = h2d(x);
        const uint8_t *qs = x + 2, *qh = x + 66, *signs = x + 74, *scales = x + 106;
        for (int j = 0; j < 8; ++j) {
            const double db = d * (1 + 2 * ((scales[j / 2] >> (4 * (j & 1))) & 0xf));
            for (int e = 0; e < 8; ++e) {
                const uint32_t g = grid[qs[8 * j + e] | (((qh[j] >> e) & 1) << 8)];
                const uint8_t sb = signs[4 * j + e / 2];
                for (int v = 0; v < 4; ++v) {
                    const int bit = 4 * (e & 1) + v;
                    y[256 * i + 32 * j + 4 * e + v] = db * (double) ((g >> (8 * v)) & 0xff) * (((sb >> bit) & 1) ? -1.0 : 1.0);
                }
            }
        }
    }
}
void deq_iq4nl(const uint8_t* row, int k, double* y) {
    for (int i = 0; i < k / 32; ++i) {
        const uint8_t* x = row + 18 * i;
        const double d = h2d(x);
        for (int j = 0; j < 16; ++j) { y[32 * i + j] = d * KV[x[2 + j] & 15]; y[32 * i + j + 16] = d * KV[x[2 + j] >> 4]; }
    }
}
// a native activation row (k values) dequantized
void deq_act(const uint8_t* a, int k, double* y) {
    for (int u = 0; u < k / 64; ++u) {
        const uint8_t* p = a + 80 * u;
        float d[2]; std::memcpy(d, p + 64, 8);
        for (int j = 0; j < 64; ++j) y[64 * u + j] = (double) (int8_t) p[j] * d[j / 32];
    }
}
double rel(const std::vector<double>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += (a[i] - b[i]) * (a[i] - b[i]); d += b[i] * b[i]; }
    return std::sqrt(n / (d + 1e-300));
}
}  // namespace w16b


// the hyper-connection down projection (N 320, K 10240, BF16 -> FP32, token stride K + 64) on hipBLASLt (the
// loaded tuning table's solution, as the engine's Gemm::bf16) against pfg::kernel_hcd_exact forced (no solution-id check):
// bitwise compare + timing per T.   talus-pf-bench hcd T...   (needs STRATA_HIPBLASLT_TUNING)
int bench_hcd(int argc, char** argv) {
    constexpr int64_t N = 320, K = 10240, LDX = K + 64;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, 1 << 20, err)) { std::fprintf(stderr, "Gemm::init: %s\n", err.c_str()); return 2; }
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t) (u >> 16); };
    std::vector<uint16_t> w((size_t) N * K);
    for (auto& v : w) v = bf(0.05f * dist(rng));
    uint16_t* dw;
    CK(hipMalloc(&dw, w.size() * 2));
    CK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice));
    for (int i = 0; i < argc; ++i) {
        const int64_t T = std::atoll(argv[i]);
        std::vector<uint16_t> x((size_t) T * LDX, 0);
        for (int64_t t = 0; t < T; ++t) for (int64_t k = 0; k < K; ++k) x[(size_t) t * LDX + k] = bf(dist(rng));
        uint16_t* dx; float *ya, *yb;
        CK(hipMalloc(&dx, x.size() * 2)); CK(hipMalloc(&ya, (size_t) T * N * 4)); CK(hipMalloc(&yb, (size_t) T * N * 4));
        CK(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemset(ya, 0xff, (size_t) T * N * 4)); CK(hipMemset(yb, 0xee, (size_t) T * N * 4));
        auto blt = [&] { gemm.bf16(dx, dw, ya, T, N, K, 0, 0.0f, LDX); };
        auto ex = [&] { strata_pf_hcdown_exact_bf16(dx, LDX, dw, yb, T, N, K, s); };
        blt(); ex();
        CK(hipStreamSynchronize(s));
        std::vector<float> a((size_t) T * N), b((size_t) T * N);
        CK(hipMemcpy(a.data(), ya, a.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(b.data(), yb, b.size() * 4, hipMemcpyDeviceToHost));
        int64_t diff = 0;
        for (size_t j = 0; j < a.size(); ++j) diff += std::memcmp(&a[j], &b[j], 4) != 0;
        float ta = 1e30f, tb = 1e30f;
        for (int r = 0; r < 3; ++r) { ta = std::min(ta, time_ms(s, 10, blt)); tb = std::min(tb, time_ms(s, 10, ex)); }
        const double fl = 2.0 * T * N * K;
        CK(hipMemset(yb, 0xee, (size_t) T * N * 4));
        const bool took = gemm.bf16_hcd_exact(dx, LDX, dw, yb, T, N, K);   // the engine's dispatch (the solution-id check)
        CK(hipStreamSynchronize(s));
        int64_t diff2 = 0;
        if (took) {
            CK(hipMemcpy(b.data(), yb, b.size() * 4, hipMemcpyDeviceToHost));
            for (size_t j = 0; j < a.size(); ++j) diff2 += std::memcmp(&a[j], &b[j], 4) != 0;
        }
        std::printf("hcd T %6lld: dispatch %s (differing %lld)\n", (long long) T, took ? "TAKES the exact kernel" : "declines (hipBLASLt runs)",
                    (long long) diff2);
        std::printf("hcd T %6lld: hipBLASLt %.3f ms (%.1f TFLOPS)  exact kernel %.3f ms (%.1f TFLOPS)  outputs differing %lld of %lld%s\n",
                    (long long) T, ta, fl / ta / 1e9, tb, fl / tb / 1e9, (long long) diff, (long long) a.size(), diff ? "" : "  BITWISE");
        CK(hipFree(dx)); CK(hipFree(ya)); CK(hipFree(yb));
    }
    return 0;
}

// #11: Q8_0 dense GEMM, dequant_f16_ld + kernel_bk64 (the engine's padded path) vs the loader-decode kernel.
//   talus-pf-bench q8g T N K [T N K ...]   (q6g: the same with Q6_K blocks, strata_pf_gemm_q6k_ld)
int bench_qxg(int qt, int argc, char** argv) {
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(11);
    for (int a = 0; a + 2 < argc; a += 3) {
        const int64_t T = std::atoll(argv[a]), N = std::atoll(argv[a + 1]), K = std::atoll(argv[a + 2]);
        const int64_t bb = qt == 14 ? 210 : 34, be = qt == 14 ? 256 : 32, doff = qt == 14 ? 208 : 0;
        const int64_t rb = K / be * bb, ldw = K + 64, ldx = (K % 2048 == 0) ? K + 64 : K;
        std::vector<uint8_t> hw((size_t) N * rb);
        for (auto& v : hw) v = (uint8_t) rng();
        std::uniform_real_distribution<float> ld(qt == 14 ? -7.5f : -5.5f, qt == 14 ? -4.0f : -2.0f);
        for (int64_t i = 0; i < N * (K / be); ++i) { __half h = __float2half(std::pow(10.0f, ld(rng))); std::memcpy(hw.data() + (size_t) i * bb + doff, &h, 2); }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<uint16_t> hx((size_t) T * ldx);
        for (auto& v : hx) { __half h = __float2half(nd(rng)); std::memcpy(&v, &h, 2); }
        uint8_t* dw; uint16_t *dx, *scr; float *ya, *yb;
        CK(hipMalloc(&dw, hw.size() + 64)); CK(hipMalloc(&dx, hx.size() * 2)); CK(hipMalloc(&scr, (size_t) N * ldw * 2));
        CK(hipMalloc(&ya, (size_t) T * N * 4)); CK(hipMalloc(&yb, (size_t) T * N * 4));
        CK(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemset(ya, 0xff, (size_t) T * N * 4)); CK(hipMemset(yb, 0xee, (size_t) T * N * 4));
        auto deq = [&] { if (!strata::kernels::dequant_f16_ld(qt, dw, 0, N, K, ldw, scr, s)) { std::fprintf(stderr, "dequant_f16_ld declined\n"); std::exit(1); } };
        auto gem = [&] { if (!strata_pf_gemm_f16_ld(dx, ldx, scr, ldw, ya, T, N, K, N, 0.0f, s)) { std::fprintf(stderr, "gemm declined\n"); std::exit(1); } };
        auto ctl = [&] { deq(); gem(); };
        auto tst = [&] { if (!(qt == 14 ? strata_pf_gemm_q6k_ld(dx, ldx, dw, yb, T, N, K, N, 0.0f, s) : strata_pf_gemm_q8_ld(dx, ldx, dw, yb, T, N, K, N, 0.0f, s))) { std::fprintf(stderr, "loader-decode gemm declined\n"); std::exit(1); } };
        ctl(); tst();
        CK(hipStreamSynchronize(s));
        std::vector<float> ca((size_t) T * N), cb((size_t) T * N);
        CK(hipMemcpy(ca.data(), ya, ca.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(cb.data(), yb, cb.size() * 4, hipMemcpyDeviceToHost));
        int64_t diff = 0;
        for (size_t j = 0; j < ca.size(); ++j) diff += std::memcmp(&ca[j], &cb[j], 4) != 0;
        std::vector<float> vc, vt, vd, vg;
        const int qr = std::max(5, (int) (40000 / T));
        for (int w = 0; w < 3; ++w) time_ms(s, qr, ctl);
        for (int r = 0; r < 12; ++r) {
            if (r & 1) { vt.push_back(time_ms(s, qr, tst)); vc.push_back(time_ms(s, qr, ctl)); }
            else { vc.push_back(time_ms(s, qr, ctl)); vt.push_back(time_ms(s, qr, tst)); }
            vd.push_back(time_ms(s, qr, deq)); vg.push_back(time_ms(s, qr, gem));
        }
        auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const float tc = med(vc), tt = med(vt), td = med(vd), tg = med(vg);
        std::printf("%s T %lld N %lld K %lld: dequant %.3f + gemm %.3f, together %.3f ms; loader-decode %.3f ms (%+.1f%%); outputs differing %lld of %lld%s\n",
                    qt == 14 ? "q6g" : "q8g", (long long) T, (long long) N, (long long) K, td, tg, tc, tt, (tt / tc - 1) * 100, (long long) diff, (long long) ca.size(), diff ? "" : "  BITWISE");
        CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(scr)); CK(hipFree(ya)); CK(hipFree(yb));
    }
    return 0;
}

// #12: moe_combine + gr_write_norm_rs vs moe_write_norm_rs on one synthetic layer half.   talus-pf-bench hcf T...
int bench_hcf(int argc, char** argv) {
    namespace P = strata::prefill;
    constexpr int64_t N = 2560, HC = 4, D = N * HC;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (int a = 0; a < argc; ++a) {
        const int64_t T = std::atoll(argv[a]), ldx = D + 64, rows = T * 10;
        std::vector<float> hdm((size_t) rows * N), hsh((size_t) T * N), hw((size_t) rows), hsg((size_t) T), hR((size_t) T * D), hinj((size_t) T * HC), hwn((size_t) D);
        for (auto& v : hdm) v = 0.1f * nd(rng);
        for (auto& v : hsh) v = 0.1f * nd(rng);
        for (auto& v : hw) v = ud(rng) * 0.2f;
        for (auto& v : hsg) v = nd(rng);
        for (auto& v : hR) v = nd(rng);
        for (auto& v : hinj) v = nd(rng);
        for (auto& v : hwn) v = 1.0f + 0.1f * nd(rng);
        std::vector<int32_t> hslot((size_t) rows);
        for (int64_t i = 0; i < rows; ++i) hslot[(size_t) i] = (int32_t) i;
        std::shuffle(hslot.begin(), hslot.end(), rng);   // (the routed rows sit in expert order, a token's slots anywhere)
        float *dm, *sh, *w, *sg, *R, *inj, *wn, *bo, *rs; int32_t* slot; uint16_t* xn;
        CK(hipMalloc(&dm, hdm.size() * 4)); CK(hipMalloc(&sh, hsh.size() * 4)); CK(hipMalloc(&w, hw.size() * 4)); CK(hipMalloc(&sg, hsg.size() * 4));
        CK(hipMalloc(&R, hR.size() * 4)); CK(hipMalloc(&inj, hinj.size() * 4)); CK(hipMalloc(&wn, hwn.size() * 4));
        CK(hipMalloc(&bo, (size_t) T * N * 4)); CK(hipMalloc(&rs, (size_t) T * HC * 4)); CK(hipMalloc(&slot, hslot.size() * 4)); CK(hipMalloc(&xn, (size_t) T * ldx * 2));
        CK(hipMemcpy(dm, hdm.data(), hdm.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(sh, hsh.data(), hsh.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(w, hw.data(), hw.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(sg, hsg.data(), hsg.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(inj, hinj.data(), hinj.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(wn, hwn.data(), hwn.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(slot, hslot.data(), hslot.size() * 4, hipMemcpyHostToDevice));
        const float eps = 1e-5f;
        auto cmb = [&] { P::moe_combine(dm, slot, w, sh, sg, bo, T, s, nullptr); };
        auto wrt = [&] { P::gr_write_norm_rs(R, bo, inj, HC, wn, eps, rs, xn, T, s, nullptr, ldx); };
        auto ctl = [&] { cmb(); wrt(); };
        auto fus = [&] { P::moe_write_norm_rs(dm, slot, w, sh, sg, R, inj, HC, wn, eps, rs, xn, T, s, nullptr, ldx); };
        std::vector<float> Ra((size_t) T * D), Rb((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
        std::vector<uint16_t> xa((size_t) T * ldx), xb((size_t) T * ldx);
        auto one = [&](auto& f, std::vector<float>& oR, std::vector<float>& ors, std::vector<uint16_t>& ox) {
            CK(hipMemcpy(R, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
            CK(hipMemset(xn, 0, (size_t) T * ldx * 2));
            f();
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(oR.data(), R, oR.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(ors.data(), rs, ors.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(ox.data(), xn, ox.size() * 2, hipMemcpyDeviceToHost));
        };
        one(ctl, Ra, ra, xa); one(fus, Rb, rb, xb);
        int64_t dR = 0, drs = 0, dx = 0;
        for (size_t j = 0; j < Ra.size(); ++j) dR += std::memcmp(&Ra[j], &Rb[j], 4) != 0;
        for (size_t j = 0; j < ra.size(); ++j) drs += std::memcmp(&ra[j], &rb[j], 4) != 0;
        for (size_t j = 0; j < xa.size(); ++j) dx += xa[j] != xb[j];
        CK(hipMemcpy(R, hR.data(), hR.size() * 4, hipMemcpyHostToDevice));
        std::vector<float> vc, vf, vm, vw;
        const int qr = std::max(5, (int) (40000 / T));
        for (int w = 0; w < 3; ++w) time_ms(s, qr, ctl);
        for (int r = 0; r < 12; ++r) {
            if (r & 1) { vf.push_back(time_ms(s, qr, fus)); vc.push_back(time_ms(s, qr, ctl)); }
            else { vc.push_back(time_ms(s, qr, ctl)); vf.push_back(time_ms(s, qr, fus)); }
            vm.push_back(time_ms(s, qr, cmb)); vw.push_back(time_ms(s, qr, wrt));
        }
        auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const float tc = med(vc), tf = med(vf), tm = med(vm), tw = med(vw);
        std::printf("hcf T %lld: combine %.3f + write %.3f, together %.3f ms; fused %.3f ms (%+.1f%%); differing R %lld rs %lld xn16 %lld%s\n", (long long) T,
                    tm, tw, tc, tf, (tf / tc - 1) * 100, (long long) dR, (long long) drs, (long long) dx, dR + drs + dx ? "" : "  BITWISE");
        for (void* p : {(void*) dm, (void*) sh, (void*) w, (void*) sg, (void*) R, (void*) inj, (void*) wn, (void*) bo, (void*) rs, (void*) slot, (void*) xn}) CK(hipFree(p));
    }
    return 0;
}

int bench_w16(int argc, char** argv) {
    using namespace w16b;
    namespace F = strata::prefill::fused;
    if (argc < 1) { std::fprintf(stderr, "w16 T [E TOPK]\n"); return 2; }
    const int T = std::atoi(argv[0]), E = argc > 1 ? std::atoi(argv[1]) : 512, TK = argc > 2 ? std::atoi(argv[2]) : 10;
    const int64_t n = (int64_t) T * TK;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(7);
    // experts: random codes, sane fp16 scales at every block's start
    std::vector<uint8_t> hb((size_t) E * BLOB);
    for (auto& v : hb) v = (uint8_t) rng();
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (int e = 0; e < E; ++e) {
        uint8_t* bl = hb.data() + (size_t) e * BLOB;
        for (size_t o = 0; o < DOWN_OFF; o += 110) { __half h = __float2half(ud(rng)); std::memcpy(bl + o, &h, 2); }
        for (size_t o = DOWN_OFF; o < BLOB; o += 18) { __half h = __float2half(ud(rng)); std::memcpy(bl + o, &h, 2); }
    }
    uint8_t* db;
    CK(hipMalloc(&db, hb.size() + 256));
    // TP_BENCH_W16_MIS=2: the blobs 2 bytes off a 4-byte boundary (the GGUF blocks' worst case)
    const size_t mis = std::getenv("TP_BENCH_W16_MIS") ? (size_t) std::atoi(std::getenv("TP_BENCH_W16_MIS")) : 0;
    uint8_t* dbo = db + mis;
    CK(hipMemcpy(dbo, hb.data(), hb.size(), hipMemcpyHostToDevice));
    // routing
    std::vector<int32_t> ids((size_t) n);
    for (int t = 0; t < T; ++t) {
        std::vector<int> sel;
        while ((int) sel.size() < TK) { int e = (int) (rng() % E); if (std::find(sel.begin(), sel.end(), e) == sel.end()) sel.push_back(e); }
        for (int k = 0; k < TK; ++k) ids[(size_t) t * TK + k] = sel[k];
    }
    int32_t *dids, *dslot, *dsrc;
    CK(hipMalloc(&dids, n * 4)); CK(hipMalloc(&dslot, n * 4)); CK(hipMalloc(&dsrc, n * 4));
    CK(hipMemcpy(dids, ids.data(), n * 4, hipMemcpyHostToDevice));
    const size_t gb = F::group_bytes(n, E);
    void* scr;
    CK(hipMalloc(&scr, gb));
    CK(hipMemset(scr, 0, gb));
    F::group(dids, n, TK, E, scr, dslot, dsrc, s);
    // activations
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) T * NE);
    for (auto& v : hx) v = nd(rng);
    float* dx;
    uint8_t* xa;
    CK(hipMalloc(&dx, hx.size() * 4));
    CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&xa, F::act_bytes(T, NE)));
    F::quantize_act_native(dx, T, NE, xa, s);
    uint8_t *ha0, *ha1;
    float *dm0, *dm1;
    CK(hipMalloc(&ha0, F::act_bytes(n, NF))); CK(hipMalloc(&ha1, F::act_bytes(n, NF)));
    CK(hipMalloc(&dm0, (size_t) n * NE * 4)); CK(hipMalloc(&dm1, (size_t) n * NE * 4));
    CK(hipMemset(dm0, 0, (size_t) n * NE * 4)); CK(hipMemset(dm1, 0, (size_t) n * NE * 4));
    const F::NativeGeom g{21, 20, (size_t) GU_ROW, (size_t) D_ROW, UP_OFF, DOWN_OFF};
    std::vector<F::Batch> batches;
    for (int e0 = 0; e0 < E; e0 += F::kMaxBatch) {
        F::Batch b;
        b.e0 = e0; b.e1 = std::min(E, e0 + F::kMaxBatch);
        for (int e = b.e0; e < b.e1; ++e) b.blob[e - e0] = dbo + (size_t) e * BLOB;
        batches.push_back(b);
    }
    auto native = [&] { for (auto& b : batches) F::experts_native(b, g, E, n, scr, xa, dsrc, ha0, dm0, s); };
    auto w16 = [&](int ph) { for (auto& b : batches) F::experts_native_w16(b, g, E, n, scr, xa, dsrc, ha1, dm1, s, ph, true); };
    // TP_BENCH_W16_VS=0,1,2  #9): the fp16 variants interleaved in one process: warm-up, hashes of each arm's outputs from zeroed buffers,
    // then rounds in forward / reverse order, each arm timed over about 300 ms (gate/up, then down).
    if (const char* vs = std::getenv("TP_BENCH_W16_VS")) {
        std::vector<int> arms;
        for (const char* c = vs; *c; ++c) if (*c >= '0' && *c <= '9') arms.push_back(*c - '0');
        const int rounds = std::getenv("TP_BENCH_ROUNDS") ? std::atoi(std::getenv("TP_BENCH_ROUNDS")) : 10;
        const int reps = std::max(5, (int) (60000 / T));
        auto fnv = [](const void* p, size_t b) { const uint8_t* q = (const uint8_t*) p; uint64_t h = 0xcbf29ce484222325ull; for (size_t i = 0; i < b; ++i) { h ^= q[i]; h *= 0x100000001b3ull; } return h; };
        std::vector<uint8_t> ho((size_t) F::act_bytes(n, NF));
        std::vector<float> dmo((size_t) n * NE);
        for (int v : arms) {
            F::w16_bench_set_v(v);
            CK(hipMemset(ha1, 0, ho.size())); CK(hipMemset(dm1, 0, dmo.size() * 4));
            w16(0);
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(ho.data(), ha1, ho.size(), hipMemcpyDeviceToHost));
            CK(hipMemcpy(dmo.data(), dm1, dmo.size() * 4, hipMemcpyDeviceToHost));
            std::printf("w16v T %d V %d hash H %016llx dm %016llx\n", T, v, (unsigned long long) fnv(ho.data(), ho.size()), (unsigned long long) fnv(dmo.data(), dmo.size() * 4));
        }
        F::w16_bench_set_v(arms[0]);
        for (int w = 0; w < 3; ++w) time_ms(s, reps, [&] { w16(0); });
        for (int r = 0; r < rounds; ++r) {
            for (size_t ai = 0; ai < arms.size(); ++ai) {
                const int v = arms[(r & 1) ? arms.size() - 1 - ai : ai];
                F::w16_bench_set_v(v);
                const float tg = time_ms(s, reps, [&] { w16(1); }), td = time_ms(s, reps, [&] { w16(2); });
                std::printf("w16t T %d r %d V %d GU %.3f DN %.3f\n", T, r, v, tg, td);
            }
        }
        return 0;
    }
    native();
    w16(0);
    CK(hipStreamSynchronize(s));
    const float tn = time_ms(s, 5, native), tw = time_ms(s, 5, [&] { w16(0); });
    const float tg = time_ms(s, 5, [&] { w16(1); }), td = time_ms(s, 5, [&] { w16(2); });
    w16(0);   // (the down-only runs read H written by the last gate/up run: the same values)
    CK(hipStreamSynchronize(s));
    const double fgu = 2.0 * n * 1280 * NE, fd = 2.0 * n * NE * NF;
    std::printf("w16 T %d E %d top %d: int8 native %.3f ms (%.1f TOPS)  bf16 %.3f ms (%.1f TOPS, x%.2f): gate/up %.3f ms (%.1f TOPS), "
                "down %.3f ms (%.1f TOPS)\n", T, E, TK, tn, (fgu + fd) / tn / 1e9, tw, (fgu + fd) / tw / 1e9, tn / tw, tg, fgu / tg / 1e9,
                td, fd / td / 1e9);
    // numerics: whole outputs bf16 vs int8, and an FP64 reference for up to 16 rows of the first expert with rows
    std::vector<float> o0((size_t) n * NE), o1((size_t) n * NE);
    CK(hipMemcpy(o0.data(), dm0, o0.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(o1.data(), dm1, o1.size() * 4, hipMemcpyDeviceToHost));
    {
        std::vector<double> a(o1.begin(), o1.end()), b(o0.begin(), o0.end());
        std::printf("  down rows: bf16 vs int8 rel L2 %.3e\n", rel(a, b));
        // the rows that disagree most (a correctness check: the two paths differ by ~1e-2 relative per row)
        int shown = 0;
        size_t nbad = 0;
        for (int64_t p = 0; p < n; ++p) {
            double nn = 0, dd = 0;
            for (int c = 0; c < NE; ++c) { const double x = o1[(size_t) p * NE + c], y = o0[(size_t) p * NE + c]; nn += (x - y) * (x - y); dd += y * y; }
            const double r = std::sqrt(nn / (dd + 1e-300));
            if (r > 0.1) { ++nbad; if (shown++ < 6) std::printf("    row %lld rel %.3e (|int8| %.3e)\n", (long long) p, r, std::sqrt(dd)); }
        }
        std::printf("  rows with rel > 0.1: %zu of %lld\n", nbad, (long long) n);
    }
    if (mis != 0) {   // the same experts 4-byte aligned: the bf16 outputs must be bitwise the misaligned run's
        uint8_t* da;
        CK(hipMalloc(&da, hb.size() + 256));
        CK(hipMemcpy(da, hb.data(), hb.size(), hipMemcpyHostToDevice));
        std::vector<F::Batch> ba = batches;
        for (auto& b : ba) for (int e = b.e0; e < b.e1; ++e) b.blob[e - b.e0] = da + (size_t) e * BLOB;
        for (auto& b : ba) F::experts_native_w16(b, g, E, n, scr, xa, dsrc, ha1, dm1, s, 0, true);
        std::vector<uint8_t> ha((size_t) F::act_bytes(n, NF)), hm((size_t) F::act_bytes(n, NF));
        std::vector<float> oa((size_t) n * NE);
        CK(hipMemcpy(oa.data(), dm1, oa.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(ha.data(), ha1, ha.size(), hipMemcpyDeviceToHost));
        size_t nd = 0; int64_t first = -1;
        for (size_t i = 0; i < oa.size(); ++i) if (std::memcmp(&oa[i], &o1[i], 4)) { ++nd; if (first < 0) first = (int64_t) i; }
        std::printf("  aligned vs misaligned blobs: down outputs differing %zu of %zu (first row %lld col %lld)\n", nd, oa.size(),
                    (long long) (first < 0 ? -1 : first / NE), (long long) (first < 0 ? -1 : first % NE));
        // H: gate/up alone (run the misaligned gate/up again into ha0 and compare codes)
        for (auto& b : batches) F::experts_native_w16(b, g, E, n, scr, xa, dsrc, ha0, dm0, s, 1, true);
        CK(hipMemcpy(hm.data(), ha0, hm.size(), hipMemcpyDeviceToHost));
        size_t nh = 0; int64_t fh = -1;
        for (int64_t r = 0; r < n; ++r) for (int u = 0; u < NF / 64; ++u) for (int j = 0; j < 64; ++j) {
            const size_t o = (size_t) r * (NF / 64) * 80 + (size_t) u * 80 + j;
            if (ha[o] != hm[o]) { ++nh; if (fh < 0) fh = r * NF + 64 * u + j; }
        }
        std::printf("  aligned vs misaligned blobs: H codes differing %zu (first row %lld feature %lld)\n", nh,
                    (long long) (fh < 0 ? -1 : fh / NF), (long long) (fh < 0 ? -1 : fh % NF));
        CK(hipFree(da));
    }
    std::vector<int32_t> tab(4 * E + 2), src((size_t) n);
    CK(hipMemcpy(tab.data(), scr, tab.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(src.data(), dsrc, n * 4, hipMemcpyDeviceToHost));
    const int32_t* cnt = tab.data();
    const int32_t* off = tab.data() + E;
    int ex = 0;
    while (ex < E && cnt[ex] == 0) ++ex;
    const int nr = std::min(16, cnt[ex]);
    std::vector<uint32_t> grid(512);
    F::w16_host_iq3s_grid(grid.data());
    std::vector<uint8_t> xah(F::act_bytes(T, NE)), h0(F::act_bytes(n, NF)), h1(F::act_bytes(n, NF));
    CK(hipMemcpy(xah.data(), xa, xah.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(h0.data(), ha0, h0.size(), hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), ha1, h1.size(), hipMemcpyDeviceToHost));
    const uint8_t* bl = hb.data() + (size_t) ex * BLOB;
    std::vector<double> wg((size_t) NF * NE), wu((size_t) NF * NE), wd((size_t) NE * NF);
    for (int f = 0; f < NF; ++f) { deq_iq3s(bl + (size_t) f * GU_ROW, NE, grid.data(), &wg[(size_t) f * NE]); deq_iq3s(bl + UP_OFF + (size_t) f * GU_ROW, NE, grid.data(), &wu[(size_t) f * NE]); }
    for (int c = 0; c < NE; ++c) deq_iq4nl(bl + DOWN_OFF + (size_t) c * D_ROW, NF, &wd[(size_t) c * NF]);
    std::vector<double> href, hq0, hq1, dr0, dr1, dg0, dg1;
    for (int r = 0; r < nr; ++r) {
        const int p = off[ex] + r;
        std::vector<double> x(NE), h(NF), a0(NF), a1(NF);
        deq_act(xah.data() + (size_t) src[p] * (NE / 64) * 80, NE, x.data());
        for (int f = 0; f < NF; ++f) {
            double gt = 0, up = 0;
            for (int k = 0; k < NE; ++k) { gt += wg[(size_t) f * NE + k] * x[k]; up += wu[(size_t) f * NE + k] * x[k]; }
            h[f] = gt / (1 + std::exp(-gt)) * up;
        }
        deq_act(h0.data() + (size_t) p * (NF / 64) * 80, NF, a0.data());
        deq_act(h1.data() + (size_t) p * (NF / 64) * 80, NF, a1.data());
        href.insert(href.end(), h.begin(), h.end()); hq0.insert(hq0.end(), a0.begin(), a0.end()); hq1.insert(hq1.end(), a1.begin(), a1.end());
        for (int c = 0; c < NE; ++c) {
            double s0 = 0, s1 = 0;
            for (int k = 0; k < NF; ++k) { s0 += wd[(size_t) c * NF + k] * a0[k]; s1 += wd[(size_t) c * NF + k] * a1[k]; }
            dr0.push_back(s0); dr1.push_back(s1);
            dg0.push_back(o0[(size_t) p * NE + c]); dg1.push_back(o1[(size_t) p * NE + c]);
        }
    }
    std::printf("  FP64 reference, expert %d, %d rows: H (int8) vs exact: int8 path %.3e, bf16 path %.3e; down vs its own H: "
                "int8 %.3e, bf16 %.3e\n", ex, nr, rel(hq0, href), rel(hq1, href), rel(dg0, dr0), rel(dg1, dr1));
    CK(hipFree(db)); CK(hipFree(dids)); CK(hipFree(dslot)); CK(hipFree(dsrc)); CK(hipFree(scr)); CK(hipFree(dx)); CK(hipFree(xa));
    CK(hipFree(ha0)); CK(hipFree(ha1)); CK(hipFree(dm0)); CK(hipFree(dm1));
    return 0;
}

// grouped experts: MMQ's grouped launch (strata::prefill::mmq::Context::run, bounds + ids) on random top-k routing
//   talus-pf-bench moe TYPE N K E TOPK T [skew]  (N = w_rows per expert, K = w_cols)
// relative L2 of b against the reference a, and the rows (of n values) with rel > 0.1
static void w16_cmp(const char* what, const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    double num = 0, den = 0;
    size_t bad = 0;
    for (size_t r = 0; r * n < a.size(); ++r) {
        double nn = 0, dd = 0;
        for (size_t i = r * n; i < (r + 1) * n; ++i) { nn += (a[i] - b[i]) * (double) (a[i] - b[i]); dd += (double) a[i] * a[i]; }
        num += nn; den += dd;
        bad += nn > 0.01 * dd;
    }
    std::printf("  %s: rel L2 vs int8 %.3e, rows with rel > 0.1: %zu of %zu\n", what, std::sqrt(num / (den + 1e-30)), bad, a.size() / n);
}

// IQ1_M experts on plain q8_1 rows: the int8 WMMA kernel (tp_moe k_moe1m) against the dp4a grouped kernel
// (strata::kernels::mimo_prefill_moe_mmq_q8, MiMo's IQ1_M gate / up path), bitwise.
//   talus-pf-bench moe1m N K E TOPK T [skew]   (MiMo: 2048 4096 256 8 2048)
int bench_moe1m(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "moe1m N K E TOPK T [skew]\n"); return 2; }
    const int N = std::atoi(argv[0]), K = std::atoi(argv[1]), E = std::atoi(argv[2]), topk = std::atoi(argv[3]), T = std::atoi(argv[4]);
    const double skew = argc > 5 ? std::atof(argv[5]) : 0.0;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(77);
    std::vector<double> wgt(E);
    for (int e = 0; e < E; ++e) wgt[e] = 1.0 / std::pow(1.0 + e, skew);
    std::discrete_distribution<int> pick(wgt.begin(), wgt.end());
    std::vector<int> cnt(E, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<int> sel;
        while ((int) sel.size() < topk) { const int e = pick(rng); if (std::find(sel.begin(), sel.end(), e) == sel.end()) sel.push_back(e); }
        for (int e : sel) ++cnt[e];
    }
    std::vector<int32_t> hb(E + 1, 0);
    for (int e = 0; e < E; ++e) hb[e + 1] = hb[e] + cnt[e];
    const int R = hb[E], mx = *std::max_element(cnt.begin(), cnt.end());
    const int bb = 56;   // block_iq1_m
    const size_t eb = (size_t) N * (K / 256) * bb;
    std::vector<uint8_t> hw(eb * E + 4096);
    for (auto& b : hw) b = (uint8_t) (rng() & 0xff);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (size_t b = 0; b < hw.size() / bb; ++b) {   // a sane fp16 superblock scale in the scales' top nibbles
        const __half d = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng));
        uint16_t u;
        std::memcpy(&u, &d, 2);
        uint16_t* sc = (uint16_t*) &hw[b * bb + 48];
        for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | (((u >> (4 * j)) & 0xf) << 12));
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) R * K);
    for (auto& v : hx) v = nd(rng);
    // a few rows of extreme range (the fragile cases: tiny / huge d)
    for (int r = 0; r < std::min(R, 4); ++r)
        for (int c = 0; c < K; ++c) hx[(size_t) r * K + c] *= (r & 1) ? 1e-4f : 3e3f;
    void *w, *xq;
    float *x, *d0, *d1;
    int32_t *bounds, *ids;
    CK(hipMalloc(&w, hw.size()));
    CK(hipMalloc(&x, hx.size() * 4));
    CK(hipMalloc(&xq, (size_t) R * (K / 32) * 36));
    CK(hipMalloc(&d0, (size_t) R * N * 4));
    CK(hipMalloc(&d1, (size_t) R * N * 4));
    CK(hipMalloc(&bounds, (E + 1) * 4));
    CK(hipMalloc(&ids, (size_t) R * 4));
    CK(hipMemcpy(w, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(bounds, hb.data(), (E + 1) * 4, hipMemcpyHostToDevice));
    {   // ids: a permutation (the scattered store path)
        std::vector<int32_t> hi(R);
        for (int i = 0; i < R; ++i) hi[i] = i;
        std::shuffle(hi.begin(), hi.end(), rng);
        CK(hipMemcpy(ids, hi.data(), (size_t) R * 4, hipMemcpyHostToDevice));
    }
    // the dp4a kernel and the q8_1 quantizer from libtalus_kernels.so (TP_BENCH_TK_LIB overrides the path)
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("moe1m: dlopen %s: %s\n", lp, dlerror()); return 1; }
    using QFn = void (*)(const float*, void*, int64_t, int64_t, void*);
    using MFn = void (*)(int, const void*, int64_t, int64_t, size_t, const void*, const int32_t*, const int32_t*, float*, int64_t,
                         int64_t, int32_t, int64_t, void*, const int32_t*);
    const QFn qf = (QFn) dlsym(lib, "_ZN6strata7kernels18mimo_quantize_q8_1EPKfPvllS3_");
    const MFn mf = (MFn) dlsym(lib, "_ZN6strata7kernels23mimo_prefill_moe_mmq_q8EiPKvllmS2_PKiS4_PfllilPvS4_");
    if (!qf || !mf) { std::printf("moe1m: symbols not found in %s\n", lp); return 1; }
    qf(x, xq, R, K, s);
    auto ref = [&](int64_t maxr) { mf(29, w, K, N, eb, xq, ids, bounds, d0, R, N, E, maxr, s, nullptr); };
    talus::prefill::MoeProduct mp;
    mp.w = w; mp.type = 29; mp.expert_bytes = eb; mp.n = N; mp.k = K; mp.n_experts = E; mp.xq = xq; mp.bounds = bounds;
    mp.ids = ids; mp.total_rows = R; mp.max_rows = T; mp.dst = d1; mp.ld_dst = N;
    if (!talus::prefill::moe_iq1m_q8_1_supported(29, N, K)) { std::printf("moe1m: shape not covered\n"); return 1; }
    CK(hipMemset(d0, 0xff, (size_t) R * N * 4));
    CK(hipMemset(d1, 0x7f, (size_t) R * N * 4));
    ref(T);
    if (!talus::prefill::moe_gemm_iq1m_q8_1(mp, s)) { std::printf("moe1m: launch refused (TP_MOE_IQ1M_X=0?)\n"); return 1; }
    CK(hipStreamSynchronize(s));
    std::vector<float> a((size_t) R * N), b((size_t) R * N);
    CK(hipMemcpy(a.data(), d0, a.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(), d1, b.size() * 4, hipMemcpyDeviceToHost));
    size_t ndiff = 0, first = (size_t) -1;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) { ++ndiff; if (first == (size_t) -1) first = i; }
        num += (a[i] - b[i]) * (double) (a[i] - b[i]);
        den += (double) a[i] * a[i];
    }
    const double ops = 2.0 * N * K * R;
    const float t0 = time_ms(s, 10, [&] { ref(T); }), t1 = time_ms(s, 10, [&] { talus::prefill::moe_gemm_iq1m_q8_1(mp, s); });
    std::printf("moe1m N %d K %d E %d top %d T %d skew %.2f: rows %d (mean %.1f max %d)  dp4a %.3f ms (%.1f TOPS)  wmma %.3f ms "
                "(%.1f TOPS, x%.2f)  %zu differ (rel L2 %.2e) %s\n",
                N, K, E, topk, T, skew, R, (double) R / E, mx, t0, ops / t0 / 1e9, t1, ops / t1 / 1e9, t0 / t1, ndiff,
                std::sqrt(num / (den + 1e-30)), ndiff ? "DIFF" : "bitwise");
    if (ndiff) std::printf("  first diff at row %zu col %zu: dp4a %.9g wmma %.9g\n", first / N, first % N, a[first], b[first]);
    for (int tk : {64, 128}) {   // k_moe1m rows per block: bitwise + time each
        talus::prefill::moe_iq1m_set_tok(tk);
        CK(hipMemset(d1, 0x7f, (size_t) R * N * 4));
        talus::prefill::moe_gemm_iq1m_q8_1(mp, s);
        CK(hipStreamSynchronize(s));
        CK(hipMemcpy(b.data(), d1, b.size() * 4, hipMemcpyDeviceToHost));
        size_t nd = 0;
        for (size_t i = 0; i < a.size(); ++i) nd += std::memcmp(&a[i], &b[i], 4) != 0;
        const float tt = time_ms(s, 10, [&] { talus::prefill::moe_gemm_iq1m_q8_1(mp, s); });
        std::printf("  tok %d: %.3f ms (%.1f TOPS) %zu differ\n", tk, tt, ops / tt / 1e9, nd);
        ndiff += nd;
    }
    talus::prefill::moe_iq1m_set_tok(0);
    size_t ngu = 0;
    {   // fused gate / up + SwiGLU (k_moe1m<GU>) against dp4a gate, dp4a up and the SwiGLU expression
        void* wu;
        CK(hipMalloc(&wu, hw.size()));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = (uint8_t) (hw[i] * 7 + 13);   // another expert set, same scales trick
        for (size_t blk = 0; blk < hw.size() / bb; ++blk) {
            const __half d = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng));
            uint16_t u;
            std::memcpy(&u, &d, 2);
            uint16_t* sc = (uint16_t*) &hw[blk * bb + 48];
            for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | (((u >> (4 * j)) & 0xf) << 12));
        }
        CK(hipMemcpy(wu, hw.data(), hw.size(), hipMemcpyHostToDevice));
        float *gu, *hh;
        CK(hipMalloc(&gu, (size_t) R * N * 4));
        CK(hipMalloc(&hh, (size_t) R * N * 4));
        auto sep = [&] {
            mf(29, w, K, N, eb, xq, ids, bounds, d0, R, N, E, T, s, nullptr);
            mf(29, wu, K, N, eb, xq, ids, bounds, gu, R, N, E, T, s, nullptr);
            const int64_t nn = (int64_t) R * N;
            k_bench_swiglu<<<(unsigned) ((nn + 255) / 256), 256, 0, s>>>(d0, gu, hh, nn, 0.f);
        };
        talus::prefill::MoeProduct pg = mp;
        pg.w_up = wu;
        sep();
        CK(hipMemset(d1, 0x7f, (size_t) R * N * 4));
        if (talus::prefill::moe_gemm_iq1m_q8_1(pg, s)) {
            CK(hipStreamSynchronize(s));
            CK(hipMemcpy(a.data(), hh, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(b.data(), d1, b.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < a.size(); ++i) ngu += std::memcmp(&a[i], &b[i], 4) != 0;
            const float ts = time_ms(s, 5, sep), tf = time_ms(s, 5, [&] { talus::prefill::moe_gemm_iq1m_q8_1(pg, s); });
            const float tg = time_ms(s, 5, [&] { talus::prefill::moe_gemm_iq1m_q8_1(mp, s); });
            std::printf("moe1m gu: dp4a gate+up+swiglu %.3f ms, wmma separate x2 %.3f ms, wmma fused %.3f ms (%.1f TOPS)  %zu differ %s\n",
                        ts, 2 * tg, tf, 2 * ops / tf / 1e9, ngu, ngu ? "DIFF" : "bitwise");
        } else {
            std::printf("moe1m gu: not launched (TP_MOE_IQ1M_GU=0?)\n");
        }
        CK(hipFree(wu)); CK(hipFree(gu)); CK(hipFree(hh));
    }
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(xq)); CK(hipFree(d0)); CK(hipFree(d1)); CK(hipFree(bounds)); CK(hipFree(ids));
    return ndiff || ngu ? 3 : 0;
}


// ---------------------------------------------------------------------------------------------------------------------
// ds-iq1s (talus#103 M3a): DeepSeek V4.1 UD-IQ1_M's IQ1_S experts (gate/up 5120 -> 2304, down 2304 -> 5120, top-6).
//   talus-pf-bench iq1s parity DIR E T        files in DIR (iq1s-gen.py): w_g.bin w_u.bin w_d.bin (E experts each),
//                                             x_gu.f32 [T][5120], x_d.f32 [T][2304], ids.i32 [T][6]; writes
//                                             tl_dec_{g,u,d}.f32 (decode: tk_mmvq_ids per token, g/u as one pair launch)
//                                             tl_mmq_{g,u,d}.f32 (llama.cpp MMQ instance), tl_tp_{g,u,d}.f32 (tp_moe),
//                                             tl_tp_gu.f32 / tl_mmq_gu.f32 (fused SwiGLU vs MMQ g, u + SwiGLU)
//   talus-pf-bench iq1s speed [T ...]         synthetic 384 experts: decode us per layer (g/u pair + down, top-6, ids
//                                             rotating over all experts: no cache reuse) and GB/s; prefill MMQ vs tp_moe
namespace iq1s {
constexpr int kE = 384, kTop = 6, kD = 5120, kF = 2304;
// block bytes of the DeepSeek V4.1 UD-IQ1_M expert types (ds-ids: IQ2_XXS 16, IQ2_XS 17, IQ2_S 22 as well; IQ3_XXS 18:
// the one GSQ-RCO IQ2_XS down tensor, blk.23)
int bbytes(int t) { return t == 19 ? 50 : t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : t == 18 ? 98 : 0; }
using CtxFn = int (*)(int32_t, const void*, void**);
using QFn = int (*)(void*, const float*, void*, int32_t, int32_t, void*);
using IdsFn = int (*)(void*, int, const void*, size_t, const int32_t*, int32_t, const void*, bool, float*, int32_t, int32_t,
                      const void*, float*, void*);
using DsFn = int (*)(int, const void*, size_t, const int32_t*, int, const void*, bool, float*, int, int, void*, const void*, float*, int);
using RpFn = int (*)(const void*, void*, size_t, int, int, int, void*);
struct Tk {
    void* ctx = nullptr;
    QFn q = nullptr;
    IdsFn ids_tk = nullptr;
    DsFn ds = nullptr;
    RpFn rp = nullptr;   // talus_ds_repack_r4 (variant 5 layout), absent in older libs
    // DS_BENCH_PATH: tk (tk_mmvq_ids: mimo_mmvq_ids) or ds (default: talus_ds_mmvq_ids, the llama.cpp-order kernel)
    bool use_ds = true;
    int ver = -1;
    int ids(void* ctx_, int t, const void* w, size_t eb, const int32_t* id, int32_t n, const void* x, bool pid, float* y, int32_t ni,
            int32_t no, const void* w2, float* y2, void* s) {
        if (use_ds) return ds(t, w, eb, id, n, x, pid, y, ni, no, s, w2, y2, ver == 5 && t != 19 ? -1 : ver);
        return ids_tk(ctx_, t, w, eb, id, n, x, pid, y, ni, no, w2, y2, s);
    }
    bool open() {
        const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
        void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
        if (!lib) { std::printf("iq1s: dlopen %s: %s\n", lp, dlerror()); return false; }
        const CtxFn cf = (CtxFn) dlsym(lib, "tk_ctx_create");
        q = (QFn) dlsym(lib, "tk_quantize_q8_1");
        ids_tk = (IdsFn) dlsym(lib, "tk_mmvq_ids");
        ds = (DsFn) dlsym(lib, "talus_ds_mmvq_ids");
        rp = (RpFn) dlsym(lib, "talus_ds_repack_r4");
        if (!cf || !q || !ids_tk || !ds) { std::printf("ids: tk symbols not found\n"); return false; }
        const char* bp = std::getenv("DS_BENCH_PATH");
        use_ds = !(bp && std::string(bp) == "tk");
        if (const char* v = std::getenv("DS_BENCH_VER")) ver = std::atoi(v);
        return cf(0, nullptr, &ctx) == 0;
    }
};
size_t ebytes(int t, int n, int k) { return (size_t) n * (k / 256) * bbytes(t); }
// the variant-5 (R4) copy of E IQ1_S experts N x K at w; other types (or no repack symbol): w itself
const void* r4(Tk& tk, int t, const void* w, int N, int K, int E, hipStream_t s) {
    if (t != 19 || !tk.rp) return w;
    void* d;
    CK(hipMalloc(&d, ebytes(t, N, K) * E));
    if (tk.rp(w, d, ebytes(t, N, K), E, N, K, s) != 0) { std::printf("iq1s: repack refused\n"); std::exit(3); }
    CK(hipStreamSynchronize(s));
    return d;
}
std::vector<uint8_t> rd(const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) { std::printf("iq1s: cannot read %s\n", p.c_str()); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v((size_t) n);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) std::exit(1);
    std::fclose(f);
    return v;
}
void wr(const std::string& p, const float* d, size_t n) {
    FILE* f = std::fopen(p.c_str(), "wb");
    std::fwrite(d, 4, n, f);
    std::fclose(f);
}
template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(hipMalloc(&d, h.size() * sizeof(T) + 4096));
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
std::vector<float> down(const float* d, size_t n) {
    std::vector<float> h(n);
    CK(hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost));
    return h;
}
// the routed rows sorted by expert (stable in (token, slot)): bounds, source token, dst row (t * kTop + slot)
struct Route {
    std::vector<int32_t> bounds, src, dst;
    int max_rows = 0;
};
Route route(const std::vector<int32_t>& ids, int T, int E) {
    Route r;
    std::vector<int> cnt(E, 0);
    for (int i = 0; i < T * kTop; ++i) ++cnt[ids[i]];
    r.bounds.assign(E + 1, 0);
    for (int e = 0; e < E; ++e) r.bounds[e + 1] = r.bounds[e] + cnt[e];
    r.max_rows = *std::max_element(cnt.begin(), cnt.end());
    std::vector<int> fill(r.bounds.begin(), r.bounds.end() - 1);
    r.src.resize(T * kTop);
    r.dst.resize(T * kTop);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < kTop; ++s) {
            const int e = ids[t * kTop + s], i = fill[e]++;
            r.src[i] = t;
            r.dst[i] = t * kTop + s;
        }
    return r;
}

// a routed prompt product set on the device: activations quantized for MMQ in sorted-row order
struct PfSet {
    int T = 0, R = 0, E = 0, max_rows = 0;
    int32_t *bounds = nullptr, *dst_ids = nullptr, *src_ids = nullptr;
};
PfSet pf_set(const std::vector<int32_t>& ids, int T, int E) {
    const Route r = route(ids, T, E);
    PfSet p;
    p.T = T; p.R = T * kTop; p.E = E; p.max_rows = r.max_rows;
    p.bounds = up(r.bounds); p.dst_ids = up(r.dst); p.src_ids = up(r.src);
    return p;
}
// MMQ (llama.cpp instance) or tp_moe on q8 rows xq (sorted order), N x K experts at w, into dst [R][N]
void pf_run(int ty, bool tp, const void* w, int N, int K, const PfSet& p, const void* xq, float* dst, hipStream_t s,
            const void* w_up = nullptr) {
    namespace MMQ = strata::prefill::mmq;
    static MMQ::Context ctx;
    if (tp) {
        talus::prefill::MoeProduct mp;
        mp.w = w; mp.type = ty; mp.expert_bytes = ebytes(ty, N, K); mp.n = N; mp.k = K; mp.n_experts = p.E; mp.xq = xq;
        mp.bounds = p.bounds; mp.ids = p.dst_ids; mp.total_rows = p.R; mp.max_rows = p.max_rows; mp.dst = dst; mp.ld_dst = N;
        mp.w_up = w_up;
        if (!talus::prefill::moe_gemm(mp, s)) { std::printf("ids: tp_moe refused (type %d N %d K %d gu %d)\n", ty, N, K, w_up != nullptr); std::exit(3); }
        return;
    }
    MMQ::Product q;
    q.w = w; q.type = ty; q.w_rows = N; q.w_cols = K; q.expert_bytes = ebytes(ty, N, K); q.n = p.E; q.xq = xq;
    q.bounds = p.bounds; q.ids = p.dst_ids; q.total_rows = p.R; q.max_rows = p.max_rows; q.dst = dst; q.ld_dst = N;
    ctx.run(q, s);
}
void* pf_quant(int ty, const float* x, int K, const PfSet& p, hipStream_t s) {
    namespace MMQ = strata::prefill::mmq;
    void* xq;
    CK(hipMalloc(&xq, MMQ::q8_bytes(p.R, K)));
    MMQ::quantize(x, p.src_ids, xq, ty, K, K, p.R, s);   // row i = token src_ids[i] (the type's q8_1 layout)
    return xq;
}
__global__ void k_iq1s_swiglu(const float* g, const float* u, float* o, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i < n) o[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}
// decode: per token, the 6 routed experts (one tk_mmvq_ids each for g/u (pair) and down), x quantized by tk_quantize_q8_1
void dec_run(Tk& tk, int tgu, int td, const void* wg, const void* wu, const void* wd, const int32_t* ids_dev, const void* xq_gu,
             const void* xq_d, bool d_per_id, float* yg, float* yu, float* yd, hipStream_t s) {
    tk.ids(tk.ctx, tgu, wg, ebytes(tgu, kF, kD), ids_dev, kTop, xq_gu, false, yg, kD, kF, wu, yu, s);
    tk.ids(tk.ctx, td, wd, ebytes(td, kD, kF), ids_dev, kTop, xq_d, d_per_id, yd, kF, kD, nullptr, nullptr, s);
}
}  // namespace iq1s

int bench_iq1s_parity(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 3) { std::fprintf(stderr, "iq1s parity DIR E T [GU_TYPE D_TYPE]\n"); return 2; }
    const std::string D = argv[0];
    const int E = std::atoi(argv[1]), T = std::atoi(argv[2]);
    const int tgu = argc > 3 ? std::atoi(argv[3]) : 19, td = argc > 4 ? std::atoi(argv[4]) : 19;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    Tk tk;
    if (!tk.open()) return 1;
    const auto hg = rd(D + "/w_g.bin"), hu = rd(D + "/w_u.bin"), hd = rd(D + "/w_d.bin");
    if (hg.size() != (size_t) E * ebytes(tgu, kF, kD) || hd.size() != (size_t) E * ebytes(td, kD, kF)) { std::printf("ids: weight sizes\n"); return 1; }
    auto rf = [&](const std::string& n) { const auto b = rd(D + "/" + n); std::vector<float> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    const auto xgu = rf("x_gu.f32"), xd = rf("x_d.f32");
    std::vector<int32_t> ids;
    { const auto b = rd(D + "/ids.i32"); ids.resize(b.size() / 4); std::memcpy(ids.data(), b.data(), b.size()); }
    if ((int) ids.size() != T * kTop || (int) xgu.size() != T * kD || (int) xd.size() != T * kTop * kF) { std::printf("iq1s: input sizes\n"); return 1; }
    uint8_t *wg = up(hg), *wu = up(hu), *wd = up(hd);
    float *xg_d = up(xgu), *xd_d = up(xd);
    int32_t* ids_d = up(ids);
    // decode: token by token (tk_quantize_q8_1 of the token's x; down input per slot: x_d row t * 6 + s)
    // arms: tl_dec_* = tk_mmvq_ids (mimo_mmvq_ids), tl_ds{v}_* = ds_mmvq_ids variant v
    const void *rg = r4(tk, tgu, wg, kF, kD, E, s), *ru = r4(tk, tgu, wu, kF, kD, E, s), *rdw = r4(tk, td, wd, kD, kF, E, s);
    for (int arm = -1; arm < (tk.rp ? 6 : 5); ++arm) {
        tk.use_ds = arm >= 0; tk.ver = arm;
        const std::string pre = arm < 0 ? "/tl_dec_" : "/tl_ds" + std::to_string(arm) + "_";
        const size_t q_gu = (size_t) kD / 32 * 36, q_d = (size_t) kF / 32 * 36;
        void *xq_gu, *xq_d;
        CK(hipMalloc(&xq_gu, q_gu));
        CK(hipMalloc(&xq_d, q_d * kTop));
        float *yg, *yu, *yd;
        CK(hipMalloc(&yg, (size_t) T * kTop * kF * 4)); CK(hipMalloc(&yu, (size_t) T * kTop * kF * 4)); CK(hipMalloc(&yd, (size_t) T * kTop * kD * 4));
        for (int t = 0; t < T; ++t) {
            tk.q(tk.ctx, xg_d + (size_t) t * kD, xq_gu, kD, 1, s);
            tk.q(tk.ctx, xd_d + (size_t) t * kTop * kF, xq_d, kF, kTop, s);
            dec_run(tk, tgu, td, arm >= 5 ? rg : wg, arm >= 5 ? ru : wu, arm >= 5 ? rdw : wd, ids_d + t * kTop, xq_gu, xq_d, true, yg + (size_t) t * kTop * kF, yu + (size_t) t * kTop * kF,
                    yd + (size_t) t * kTop * kD, s);
        }
        CK(hipStreamSynchronize(s));
        wr(D + pre + "g.f32", down(yg, (size_t) T * kTop * kF).data(), (size_t) T * kTop * kF);
        wr(D + pre + "u.f32", down(yu, (size_t) T * kTop * kF).data(), (size_t) T * kTop * kF);
        wr(D + pre + "d.f32", down(yd, (size_t) T * kTop * kD).data(), (size_t) T * kTop * kD);
        CK(hipFree(xq_gu)); CK(hipFree(xq_d)); CK(hipFree(yg)); CK(hipFree(yu)); CK(hipFree(yd));
    }
    // prefill: g, u from x_gu (per token), down from x_d (per routed row: its own input, src = dst row)
    {
        const PfSet p = pf_set(ids, T, E);
        PfSet pd = p;
        {   // the down input is per routed row: source row = dst row
            const Route r = route(ids, T, E);
            pd.src_ids = up(r.dst);
        }
        void* xq_gu = pf_quant(tgu, xg_d, kD, p, s);
        void* xq_d = pf_quant(td, xd_d, kF, pd, s);
        float *o, *o2, *o3;
        const size_t ngu = (size_t) p.R * kF, nd = (size_t) p.R * kD;
        CK(hipMalloc(&o, nd * 4)); CK(hipMalloc(&o2, ngu * 4)); CK(hipMalloc(&o3, ngu * 4));
        for (int tp = 0; tp < 2; ++tp) {
            const std::string tag = tp ? "tp" : "mmq";
            CK(hipMemset(o, 0xff, nd * 4));
            pf_run(tgu, tp, wg, kF, kD, p, xq_gu, o, s); CK(hipStreamSynchronize(s)); wr(D + "/tl_" + tag + "_g.f32", down(o, ngu).data(), ngu);
            pf_run(tgu, tp, wu, kF, kD, p, xq_gu, o2, s); CK(hipStreamSynchronize(s)); wr(D + "/tl_" + tag + "_u.f32", down(o2, ngu).data(), ngu);
            if (!tp) {   // MMQ g, u + SwiGLU: the reference of the fused kernel
                k_iq1s_swiglu<<<(unsigned) ((ngu + 255) / 256), 256, 0, s>>>(o, o2, o3, (int64_t) ngu);
                CK(hipStreamSynchronize(s)); wr(D + "/tl_mmq_gu.f32", down(o3, ngu).data(), ngu);
            } else if (talus::prefill::moe_gu_supported(tgu, kF, kD)) {
                CK(hipMemset(o3, 0xff, ngu * 4));
                pf_run(tgu, true, wg, kF, kD, p, xq_gu, o3, s, wu); CK(hipStreamSynchronize(s));
                wr(D + "/tl_tp_gu.f32", down(o3, ngu).data(), ngu);
            }
            CK(hipMemset(o, 0xff, nd * 4));
            pf_run(td, tp, wd, kD, kF, pd, xq_d, o, s); CK(hipStreamSynchronize(s)); wr(D + "/tl_" + tag + "_d.f32", down(o, nd).data(), nd);
        }
        CK(hipFree(o)); CK(hipFree(o2)); CK(hipFree(o3));
    }
    std::printf("ids parity: wrote %s/tl_*.f32 (E %d T %d types %d/%d)\n", D.c_str(), E, T, tgu, td);
    return 0;
}

int bench_iq1s_speed(int argc, char** argv) {
    // talus-pf-bench iq1s speed GU_TYPE D_TYPE ROUNDS [T ...]: decode us per layer and GB/s (g/u pair, down; top-6, ids
    // rotating over 384 experts), prefill MMQ vs tp_moe per product; every arm the median of ROUNDS interleaved rounds
    using namespace iq1s;
    if (argc < 3) { std::fprintf(stderr, "iq1s speed GU_TYPE D_TYPE ROUNDS [T ...]\n"); return 2; }
    const int tgu = std::atoi(argv[0]), td = std::atoi(argv[1]), rounds = std::max(3, std::atoi(argv[2]));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    Tk tk;
    if (!tk.open()) return 1;
    std::mt19937 rng(19);
    auto mk = [&](int t, int n, int k) {   // random block bytes, sane fp16 d at the block start (all four types)
        std::vector<uint8_t> h(ebytes(t, n, k) * kE);
        for (auto& b : h) b = (uint8_t) (rng() & 0xff);
        std::uniform_real_distribution<float> ud(0.002f, 0.02f);
        const int bb = bbytes(t);
        for (size_t b = 0; b < h.size() / bb; ++b) { const __half d = __float2half(ud(rng)); std::memcpy(&h[b * bb], &d, 2); }
        return up(h);
    };
    uint8_t *wg = mk(tgu, kF, kD), *wu = mk(tgu, kF, kD), *wd = mk(td, kD, kF);
    const double gu_bytes = 2.0 * kTop * ebytes(tgu, kF, kD), d_bytes = (double) kTop * ebytes(td, kD, kF);
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> hx(kD * kTop);
        for (auto& v : hx) v = nd(rng);
        float* x = up(hx);
        void *xq_gu, *xq_d;
        CK(hipMalloc(&xq_gu, (size_t) kD / 32 * 36));
        CK(hipMalloc(&xq_d, (size_t) kF / 32 * 36 * kTop));
        tk.q(tk.ctx, x, xq_gu, kD, 1, s);
        tk.q(tk.ctx, x, xq_d, kF, kTop, s);
        constexpr int NL = 64;
        std::vector<int32_t> hid(NL * kTop);
        for (int l = 0; l < NL; ++l)
            for (int j = 0; j < kTop; ++j) hid[l * kTop + j] = (l * kTop + j) * 7 % kE;
        int32_t* ids = up(hid);
        float *yg, *yu, *yd;
        CK(hipMalloc(&yg, kTop * kF * 4)); CK(hipMalloc(&yu, kTop * kF * 4)); CK(hipMalloc(&yd, kTop * kD * 4));
        const int reps = std::getenv("IQ1S_REPS") ? std::atoi(std::getenv("IQ1S_REPS")) : 20;
        // arms: tk_mmvq_ids (mimo_mmvq_ids, the shipped MiMo kernel) and ds_mmvq_ids variants 0..3; interleaved per round
        struct Arm { const char* name; bool ds; int ver; std::vector<float> g, d; };
        std::vector<Arm> arms = {{"tk", false, -1, {}, {}}, {"ds0", true, 0, {}, {}}, {"ds1", true, 1, {}, {}}, {"ds2", true, 2, {}, {}},
                                 {"ds3", true, 3, {}, {}}, {"ds4", true, 4, {}, {}}};
        if (tk.rp) arms.push_back({"ds5", true, 5, {}, {}});
        const void *rg = r4(tk, tgu, wg, kF, kD, kE, s), *ru = r4(tk, tgu, wu, kF, kD, kE, s), *rdw = r4(tk, td, wd, kD, kF, kE, s);
        for (int r = 0; r < rounds; ++r)
            for (Arm& a : arms) {
                tk.use_ds = a.ds; tk.ver = a.ver;
                a.g.push_back(time_ms(s, reps, [&] {
                    for (int l = 0; l < NL; ++l)
                        tk.ids(tk.ctx, tgu, a.ver >= 5 ? rg : wg, ebytes(tgu, kF, kD), ids + l * kTop, kTop, xq_gu, false, yg, kD, kF,
                               a.ver >= 5 ? ru : wu, yu, s);
                }) / NL);
                a.d.push_back(time_ms(s, reps, [&] {
                    for (int l = 0; l < NL; ++l)
                        tk.ids(tk.ctx, td, a.ver >= 5 ? rdw : wd, ebytes(td, kD, kF), ids + l * kTop, kTop, xq_d, true, yd, kF, kD, nullptr, nullptr, s);
                }) / NL);
            }
        for (Arm& a : arms) {
            const float tgm = med(a.g), tdm = med(a.d);
            std::printf("ids decode types %d/%d %-3s top-%d median of %d: g/u pair %.1f us (%.1f GB/s, %.1f%% of 215) [%.1f..%.1f]  "
                        "down %.1f us (%.1f GB/s, %.1f%% of 215) [%.1f..%.1f]  layer %.1f us\n",
                        tgu, td, a.name, kTop, rounds, tgm * 1e3, gu_bytes / tgm / 1e6, gu_bytes / tgm / 1e6 / 2.15,
                        *std::min_element(a.g.begin(), a.g.end()) * 1e3, *std::max_element(a.g.begin(), a.g.end()) * 1e3,
                        tdm * 1e3, d_bytes / tdm / 1e6, d_bytes / tdm / 1e6 / 2.15,
                        *std::min_element(a.d.begin(), a.d.end()) * 1e3, *std::max_element(a.d.begin(), a.d.end()) * 1e3, (tgm + tdm) * 1e3);
        }
        tk.use_ds = true; tk.ver = -1;
        CK(hipFree(x)); CK(hipFree(xq_gu)); CK(hipFree(xq_d)); CK(hipFree(ids)); CK(hipFree(yg)); CK(hipFree(yu)); CK(hipFree(yd));
    }
    std::vector<int> Ts;
    for (int i = 3; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
    for (int T : Ts) {
        std::vector<int32_t> ids(T * kTop);
        for (int t = 0; t < T; ++t) {
            std::vector<int> sel;
            while ((int) sel.size() < kTop) { const int e = (int) (rng() % kE); if (std::find(sel.begin(), sel.end(), e) == sel.end()) sel.push_back(e); }
            for (int j = 0; j < kTop; ++j) ids[t * kTop + j] = sel[j];
        }
        const PfSet p = pf_set(ids, T, kE);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> hx((size_t) T * kD);
        for (auto& v : hx) v = nd(rng);
        float* x = up(hx);
        void* xq_gu = pf_quant(tgu, x, kD, p, s);
        PfSet pd = p;
        { const Route r = route(ids, T, kE); pd.src_ids = up(r.dst); }
        std::vector<float> hxd((size_t) T * kTop * kF);
        for (auto& v : hxd) v = nd(rng);
        float* xd = up(hxd);
        void* xq_d = pf_quant(td, xd, kF, pd, s);
        float *o, *o2;
        CK(hipMalloc(&o, (size_t) p.R * kD * 4)); CK(hipMalloc(&o2, (size_t) p.R * kD * 4));
        const bool fu = talus::prefill::moe_gu_supported(tgu, kF, kD);
        std::vector<float> mg, md, tg, tdd, tf;
        for (int r = 0; r < rounds; ++r) {   // arms interleaved per round
            mg.push_back(time_ms(s, 5, [&] { pf_run(tgu, false, wg, kF, kD, p, xq_gu, o, s); pf_run(tgu, false, wu, kF, kD, p, xq_gu, o2, s); }));
            md.push_back(time_ms(s, 5, [&] { pf_run(td, false, wd, kD, kF, pd, xq_d, o, s); }));
            tg.push_back(time_ms(s, 5, [&] { pf_run(tgu, true, wg, kF, kD, p, xq_gu, o, s); pf_run(tgu, true, wu, kF, kD, p, xq_gu, o2, s); }));
            tdd.push_back(time_ms(s, 5, [&] { pf_run(td, true, wd, kD, kF, pd, xq_d, o, s); }));
            if (fu) tf.push_back(time_ms(s, 5, [&] { pf_run(tgu, true, wg, kF, kD, p, xq_gu, o, s, wu); }));
        }
        const float a = med(mg), b2 = med(md), c = med(tg), d = med(tdd), f = fu ? med(tf) : -1.f;
        std::printf("ids prefill types %d/%d T %d median of %d: MMQ g+u %.3f down %.3f | tp_moe g+u %.3f (x%.2f) down %.3f (x%.2f) fused-gu %.3f "
                    "| layer MMQ %.3f tp %.3f ms (x%.2f) | spread tp g+u %.3f..%.3f down %.3f..%.3f\n",
                    tgu, td, T, rounds, a, b2, c, a / c, d, b2 / d, f, a + b2, (fu && f < c ? f : c) + d, (a + b2) / ((fu && f < c ? f : c) + d),
                    *std::min_element(tg.begin(), tg.end()), *std::max_element(tg.begin(), tg.end()),
                    *std::min_element(tdd.begin(), tdd.end()), *std::max_element(tdd.begin(), tdd.end()));
        CK(hipFree(x)); CK(hipFree(xd)); CK(hipFree(xq_gu)); CK(hipFree(xq_d)); CK(hipFree(o)); CK(hipFree(o2));
    }
    return 0;
}

namespace iq1s {
// ds41's talus_ds_swiglu_clamp expression (src/kernels/cuda/ds41_moe.cu)
__global__ void k_ds_swiglu_clamp_b(const float* g, const float* u, float* o, int64_t n, float limit) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = fminf(g[i], limit);
    const float uv = fmaxf(fminf(u[i], limit), -limit);
    o[i] = gv / (1.0f + expf(-gv)) * uv;
}
}  // namespace iq1s

// ds41 M6 (talus#103, TALUS_DS_PF_GU): talus-pf-bench iq1s gu GU_TYPE D_TYPE ROUNDS LIMIT [T ...] - synthetic 384 experts
// (gate/up 5120 -> 2304, top-6): the separate gate, up (tp_moe), clamped SwiGLU and the down's MMQ quantize vs the fused
// gate/up + SwiGLU (FP32 rows, then the quantize) and its q8_1 form; bitwise compares, median ms of ROUNDS rounds.
// IQ1_S gate/up: run with TP_MOE_IQ1S_GU=1.
int bench_iq1s_gu(int argc, char** argv) {
    using namespace iq1s;
    namespace MMQ = strata::prefill::mmq;
    if (argc < 4) { std::fprintf(stderr, "iq1s gu GU_TYPE D_TYPE ROUNDS LIMIT [T ...]\n"); return 2; }
    const int tgu = std::atoi(argv[0]), td = std::atoi(argv[1]), rounds = std::max(3, std::atoi(argv[2]));
    const float L = (float) std::atof(argv[3]);
    const int reps = std::getenv("IQ1S_REPS") ? std::atoi(std::getenv("IQ1S_REPS")) : 5;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(23);
    auto mk = [&](int t, int n, int k) {
        std::vector<uint8_t> h(ebytes(t, n, k) * kE);
        for (auto& b : h) b = (uint8_t) (rng() & 0xff);
        std::uniform_real_distribution<float> ud(0.002f, 0.02f);
        const int bb = bbytes(t);
        for (size_t b = 0; b < h.size() / bb; ++b) { const __half d = __float2half(ud(rng)); std::memcpy(&h[b * bb], &d, 2); }
        return up(h);
    };
    uint8_t *wg = mk(tgu, kF, kD), *wu = mk(tgu, kF, kD);
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    int bad = 0;
    for (int i = 4; i < argc; ++i) {
        const int T = std::atoi(argv[i]);
        std::vector<int32_t> ids(T * kTop);
        for (int t = 0; t < T; ++t) {
            std::vector<int> sel;
            while ((int) sel.size() < kTop) { const int e = (int) (rng() % kE); if (std::find(sel.begin(), sel.end(), e) == sel.end()) sel.push_back(e); }
            for (int j = 0; j < kTop; ++j) ids[t * kTop + j] = sel[j];
        }
        const PfSet p = pf_set(ids, T, kE);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> hx((size_t) T * kD);
        for (auto& v : hx) v = nd(rng);
        float* x = up(hx);
        void* xq_gu = pf_quant(tgu, x, kD, p, s);
        const size_t nf = (size_t) p.R * kF, qb = MMQ::q8_bytes(p.R, kF);
        float *g, *u, *h, *h2;
        void *q, *q2, *q3;
        CK(hipMalloc(&g, nf * 4)); CK(hipMalloc(&u, nf * 4)); CK(hipMalloc(&h, nf * 4)); CK(hipMalloc(&h2, nf * 4));
        CK(hipMalloc(&q, qb)); CK(hipMalloc(&q2, qb)); CK(hipMalloc(&q3, qb));
        auto fused = [&](float* dst, void* q8) {
            talus::prefill::MoeProduct mp;
            mp.w = wg; mp.type = tgu; mp.expert_bytes = ebytes(tgu, kF, kD); mp.n = kF; mp.k = kD; mp.n_experts = p.E;
            mp.xq = xq_gu; mp.bounds = p.bounds; mp.ids = q8 ? nullptr : p.dst_ids; mp.total_rows = p.R; mp.max_rows = p.max_rows;
            mp.dst = q8 ? nullptr : dst; mp.ld_dst = q8 ? 0 : kF; mp.w_up = wu; mp.swiglu_limit = L;
            mp.q8_out = q8; mp.q8_rows = q8 ? p.R : 0;
            return talus::prefill::moe_gemm(mp, s);
        };
        auto sep = [&] {
            pf_run(tgu, true, wg, kF, kD, p, xq_gu, g, s);
            pf_run(tgu, true, wu, kF, kD, p, xq_gu, u, s);
            k_ds_swiglu_clamp_b<<<(unsigned) ((nf + 255) / 256), 256, 0, s>>>(g, u, h, (int64_t) nf, L);
            MMQ::quantize(h, p.dst_ids, q, td, kF, kF, p.R, s);
        };
        sep();
        const bool f32ok = fused(h2, nullptr);
        if (f32ok) MMQ::quantize(h2, p.dst_ids, q2, td, kF, kF, p.R, s);
        const bool q8ok = fused(nullptr, q3);
        CK(hipStreamSynchronize(s));
        auto cmpb = [&](const void* a, const void* b, size_t n) {
            std::vector<uint8_t> x(n), y(n);
            CK(hipMemcpy(x.data(), a, n, hipMemcpyDeviceToHost));
            CK(hipMemcpy(y.data(), b, n, hipMemcpyDeviceToHost));
            size_t d = 0;
            for (size_t j = 0; j < n; j += 4) d += std::memcmp(&x[j], &y[j], std::min<size_t>(4, n - j)) != 0;
            return d;
        };
        const size_t dh = f32ok ? cmpb(h, h2, nf * 4) : 0, dq2 = f32ok ? cmpb(q, q2, qb) : 0, dq3 = q8ok ? cmpb(q, q3, qb) : 0;
        bad += (int) (dh + dq2 + dq3);
        std::vector<float> ts, tf, tq;
        for (int r = 0; r < rounds; ++r) {
            ts.push_back(time_ms(s, reps, sep));
            if (f32ok) tf.push_back(time_ms(s, reps, [&] { fused(h2, nullptr); MMQ::quantize(h2, p.dst_ids, q2, td, kF, kF, p.R, s); }));
            if (q8ok) tq.push_back(time_ms(s, reps, [&] { fused(nullptr, q3); }));
        }
        std::printf("ds-gu types %d/%d T %d rows %d max_rows %d L %.1f median of %d: sep %.3f ms | fused-f32 %s %.3f ms (x%.2f) "
                    "diff h %zu q %zu | fused-q8 %s %.3f ms (x%.2f) diff q %zu\n",
                    tgu, td, T, p.R, p.max_rows, L, rounds, med(ts), f32ok ? "ok" : "n/a", f32ok ? med(tf) : -1.f,
                    f32ok ? med(ts) / med(tf) : 0.f, dh, dq2, q8ok ? "ok" : "n/a", q8ok ? med(tq) : -1.f,
                    q8ok ? med(ts) / med(tq) : 0.f, dq3);
        CK(hipFree(x)); CK(hipFree(xq_gu)); CK(hipFree(g)); CK(hipFree(u)); CK(hipFree(h)); CK(hipFree(h2));
        CK(hipFree(q)); CK(hipFree(q2)); CK(hipFree(q3));
    }
    std::printf("ds-gu %s\n", bad == 0 ? "BITWISE" : "MISMATCH");
    return bad == 0 ? 0 : 1;
}

// ds41 M3 (talus#103): talus_ds_router (libtalus_kernels) on files: DIR/{w.f32 [NE][5120], b.f32 [NE], x.f32 [T][5120]}
//   talus-pf-bench dsrouter DIR NE T   writes tl_dec_{logits,ids,w} (8 tokens per launch at most: the decode path, one
//   call per token) and tl_pf_* (one call over all T: the same kernels, the 8-token chunks), then times T=1 and T=8
int bench_dsrouter(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "dsrouter DIR NE T\n"); return 2; }
    const std::string D = argv[0];
    const int NE = std::atoi(argv[1]), T = std::atoi(argv[2]), NIN = 5120, K = 6;
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("dsrouter: dlopen %s: %s\n", lp, dlerror()); return 1; }
    using RFn = int (*)(const float*, const float*, const float*, int, int, int, int, int, float, float*, int32_t*, float*, void*);
    const RFn rf = (RFn) dlsym(lib, "talus_ds_router");
    if (!rf) { std::printf("dsrouter: talus_ds_router not found\n"); return 1; }
    auto rdf = [&](const std::string& n) {
        FILE* f = std::fopen((D + "/" + n).c_str(), "rb");
        if (!f) { std::printf("dsrouter: read %s\n", n.c_str()); std::exit(1); }
        std::fseek(f, 0, SEEK_END); const long b = std::ftell(f); std::fseek(f, 0, SEEK_SET);
        std::vector<float> v(b / 4); if (std::fread(v.data(), 4, v.size(), f) != v.size()) std::exit(1); std::fclose(f); return v;
    };
    const auto hw = rdf("w.f32"), hb = rdf("b.f32"), hx = rdf("x.f32");
    if ((int) hw.size() != NE * NIN || (int) hb.size() != NE || (int) hx.size() != T * NIN) { std::printf("dsrouter: sizes\n"); return 1; }
    hipStream_t s;
    CK(hipStreamCreate(&s));
    float *w, *b, *x, *lg, *wt;
    int32_t* id;
    CK(hipMalloc(&w, hw.size() * 4)); CK(hipMalloc(&b, hb.size() * 4)); CK(hipMalloc(&x, hx.size() * 4));
    CK(hipMalloc(&lg, (size_t) T * NE * 4)); CK(hipMalloc(&wt, (size_t) T * K * 4)); CK(hipMalloc(&id, (size_t) T * K * 4));
    CK(hipMemcpy(w, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(b, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    auto save = [&](const std::string& tag) {
        CK(hipStreamSynchronize(s));
        std::vector<float> a((size_t) T * NE), c((size_t) T * K);
        std::vector<int32_t> d((size_t) T * K);
        CK(hipMemcpy(a.data(), lg, a.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(c.data(), wt, c.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(d.data(), id, d.size() * 4, hipMemcpyDeviceToHost));
        auto put = [&](const std::string& n, const void* p, size_t bytes) {
            FILE* f = std::fopen((D + "/" + n).c_str(), "wb"); std::fwrite(p, 1, bytes, f); std::fclose(f);
        };
        put("tl_" + tag + "_logits.f32", a.data(), a.size() * 4);
        put("tl_" + tag + "_w.f32", c.data(), c.size() * 4);
        put("tl_" + tag + "_ids.i32", d.data(), d.size() * 4);
    };
    for (int t = 0; t < T; ++t)
        if (rf(w, b, x + (size_t) t * NIN, NIN, NE, 1, NIN, K, 1.5f, lg + (size_t) t * NE, id + (size_t) t * K, wt + (size_t) t * K, s)) {
            std::printf("dsrouter: launch failed\n"); return 1;
        }
    save("dec");
    rf(w, b, x, NIN, NE, T, NIN, K, 1.5f, lg, id, wt, s);
    save("pf");
    const float t1 = time_ms(s, 50, [&] { rf(w, b, x, NIN, NE, 1, NIN, K, 1.5f, lg, id, wt, s); });
    const float t8 = time_ms(s, 50, [&] { rf(w, b, x, NIN, NE, std::min(T, 8), NIN, K, 1.5f, lg, id, wt, s); });
    std::printf("dsrouter NE %d T %d: wrote tl_{dec,pf}_*; T=1 %.1f us (%.1f GB/s), T=%d %.1f us\n", NE, T, t1 * 1e3,
                (double) NE * NIN * 4 / (t1 * 1e-3) / 1e9, std::min(T, 8), t8 * 1e3);
    return 0;
}

// ds41 M3 (talus#103): one MoE block (decode, token by token) on files, the GPU plan of ds41/moe.rs:
//   DIR/{rw.f32 [384][5120] router, rb.f32 [384], x.f32 [T][5120] (the ffn_norm output), w_g/w_u/w_d.bin (E experts),
//   sh_g/sh_u/sh_d.bin (shared expert), types: "GU D SH"}. Expert e of the 384 is slice e % E (8 real slices, so the
//   real router's 384-way choice is exercised while the weight reads stay small).
//   talus-pf-bench dsmoe DIR E T  writes tl_moe_{ids.i32,w,moe_out,shexp,ffn_out}.f32
int bench_dsmoe(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 3) { std::fprintf(stderr, "dsmoe DIR E T\n"); return 2; }
    const std::string D = argv[0];
    const int E = std::atoi(argv[1]), T = std::atoi(argv[2]), NE = 384, K = kTop;
    int tgu = 19, td = 19, tsh = 8;
    { FILE* f = std::fopen((D + "/types").c_str(), "r"); if (f) { if (std::fscanf(f, "%d %d %d", &tgu, &td, &tsh) < 3) tsh = 8; std::fclose(f); } }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("dsmoe: dlopen: %s\n", dlerror()); return 1; }
    Tk tk;
    if (!tk.open()) return 1;
    using RFn = int (*)(const float*, const float*, const float*, int, int, int, int, int, float, float*, int32_t*, float*, void*);
    using SFn = int (*)(const float*, const float*, float*, int, float, void*);
    using CFn = int (*)(const float*, const float*, const float*, float*, float*, int, int, int, void*);
    const RFn rf = (RFn) dlsym(lib, "talus_ds_router");
    const SFn sf = (SFn) dlsym(lib, "talus_ds_swiglu_clamp");
    const CFn cf = (CFn) dlsym(lib, "talus_ds_moe_combine");
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    if (!rf || !sf || !cf || !df) { std::printf("dsmoe: symbols\n"); return 1; }
    auto rdb = [&](const std::string& n) { return rd(D + "/" + n); };
    auto rdf = [&](const std::string& n) { const auto b = rdb(n); std::vector<float> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    const auto hrw = rdf("rw.f32"), hrb = rdf("rb.f32"), hx = rdf("x.f32");
    const auto hg = rdb("w_g.bin"), hu = rdb("w_u.bin"), hd = rdb("w_d.bin"), hsg = rdb("sh_g.bin"), hsu = rdb("sh_u.bin"), hsd = rdb("sh_d.bin");
    if ((int) hx.size() != T * kD || (int) hrw.size() != NE * kD || hg.size() != (size_t) E * ebytes(tgu, kF, kD) || hd.size() != (size_t) E * ebytes(td, kD, kF)) {
        std::printf("dsmoe: sizes\n"); return 1;
    }
    // 384 expert slots: slot e -> slice e % E (device copies; expert_bytes stride as the real tensor)
    auto tile = [&](const std::vector<uint8_t>& h, size_t eb) { std::vector<uint8_t> v(eb * NE); for (int e = 0; e < NE; ++e) std::memcpy(&v[eb * e], &h[eb * (e % E)], eb); return up(v); };
    uint8_t *wg = tile(hg, ebytes(tgu, kF, kD)), *wu = tile(hu, ebytes(tgu, kF, kD)), *wd = tile(hd, ebytes(td, kD, kF));
    uint8_t *sg = up(hsg), *su = up(hsu), *sd = up(hsd);
    float *rw = up(hrw), *rb = up(hrb), *x = up(hx);
    hipStream_t s;
    CK(hipStreamCreate(&s));
    float *lg, *wt, *yg, *yu, *h, *yd, *shg, *shu, *shh, *sho, *mo, *fo;
    int32_t* id;
    void *xq, *hq, *shq;
    CK(hipMalloc(&lg, NE * 4)); CK(hipMalloc(&wt, (size_t) T * K * 4)); CK(hipMalloc(&id, (size_t) T * K * 4));
    CK(hipMalloc(&yg, K * kF * 4)); CK(hipMalloc(&yu, K * kF * 4)); CK(hipMalloc(&h, K * kF * 4)); CK(hipMalloc(&yd, K * kD * 4));
    CK(hipMalloc(&shg, kF * 4)); CK(hipMalloc(&shu, kF * 4)); CK(hipMalloc(&shh, kF * 4)); CK(hipMalloc(&sho, (size_t) T * kD * 4));
    CK(hipMalloc(&mo, (size_t) T * kD * 4)); CK(hipMalloc(&fo, (size_t) T * kD * 4));
    CK(hipMalloc(&xq, kD / 32 * 36)); CK(hipMalloc(&hq, (size_t) K * kF / 32 * 36)); CK(hipMalloc(&shq, kF / 32 * 36));
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t) t * kD;
        rf(rw, rb, xt, kD, NE, 1, kD, K, 1.5f, lg, id + t * K, wt + t * K, s);
        tk.q(tk.ctx, xt, xq, kD, 1, s);
        tk.ids(tk.ctx, tgu, wg, ebytes(tgu, kF, kD), id + t * K, K, xq, false, yg, kD, kF, wu, yu, s);
        sf(yg, yu, h, K * kF, 10.0f, s);
        tk.q(tk.ctx, h, hq, kF, K, s);
        tk.ids(tk.ctx, td, wd, ebytes(td, kD, kF), id + t * K, K, hq, true, yd, kF, kD, nullptr, nullptr, s);
        // shared expert: talus_ds_dense_mmvq (llama.cpp order) on the same q8_1 of x, clamp, q8_1, down
        df(tsh, sg, xq, shg, kD, kF, 1, s);
        df(tsh, su, xq, shu, kD, kF, 1, s);
        sf(shg, shu, shh, kF, 10.0f, s);
        tk.q(tk.ctx, shh, shq, kF, 1, s);
        df(tsh, sd, shq, sho + (size_t) t * kD, kF, kD, 1, s);
        cf(yd, wt + t * K, sho + (size_t) t * kD, mo + (size_t) t * kD, fo + (size_t) t * kD, 1, kD, K, s);
    }
    CK(hipStreamSynchronize(s));
    auto put = [&](const std::string& n, const void* d, size_t bytes) {
        std::vector<char> v(bytes); CK(hipMemcpy(v.data(), d, bytes, hipMemcpyDeviceToHost));
        FILE* f = std::fopen((D + "/" + n).c_str(), "wb"); std::fwrite(v.data(), 1, bytes, f); std::fclose(f);
    };
    put("tl_moe_ids.i32", id, (size_t) T * K * 4); put("tl_moe_w.f32", wt, (size_t) T * K * 4);
    put("tl_moe_moe_out.f32", mo, (size_t) T * kD * 4); put("tl_moe_shexp.f32", sho, (size_t) T * kD * 4); put("tl_moe_ffn_out.f32", fo, (size_t) T * kD * 4);
    {   // the shared gate / up of every token (re-run per token into a [T][kF] buffer)
        float *ag, *au;
        CK(hipMalloc(&ag, (size_t) T * kF * 4)); CK(hipMalloc(&au, (size_t) T * kF * 4));
        for (int t = 0; t < T; ++t) {
            tk.q(tk.ctx, x + (size_t) t * kD, xq, kD, 1, s);
            df(tsh, sg, xq, ag + (size_t) t * kF, kD, kF, 1, s);
            df(tsh, su, xq, au + (size_t) t * kF, kD, kF, 1, s);
        }
        CK(hipStreamSynchronize(s));
        put("tl_moe_shg.f32", ag, (size_t) T * kF * 4); put("tl_moe_shu.f32", au, (size_t) T * kF * 4);
    }
    // decode time of one block (token 0), all launches
    const float tb = time_ms(s, 20, [&] {
        rf(rw, rb, x, kD, NE, 1, kD, K, 1.5f, lg, id, wt, s);
        tk.q(tk.ctx, x, xq, kD, 1, s);
        tk.ids(tk.ctx, tgu, wg, ebytes(tgu, kF, kD), id, K, xq, false, yg, kD, kF, wu, yu, s);
        sf(yg, yu, h, K * kF, 10.0f, s);
        tk.q(tk.ctx, h, hq, kF, K, s);
        tk.ids(tk.ctx, td, wd, ebytes(td, kD, kF), id, K, hq, true, yd, kF, kD, nullptr, nullptr, s);
        df(tsh, sg, xq, shg, kD, kF, 1, s);
        df(tsh, su, xq, shu, kD, kF, 1, s);
        sf(shg, shu, shh, kF, 10.0f, s);
        tk.q(tk.ctx, shh, shq, kF, 1, s);
        df(tsh, sd, shq, sho, kF, kD, 1, s);
        cf(yd, wt, sho, mo, fo, 1, kD, K, s);
    });
    std::printf("dsmoe types %d/%d/%d T %d: wrote tl_moe_*; one decode block %.1f us (12 launches)\n", tgu, td, tsh, T, tb * 1e3);
    return 0;
}

// ds41 M3: dense decode GEMVs on real tensors: DIR/{w.bin, type ("T n_in n_out"), x.f32 [NC][n_in]}; writes
// tl_tk.f32 (tk_mmvq: the engines' native path) and tl_ds.f32 (talus_ds_dense_mmvq, llama.cpp order), [NC][n_out]
//   talus-pf-bench dsdense DIR NC
int bench_dsdense(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 2) { std::fprintf(stderr, "dsdense DIR NC\n"); return 2; }
    const std::string D = argv[0];
    const int NC = std::atoi(argv[1]);
    int ty = 0, ni = 0, no = 0;
    { FILE* f = std::fopen((D + "/type").c_str(), "r"); if (!f || std::fscanf(f, "%d %d %d", &ty, &ni, &no) != 3) { std::printf("dsdense: type\n"); return 1; } std::fclose(f); }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    Tk tk;
    if (!lib || !tk.open()) return 1;
    using MFn = int (*)(void*, int, const void*, const void*, float*, int32_t, int32_t, int32_t, void*);
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    const MFn mf = (MFn) dlsym(lib, "tk_mmvq");
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    if (!mf || !df) { std::printf("dsdense: symbols\n"); return 1; }
    const auto hw = rd(D + "/w.bin"), hxb = rd(D + "/x.f32");
    std::vector<float> hx(hxb.size() / 4);
    std::memcpy(hx.data(), hxb.data(), hxb.size());
    if ((int) hx.size() != NC * ni) { std::printf("dsdense: x size\n"); return 1; }
    uint8_t* w = up(hw);
    float* x = up(hx);
    void* xq;
    float *y0, *y1;
    CK(hipMalloc(&xq, (size_t) NC * ni / 32 * 36)); CK(hipMalloc(&y0, (size_t) NC * no * 4)); CK(hipMalloc(&y1, (size_t) NC * no * 4));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    tk.q(tk.ctx, x, xq, ni, NC, s);
    if (mf(tk.ctx, ty, w, xq, y0, ni, no, NC, s)) { std::printf("dsdense: tk_mmvq failed\n"); return 1; }
    if (df(ty, w, xq, y1, ni, no, NC, s)) { std::printf("dsdense: ds failed\n"); return 1; }
    CK(hipStreamSynchronize(s));
    auto put = [&](const std::string& n, float* d) {
        std::vector<float> v((size_t) NC * no); CK(hipMemcpy(v.data(), d, v.size() * 4, hipMemcpyDeviceToHost));
        FILE* f = std::fopen((D + "/" + n).c_str(), "wb"); std::fwrite(v.data(), 4, v.size(), f); std::fclose(f);
    };
    put("tl_tk.f32", y0); put("tl_ds.f32", y1);
    const float t0 = time_ms(s, 20, [&] { mf(tk.ctx, ty, w, xq, y0, ni, no, NC, s); });
    const float t1 = time_ms(s, 20, [&] { df(ty, w, xq, y1, ni, no, NC, s); });
    std::printf("dsdense type %d %d->%d NC %d: tk_mmvq %.1f us (%.0f GB/s), ds %.1f us (%.0f GB/s)\n", ty, ni, no, NC, t0 * 1e3,
                hw.size() / (t0 * 1e-3) / 1e9, t1 * 1e3, hw.size() / (t1 * 1e-3) / 1e9);
    return 0;
}

// ds41 M3: Engram write of one layer, decode, on the engram_oracle files (DIR/{tab.bin, ids.i32, kv.bin, gate.f32, x.f32})
//   talus-pf-bench dsengram DIR T  -> tl_eg_{rows,kv,gate,out}.f32
int bench_dsengram(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 2) { std::fprintf(stderr, "dsengram DIR T\n"); return 2; }
    const std::string D = argv[0];
    const int T = std::atoi(argv[1]), HD = 256, NH = 24, KIN = HD * NH, NE = 5120, HC = 4, KOUT = NE * (HC + 1);
    const float eps = 1e-20f;
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    Tk tk;
    if (!lib || !tk.open()) return 1;
    using RFn = int (*)(const void*, const int32_t*, int, int, float*, void*);
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    using GFn = int (*)(float*, const float*, int, const float*, int, int, int, float, float*, float*, void*);
    const RFn rf = (RFn) dlsym(lib, "talus_ds_engram_rows");
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    const GFn gf = (GFn) dlsym(lib, "talus_ds_engram_gate");
    if (!rf || !df || !gf) { std::printf("dsengram: symbols\n"); return 1; }
    const auto tab = rd(D + "/tab.bin"), idb = rd(D + "/ids.i32"), kvw = rd(D + "/kv.bin"), egb = rd(D + "/gate.f32"), xb = rd(D + "/x.f32");
    uint8_t *dt = up(tab), *dkv = up(kvw);
    std::vector<int32_t> hid(idb.size() / 4); std::memcpy(hid.data(), idb.data(), idb.size());
    std::vector<float> heg(egb.size() / 4), hx(xb.size() / 4);
    std::memcpy(heg.data(), egb.data(), egb.size()); std::memcpy(hx.data(), xb.data(), xb.size());
    int32_t* did = up(hid);
    float *deg = up(heg), *dx = up(hx);
    float *rows, *kv, *scr, *gate;
    void* rq;
    CK(hipMalloc(&rows, (size_t) T * KIN * 4)); CK(hipMalloc(&kv, (size_t) T * KOUT * 4));
    CK(hipMalloc(&scr, (size_t) 4 * HC * NE * 4 + 64)); CK(hipMalloc(&gate, (size_t) T * HC * 4)); CK(hipMalloc(&rq, (size_t) KIN / 32 * 36));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    auto step = [&](int t) {
        rf(dt, did + (size_t) t * NH, NH, HD, rows + (size_t) t * KIN, s);
        tk.q(tk.ctx, rows + (size_t) t * KIN, rq, KIN, 1, s);
        df(14, dkv, rq, kv + (size_t) t * KOUT, KIN, KOUT, 1, s);
        gf(dx + (size_t) t * HC * NE, kv + (size_t) t * KOUT, KOUT, deg, 1, HC, NE, eps, scr, gate + (size_t) t * HC, s);
    };
    for (int t = 0; t < T; ++t) step(t);
    CK(hipStreamSynchronize(s));
    auto put = [&](const std::string& n, const float* d, size_t cnt) {
        std::vector<float> v(cnt); CK(hipMemcpy(v.data(), d, cnt * 4, hipMemcpyDeviceToHost));
        FILE* f = std::fopen((D + "/" + n).c_str(), "wb"); std::fwrite(v.data(), 4, cnt, f); std::fclose(f);
    };
    put("tl_eg_rows.f32", rows, (size_t) T * KIN); put("tl_eg_kv.f32", kv, (size_t) T * KOUT);
    put("tl_eg_gate.f32", gate, (size_t) T * HC); put("tl_eg_out.f32", dx, (size_t) T * HC * NE);
    const float tt = time_ms(s, 20, [&] { step(0); });
    std::printf("dsengram T %d: wrote tl_eg_*; one decode Engram layer %.1f us (engram_kv %.1f MB)\n", T, tt * 1e3, kvw.size() / 1e6);
    return 0;
}

// ds41 M2/M3: raw (compress ratio 0) attention block decode, one token at a time, on the files of ds-port/m2/tools/
// attn_prep.py: DIR/{w_q_a,w_q_b,w_kv,w_o_a,w_o_b}.bin (Q6_K), {n_attn,n_q_a,n_kv,sinks}.f32, ref_<name>.f32 [T][n] of
// the one-token reference dumps. Writes tl_c_<name>.f32 (chained from ref hc_attn_pre, own KV cache) and tl_s_<name>.f32
// (each op from the reference inputs; the cache from ref kv), plus tl_s_attn_derope_pb1.f32 (FA with 1 parallel block).
//   talus-pf-bench dsattn DIR T [PB=4]
int bench_dsattn(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 2) { std::fprintf(stderr, "dsattn DIR T [PB]\n"); return 2; }
    const std::string D = argv[0];
    const int T = std::atoi(argv[1]), PB = argc > 2 ? std::atoi(argv[2]) : 4;
    constexpr int NE = 5120, QA = 1280, NH = 64, HD = 512, QB = NH * HD, KVD = 512, G = 8, OR = 1024, OA = G * OR, NKV = 256;
    constexpr int NROT = 64, NOPE = HD - NROT;
    const float eps = 1e-20f, theta_scale = powf(10000.0f, -2.0f / NROT), kq_scale = 1.0f / sqrtf(float(HD));
    if (T < 1 || T > NKV) { std::printf("dsattn: T\n"); return 1; }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    Tk tk;
    if (!lib || !tk.open()) return 1;
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    using RmFn = int (*)(const float*, const float*, float*, int, int, float, void*);
    using RoFn = int (*)(const float*, float*, int, int, int, int, int, float, float, int, void*);
    using HFn = int (*)(const float*, void*, int, void*);
    using FFn = int (*)(const float*, const void*, const void*, const float*, float*, int, int, float, int, float*, void*);
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    const RmFn rmf = (RmFn) dlsym(lib, "talus_ds_rms_mul");
    const RoFn rof = (RoFn) dlsym(lib, "talus_ds_rope");
    const HFn hf = (HFn) dlsym(lib, "talus_ds_f32_to_f16");
    const FFn ff = (FFn) dlsym(lib, "talus_ds_fa_decode");
    if (!df || !rmf || !rof || !hf || !ff) { std::printf("dsattn: symbols\n"); return 1; }
    auto rf = [&](const std::string& n) { const auto b = rd(D + "/" + n); std::vector<float> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    uint8_t *wqa = up(rd(D + "/w_q_a.bin")), *wqb = up(rd(D + "/w_q_b.bin")), *wkv = up(rd(D + "/w_kv.bin"));
    uint8_t *woa = up(rd(D + "/w_o_a.bin")), *wob = up(rd(D + "/w_o_b.bin"));
    float *nat = up(rf("n_attn.f32")), *nqa = up(rf("n_q_a.f32")), *nkv = up(rf("n_kv.f32")), *snk = up(rf("sinks.f32"));
    struct Ref { const char* name; int n; float* d; std::vector<float> c, s; };
    std::vector<Ref> refs = {{"hc_attn_pre", NE}, {"attn_norm", NE}, {"qr_norm", QA},    {"q", QB},
                             {"kv", KVD},         {"attn_derope", QB}, {"attn_wo_a", OA}, {"attn_out", NE}};
    for (auto& r : refs) {
        const auto h = rf(std::string("ref_") + r.name + ".f32");
        if (h.size() < (size_t) T * r.n) { std::printf("dsattn: ref_%s short\n", r.name); return 1; }
        r.d = up(h);
        r.c.assign((size_t) T * r.n, 0.0f);
        r.s.assign((size_t) T * r.n, 0.0f);
    }
    auto R = [&](const char* n) -> Ref& { for (auto& r : refs) if (!std::strcmp(r.name, n)) return r; return refs[0]; };
    float *xn, *qa, *qr, *qb, *q, *kvr, *kvn, *kvo, *fa, *der, *wo, *out, *scr;
    void *xq, *cache, *cache_s, *mask;
    for (float** p : {&xn, &out}) CK(hipMalloc(p, NE * 4));
    for (float** p : {&qa, &qr}) CK(hipMalloc(p, QA * 4));
    for (float** p : {&qb, &q, &fa, &der}) CK(hipMalloc(p, QB * 4));
    for (float** p : {&kvr, &kvn, &kvo}) CK(hipMalloc(p, KVD * 4));
    CK(hipMalloc(&wo, OA * 4)); CK(hipMalloc(&scr, (size_t) NH * std::max(PB, 1) * (HD + 2) * 4 + 64));
    CK(hipMalloc(&xq, (size_t) QB / 32 * 36)); CK(hipMalloc(&mask, NKV * 2));
    CK(hipMalloc(&cache, (size_t) NKV * KVD * 2)); CK(hipMalloc(&cache_s, (size_t) NKV * KVD * 2));
    CK(hipMemset(cache, 0, (size_t) NKV * KVD * 2)); CK(hipMemset(cache_s, 0, (size_t) NKV * KVD * 2));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    int bad = 0;
    auto chk = [&](int rc) { bad |= rc != 0; };
    auto gemv = [&](const uint8_t* w, const float* x, float* y, int ni, int no) {
        chk(tk.q(tk.ctx, x, xq, ni, 1, s)); chk(df(14, w, xq, y, ni, no, 1, s));
    };
    auto wo_a = [&](const float* x, float* y) {   // 8 groups: rows g * 1024.., input g * 4096..
        chk(tk.q(tk.ctx, x, xq, QB, 1, s));
        const size_t gw = (size_t) OR * (QB / G / 256) * 210, gx = (size_t) (QB / G / 32) * 36;
        for (int g = 0; g < G; ++g)
            chk(df(14, woa + g * gw, static_cast<uint8_t*>(xq) + g * gx, y + (size_t) g * OR, QB / G, OR, 1, s));
    };
    auto set_mask = [&](int t) {
        std::vector<uint16_t> m(NKV);
        for (int c = 0; c < NKV; ++c) m[c] = c <= t ? 0x0000 : 0xFC00;   // f16 0 / -inf (window 128 > T)
        CK(hipMemcpyAsync(mask, m.data(), NKV * 2, hipMemcpyHostToDevice, s));
        CK(hipStreamSynchronize(s));
    };
    auto get = [&](std::vector<float>& h, int t, int n, const float* d) {
        CK(hipMemcpyAsync(h.data() + (size_t) t * n, d, (size_t) n * 4, hipMemcpyDeviceToHost, s));
    };
    auto rp = [&](int t, const char* n) { Ref& r = R(n); return r.d + (size_t) t * r.n; };
    std::vector<float> der_pb1((size_t) T * QB);
    auto chain = [&](int t, const float* x) {
        chk(rmf(x, nat, xn, 1, NE, eps, s));
        gemv(wqa, xn, qa, NE, QA);
        gemv(wkv, xn, kvr, NE, KVD);
        chk(rmf(qa, nqa, qr, 1, QA, eps, s));
        gemv(wqb, qr, qb, QA, QB);
        chk(rof(qb, q, HD, NH, NROT, NOPE, t, theta_scale, 1.0f, 1, s));
        chk(rmf(kvr, nkv, kvn, 1, KVD, eps, s));
        chk(rof(kvn, kvo, HD, 1, NROT, NOPE, t, theta_scale, 1.0f, 1, s));
        chk(hf(kvo, static_cast<uint16_t*>(cache) + (size_t) t * KVD, KVD, s));
        chk(ff(q, cache, mask, snk, fa, NH, NKV, kq_scale, PB, scr, s));
        chk(rof(fa, der, HD, NH, NROT, NOPE, t, theta_scale, 1.0f, 0, s));
        wo_a(der, wo);
        gemv(wob, wo, out, OA, NE);
    };
    for (int t = 0; t < T; ++t) {
        set_mask(t);
        chain(t, rp(t, "hc_attn_pre"));
        get(R("attn_norm").c, t, NE, xn); get(R("qr_norm").c, t, QA, qr); get(R("q").c, t, QB, q); get(R("kv").c, t, KVD, kvo);
        get(R("attn_derope").c, t, QB, der); get(R("attn_wo_a").c, t, OA, wo); get(R("attn_out").c, t, NE, out);
        CK(hipStreamSynchronize(s));
        // staged: each op from the reference inputs
        chk(rmf(rp(t, "hc_attn_pre"), nat, xn, 1, NE, eps, s)); get(R("attn_norm").s, t, NE, xn);
        gemv(wqa, rp(t, "attn_norm"), qa, NE, QA); chk(rmf(qa, nqa, qr, 1, QA, eps, s)); get(R("qr_norm").s, t, QA, qr);
        gemv(wqb, rp(t, "qr_norm"), qb, QA, QB);
        chk(rof(qb, q, HD, NH, NROT, NOPE, t, theta_scale, 1.0f, 1, s)); get(R("q").s, t, QB, q);
        gemv(wkv, rp(t, "attn_norm"), kvr, NE, KVD); chk(rmf(kvr, nkv, kvn, 1, KVD, eps, s));
        chk(rof(kvn, kvo, HD, 1, NROT, NOPE, t, theta_scale, 1.0f, 1, s)); get(R("kv").s, t, KVD, kvo);
        chk(hf(rp(t, "kv"), static_cast<uint16_t*>(cache_s) + (size_t) t * KVD, KVD, s));
        chk(ff(rp(t, "q"), cache_s, mask, snk, fa, NH, NKV, kq_scale, PB, scr, s));
        chk(rof(fa, der, HD, NH, NROT, NOPE, t, theta_scale, 1.0f, 0, s)); get(R("attn_derope").s, t, QB, der);
        chk(ff(rp(t, "q"), cache_s, mask, snk, fa, NH, NKV, kq_scale, 1, scr, s));
        chk(rof(fa, der, HD, NH, NROT, NOPE, t, theta_scale, 1.0f, 0, s)); get(der_pb1, t, QB, der);
        wo_a(rp(t, "attn_derope"), wo); get(R("attn_wo_a").s, t, OA, wo);
        gemv(wob, rp(t, "attn_wo_a"), out, OA, NE); get(R("attn_out").s, t, NE, out);
        CK(hipStreamSynchronize(s));
    }
    if (bad) { std::printf("dsattn: a kernel call failed\n"); return 1; }
    auto put = [&](const std::string& n, const std::vector<float>& v) {
        FILE* f = std::fopen((D + "/" + n).c_str(), "wb"); std::fwrite(v.data(), 4, v.size(), f); std::fclose(f);
    };
    for (auto& r : refs) { put(std::string("tl_c_") + r.name + ".f32", r.c); put(std::string("tl_s_") + r.name + ".f32", r.s); }
    put("tl_s_attn_derope_pb1.f32", der_pb1);
    set_mask(T - 1);
    const float tt = time_ms(s, 20, [&] { chain(T - 1, rp(T - 1, "hc_attn_pre")); });
    const float tf = time_ms(s, 20, [&] { ff(q, cache, mask, snk, fa, NH, NKV, kq_scale, PB, scr, s); });
    std::printf("dsattn T %d PB %d: wrote tl_c_* / tl_s_*; one raw attention block %.1f us (FA %.1f us)\n", T, PB, tt * 1e3, tf * 1e3);
    return 0;
}

// ds41 M3: compressed-attention block decode (compress ratio > 0), one source layer S (own compressor, ratio r) and the
// layer C reading S's compressed rows (kv_source / indexer source = S), one token at a time. Files of
// ds-port/m3/tools/attnc_prep.py: each DIR as dsattn plus, for S, w_ckv.bin / w_cgate.bin (BF16 [512][5120]),
// n_comp.f32, ref_comp_latent.f32; both ref_attn_comp.f32 (FA output before derope). K = [raw window 256 | comp 256]
// f16, mask [window | j < (t + 1) / r], llama.cpp b11972's dense path (top-k >= n_comp selects every row).
// Writes per DIR tl_c_* (chained from ref hc_attn_pre, own caches; C reads S's chained rows) and tl_s_* (each op from
// the reference inputs; S's staged comp rows from ref comp_latent), tl_s_attn_comp_pb<N>.f32 per PB of the list.
//   talus-pf-bench dsattnc DIR_S DIR_C RATIO T PB [PB2 ...]
int bench_dsattnc(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 5) { std::fprintf(stderr, "dsattnc DIR_S DIR_C RATIO T PB [PB...]\n"); return 2; }
    const std::string DS = argv[0], DC = argv[1];
    const int RT = std::atoi(argv[2]), T = std::atoi(argv[3]), PB = std::atoi(argv[4]);
    std::vector<int> pbs;
    for (int i = 4; i < argc; ++i) pbs.push_back(std::atoi(argv[i]));
    constexpr int NE = 5120, QA = 1280, NH = 64, HD = 512, QB = NH * HD, KVD = 512, G = 8, OR = 1024, OA = G * OR;
    constexpr int NRAW = 256, NCMP = 256, NKV = NRAW + NCMP, NROT = 64, NOPE = HD - NROT;
    const float eps = 1e-20f, kq_scale = 1.0f / sqrtf(float(HD));
    // YaRN parameters of the compressed layers (mini GGUF: compress base 160000, factor 16, orig ctx 65536, beta 32/1)
    const float cbase = 160000.0f, fscale = 1.0f / 16.0f, ext = 1.0f, bfast = 32.0f, bslow = 1.0f;
    const int nctx0 = 65536;
    const float theta_scale = powf(cbase, -2.0f / NROT);
    const float attn_f = 1.0f / (1.0f + 0.1f * logf(1.0f / fscale));
    auto cdim = [&](float nr) { return NROT * logf(nctx0 / (nr * 2 * (float) M_PI)) / (2 * logf(cbase)); };
    const float corr0 = std::max(0.0f, floorf(cdim(bfast))), corr1 = std::min(float(NROT - 1), ceilf(cdim(bslow)));
    if (T < 1 || T > 128 || RT < 1 || (T + RT - 1) / RT >= NCMP) { std::printf("dsattnc: T / ratio\n"); return 1; }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    Tk tk;
    if (!lib || !tk.open()) return 1;
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    using RmFn = int (*)(const float*, const float*, float*, int, int, float, void*);
    using RyFn = int (*)(const float*, float*, int, int, int, int, int, float, float, float, float, float, float, int, void*);
    using HFn = int (*)(const float*, void*, int, void*);
    using FFn = int (*)(const float*, const void*, const void*, const float*, float*, int, int, float, int, float*, void*);
    using BFn = int (*)(const void*, const float*, float*, int, int, void*);
    using PFn = int (*)(const float*, const float*, float*, int, int, int, void*);
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    const RmFn rmf = (RmFn) dlsym(lib, "talus_ds_rms_mul");
    const RyFn ryf = (RyFn) dlsym(lib, "talus_ds_rope_yarn");
    const HFn hf = (HFn) dlsym(lib, "talus_ds_f32_to_f16");
    const FFn ff = (FFn) dlsym(lib, "talus_ds_fa_decode");
    const BFn bf = (BFn) dlsym(lib, "talus_ds_bf16_mv");
    const PFn pf = (PFn) dlsym(lib, "talus_ds_comp_pool");
    if (!df || !rmf || !ryf || !hf || !ff || !bf || !pf) { std::printf("dsattnc: symbols\n"); return 1; }
    std::printf("dsattnc: ratio %d T %d PB %d theta_scale %.9g attn_factor %.9g corr [%g, %g]\n", RT, T, PB, theta_scale,
                attn_f, corr0, corr1);
    hipStream_t s;
    CK(hipStreamCreate(&s));
    int bad = 0;
    auto chk = [&](int rc) { bad |= rc != 0; };
    void* xq;
    float* scr;
    const int pbmax = *std::max_element(pbs.begin(), pbs.end());
    CK(hipMalloc(&xq, (size_t) QB / 32 * 36));
    CK(hipMalloc(&scr, (size_t) NH * pbmax * (HD + 2) * 4 + 64));
    struct Ref { std::string name; int n; float* d = nullptr; std::vector<float> c, s; };
    struct Ly {
        std::string D;
        bool src;
        uint8_t *wqa, *wqb, *wkv, *woa, *wob;
        uint16_t *wck = nullptr, *wcg = nullptr;
        float *nat, *nqa, *nkv, *snk, *ncmp = nullptr;
        std::vector<Ref> refs;
        float *xn, *qa, *qr, *qb, *q, *kvr, *kvn, *kvo, *fa, *der, *wo, *out, *stk, *stg, *stk_s, *stg_s, *cp, *cl, *cr;
        uint16_t *Kc, *Ks;
        std::vector<std::vector<float>> pbo;
        Ref& R(const char* n) { for (auto& r : refs) if (r.name == n) return r; std::abort(); }
        const float* rp(int t, const char* n) { Ref& r = R(n); return r.d + (size_t) t * r.n; }
    };
    auto rf = [&](const std::string& p) { const auto b = rd(p); std::vector<float> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    auto load = [&](Ly& L, const std::string& D, bool src) -> bool {
        L.D = D; L.src = src;
        L.wqa = up(rd(D + "/w_q_a.bin")); L.wqb = up(rd(D + "/w_q_b.bin")); L.wkv = up(rd(D + "/w_kv.bin"));
        L.woa = up(rd(D + "/w_o_a.bin")); L.wob = up(rd(D + "/w_o_b.bin"));
        L.nat = up(rf(D + "/n_attn.f32")); L.nqa = up(rf(D + "/n_q_a.f32")); L.nkv = up(rf(D + "/n_kv.f32")); L.snk = up(rf(D + "/sinks.f32"));
        std::vector<std::pair<const char*, int>> names = {{"hc_attn_pre", NE}, {"attn_norm", NE}, {"qr_norm", QA}, {"q", QB},
            {"kv", KVD}, {"attn_comp", QB}, {"attn_derope", QB}, {"attn_wo_a", OA}, {"attn_out", NE}};
        if (src) {
            L.wck = (uint16_t*) up(rd(D + "/w_ckv.bin"));
            if (RT > 1) L.wcg = (uint16_t*) up(rd(D + "/w_cgate.bin"));
            L.ncmp = up(rf(D + "/n_comp.f32"));
            names.push_back({"comp_latent", KVD});
        }
        for (auto& [n, sz] : names) {
            Ref r; r.name = n; r.n = sz;
            const auto h = rf(D + "/ref_" + n + ".f32");
            if (h.size() < (size_t) T * sz) { std::printf("dsattnc: %s/ref_%s short\n", D.c_str(), n); return false; }
            r.d = up(h); r.c.assign((size_t) T * sz, 0.0f); r.s.assign((size_t) T * sz, 0.0f);
            L.refs.push_back(std::move(r));
        }
        for (float** p : {&L.xn, &L.out}) CK(hipMalloc(p, NE * 4));
        for (float** p : {&L.qa, &L.qr}) CK(hipMalloc(p, QA * 4));
        for (float** p : {&L.qb, &L.q, &L.fa, &L.der}) CK(hipMalloc(p, QB * 4));
        for (float** p : {&L.kvr, &L.kvn, &L.kvo, &L.cp, &L.cl, &L.cr}) CK(hipMalloc(p, KVD * 4));
        for (float** p : {&L.stk, &L.stg, &L.stk_s, &L.stg_s}) { CK(hipMalloc(p, (size_t) T * KVD * 4)); CK(hipMemset(*p, 0, (size_t) T * KVD * 4)); }
        CK(hipMalloc(&L.wo, OA * 4));
        for (uint16_t** p : {&L.Kc, &L.Ks}) { CK(hipMalloc(p, (size_t) NKV * HD * 2)); CK(hipMemset(*p, 0, (size_t) NKV * HD * 2)); }
        L.pbo.assign(pbs.size(), std::vector<float>((size_t) T * QB));
        return true;
    };
    Ly LS, LC;
    if (!load(LS, DS, true) || !load(LC, DC, false)) return 1;
    void* mask;
    CK(hipMalloc(&mask, NKV * 2));
    auto set_mask = [&](int t) {
        std::vector<uint16_t> m(NKV);
        for (int c = 0; c < NRAW; ++c) m[c] = c <= t ? 0x0000 : 0xFC00;   // window 128 > T
        for (int j = 0; j < NCMP; ++j) m[NRAW + j] = j < (t + 1) / RT ? 0x0000 : 0xFC00;
        CK(hipMemcpyAsync(mask, m.data(), NKV * 2, hipMemcpyHostToDevice, s));
        CK(hipStreamSynchronize(s));
    };
    auto gemv = [&](const uint8_t* w, const float* x, float* y, int ni, int no) {
        chk(tk.q(tk.ctx, x, xq, ni, 1, s)); chk(df(14, w, xq, y, ni, no, 1, s));
    };
    auto wo_a = [&](const uint8_t* woa, const float* x, float* y) {
        chk(tk.q(tk.ctx, x, xq, QB, 1, s));
        const size_t gw = (size_t) OR * (QB / G / 256) * 210, gx = (size_t) (QB / G / 32) * 36;
        for (int g = 0; g < G; ++g)
            chk(df(14, woa + g * gw, static_cast<uint8_t*>(xq) + g * gx, y + (size_t) g * OR, QB / G, OR, 1, s));
    };
    auto rope = [&](const float* x, float* y, int rows, int pos, int fwd) {
        chk(ryf(x, y, HD, rows, NROT, NOPE, pos, theta_scale, fscale, ext, attn_f, corr0, corr1, fwd, s));
    };
    auto get = [&](std::vector<float>& h, int t, int n, const float* d) {
        CK(hipMemcpyAsync(h.data() + (size_t) t * n, d, (size_t) n * 4, hipMemcpyDeviceToHost, s));
    };
    // compressor block at token t from states stk/stg [T][512] -> rms * n_comp into L.cl; slot / write pos
    auto block_of = [&](int t, int& first, int& rs, int& slot, int& wpos) {
        if ((t + 1) % RT == 0) { first = t + 1 - RT; rs = KVD; slot = t / RT; wpos = t + 1 - RT; }
        else { first = t; rs = 0; slot = NCMP - 1; wpos = 0; }   // dummy block: current row ratio times, masked slot
    };
    auto compress = [&](Ly& L, int t, const float* stk, const float* stg) {
        int first, rs, slot, wpos;
        block_of(t, first, rs, slot, wpos);
        chk(pf(stk + (size_t) first * KVD, RT > 1 ? stg + (size_t) first * KVD : nullptr, L.cp, KVD, RT, rs, s));
        chk(rmf(L.cp, L.ncmp, L.cl, 1, KVD, eps, s));
    };
    auto write_comp = [&](Ly& L, int t, const float* cl, uint16_t* K) {
        int first, rs, slot, wpos;
        block_of(t, first, rs, slot, wpos);
        rope(cl, L.cr, 1, wpos, 1);
        chk(hf(L.cr, K + (size_t) (NRAW + slot) * HD, KVD, s));
    };
    auto fa = [&](Ly& L, const float* q, const uint16_t* K, int pb) { chk(ff(q, K, mask, L.snk, L.fa, NH, NKV, kq_scale, pb, scr, s)); };
    auto chain = [&](Ly& L, int t) {
        chk(rmf(L.rp(t, "hc_attn_pre"), L.nat, L.xn, 1, NE, eps, s));
        gemv(L.wqa, L.xn, L.qa, NE, QA);
        gemv(L.wkv, L.xn, L.kvr, NE, KVD);
        chk(rmf(L.qa, L.nqa, L.qr, 1, QA, eps, s));
        gemv(L.wqb, L.qr, L.qb, QA, QB);
        rope(L.qb, L.q, NH, t, 1);
        chk(rmf(L.kvr, L.nkv, L.kvn, 1, KVD, eps, s));
        rope(L.kvn, L.kvo, 1, t, 1);
        chk(hf(L.kvo, L.Kc + (size_t) t * HD, KVD, s));
        if (L.src) {
            chk(bf(L.wck, L.xn, L.stk + (size_t) t * KVD, NE, KVD, s));
            if (RT > 1) chk(bf(L.wcg, L.xn, L.stg + (size_t) t * KVD, NE, KVD, s));
            compress(L, t, L.stk, L.stg);
            write_comp(L, t, L.cl, L.Kc);
        } else {
            CK(hipMemcpyAsync(L.Kc + (size_t) NRAW * HD, LS.Kc + (size_t) NRAW * HD, (size_t) NCMP * HD * 2, hipMemcpyDeviceToDevice, s));
        }
        fa(L, L.q, L.Kc, PB);
        rope(L.fa, L.der, NH, t, 0);
        wo_a(L.woa, L.der, L.wo);
        gemv(L.wob, L.wo, L.out, OA, NE);
    };
    auto chained_get = [&](Ly& L, int t) {
        get(L.R("attn_norm").c, t, NE, L.xn); get(L.R("qr_norm").c, t, QA, L.qr); get(L.R("q").c, t, QB, L.q);
        get(L.R("kv").c, t, KVD, L.kvo); get(L.R("attn_comp").c, t, QB, L.fa); get(L.R("attn_derope").c, t, QB, L.der);
        get(L.R("attn_wo_a").c, t, OA, L.wo); get(L.R("attn_out").c, t, NE, L.out);
        if (L.src) get(L.R("comp_latent").c, t, KVD, L.cl);
        CK(hipStreamSynchronize(s));
    };
    auto staged = [&](Ly& L, int t) {
        chk(rmf(L.rp(t, "hc_attn_pre"), L.nat, L.xn, 1, NE, eps, s)); get(L.R("attn_norm").s, t, NE, L.xn);
        gemv(L.wqa, L.rp(t, "attn_norm"), L.qa, NE, QA); chk(rmf(L.qa, L.nqa, L.qr, 1, QA, eps, s)); get(L.R("qr_norm").s, t, QA, L.qr);
        gemv(L.wqb, L.rp(t, "qr_norm"), L.qb, QA, QB); rope(L.qb, L.q, NH, t, 1); get(L.R("q").s, t, QB, L.q);
        gemv(L.wkv, L.rp(t, "attn_norm"), L.kvr, NE, KVD); chk(rmf(L.kvr, L.nkv, L.kvn, 1, KVD, eps, s));
        rope(L.kvn, L.kvo, 1, t, 1); get(L.R("kv").s, t, KVD, L.kvo);
        chk(hf(L.rp(t, "kv"), L.Ks + (size_t) t * HD, KVD, s));
        if (L.src) {
            chk(bf(L.wck, L.rp(t, "attn_norm"), L.stk_s + (size_t) t * KVD, NE, KVD, s));
            if (RT > 1) chk(bf(L.wcg, L.rp(t, "attn_norm"), L.stg_s + (size_t) t * KVD, NE, KVD, s));
            compress(L, t, L.stk_s, L.stg_s); get(L.R("comp_latent").s, t, KVD, L.cl);
            write_comp(L, t, L.rp(t, "comp_latent"), L.Ks);
        } else {
            CK(hipMemcpyAsync(L.Ks + (size_t) NRAW * HD, LS.Ks + (size_t) NRAW * HD, (size_t) NCMP * HD * 2, hipMemcpyDeviceToDevice, s));
        }
        for (size_t i = 0; i < pbs.size(); ++i) { fa(L, L.rp(t, "q"), L.Ks, pbs[i]); get(L.pbo[i], t, QB, L.fa); }
        fa(L, L.rp(t, "q"), L.Ks, PB); get(L.R("attn_comp").s, t, QB, L.fa);
        rope(L.rp(t, "attn_comp"), L.der, NH, t, 0); get(L.R("attn_derope").s, t, QB, L.der);
        wo_a(L.woa, L.rp(t, "attn_derope"), L.wo); get(L.R("attn_wo_a").s, t, OA, L.wo);
        gemv(L.wob, L.rp(t, "attn_wo_a"), L.out, OA, NE); get(L.R("attn_out").s, t, NE, L.out);
        CK(hipStreamSynchronize(s));
    };
    for (int t = 0; t < T; ++t) {
        set_mask(t);
        chain(LS, t); chained_get(LS, t);
        chain(LC, t); chained_get(LC, t);
        staged(LS, t);
        staged(LC, t);
    }
    if (bad) { std::printf("dsattnc: a kernel call failed\n"); return 1; }
    auto put = [&](const std::string& n, const std::vector<float>& v) {
        FILE* f = std::fopen(n.c_str(), "wb"); std::fwrite(v.data(), 4, v.size(), f); std::fclose(f);
    };
    for (Ly* L : {&LS, &LC}) {
        for (auto& r : L->refs) { put(L->D + "/tl_c_" + r.name + ".f32", r.c); put(L->D + "/tl_s_" + r.name + ".f32", r.s); }
        for (size_t i = 0; i < pbs.size(); ++i) put(L->D + "/tl_s_attn_comp_pb" + std::to_string(pbs[i]) + ".f32", L->pbo[i]);
    }
    set_mask(T - 1);
    const float tt = time_ms(s, 20, [&] { chain(LS, T - 1); });
    const float tf = time_ms(s, 20, [&] { fa(LS, LS.q, LS.Kc, PB); });
    std::printf("dsattnc ratio %d T %d PB %d: wrote tl_c_* / tl_s_*; one compressed attention block (source) %.1f us (FA n_kv %d %.1f us)\n",
                RT, T, PB, tt * 1e3, NKV, tf * 1e3);
    return 0;
}

// ds41 M3: compressed attention with the lightning indexer and the top-k gather (llama.cpp b11972's sparse decode path)
// over long contexts, one token at a time: source layer S (compressor ratio r, indexer, own top-k) and consumer C (S's
// rows and S's top-k). Raw window: 256-cell ring (cell = pos % 256, visible iff t - pos < 128); compressed cache rows
// [comp 512 | indexer key 128] f16; n_comp = max(256, pad256(n_visible)); top-k k = min(n_comp, 512) as ascending ids;
// FA over [raw 256 | k gathered rows]. Files of ds-port/m3/tools/idx_prep.py (as dsattnc plus, for S, w_iqb / w_iproj /
// w_ik BF16, n_ik.f32, ncomp.i32 [T], ref_idx_score.f32 concatenated; q / attn_comp / attn_derope only at steps.i32).
// Writes per DIR tl_{c,s}_* (dense names [T], sampled names [NS]), for S tl_{c,s}_idx_score.f32 / tl_{c,s}_sel.i32
// (concatenated per step), tl_s_attn_comp_pb<N>.f32 (sampled steps whose FA n_kv is 768).
//   talus-pf-bench dsidx DIR_S DIR_C RATIO T PB768 [PB...]
int bench_dsidx(int argc, char** argv) {
    using namespace iq1s;
    if (argc < 5) { std::fprintf(stderr, "dsidx DIR_S DIR_C RATIO T PB768 [PB...]\n"); return 2; }
    const std::string DS = argv[0], DC = argv[1];
    const int RT = std::atoi(argv[2]), T = std::atoi(argv[3]), PB768 = std::atoi(argv[4]);
    std::vector<int> pbs;
    for (int i = 5; i < argc; ++i) pbs.push_back(std::atoi(argv[i]));
    constexpr int NE = 5120, QA = 1280, NH = 64, HD = 512, QB = NH * HD, KVD = 512, G = 8, OR = 1024, OA = G * OR;
    constexpr int NRAW = 256, KTOP = 512, NKVM = NRAW + KTOP, NROT = 64, NOPE = HD - NROT, WIN = 128;
    constexpr int IH = 32, ID = 128, IQB = IH * ID, CS = KVD + ID;
    const int NCM = T / RT + 2, NCMAX = std::max(256, (T / RT + 255) / 256 * 256);
    const float eps = 1e-20f, kq_scale = 1.0f / sqrtf(float(HD)), iw_scale = 1.0f / sqrtf(float(ID * IH));
    const float cbase = 160000.0f, fscale = 1.0f / 16.0f, ext = 1.0f, bfast = 32.0f, bslow = 1.0f;
    const int nctx0 = 65536;
    const float theta_scale = powf(cbase, -2.0f / NROT);
    const float attn_f = 1.0f / (1.0f + 0.1f * logf(1.0f / fscale));
    auto cdim = [&](float nr) { return NROT * logf(nctx0 / (nr * 2 * (float) M_PI)) / (2 * logf(cbase)); };
    const float corr0 = std::max(0.0f, floorf(cdim(bfast))), corr1 = std::min(float(NROT - 1), ceilf(cdim(bslow)));
    if (T < 1 || RT < 1 || NCMAX > 15360) { std::printf("dsidx: T / ratio\n"); return 1; }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    Tk tk;
    if (!lib || !tk.open()) return 1;
    using DFn = int (*)(int, const void*, const void*, float*, int, int, int, void*);
    using RmFn = int (*)(const float*, const float*, float*, int, int, float, void*);
    using RyFn = int (*)(const float*, float*, int, int, int, int, int, float, float, float, float, float, float, int, void*);
    using HFn = int (*)(const float*, void*, int, void*);
    using FFn = int (*)(const float*, const void*, const void*, const float*, float*, int, int, float, int, float*, void*);
    using BFn = int (*)(const void*, const float*, float*, int, int, void*);
    using PFn = int (*)(const float*, const float*, float*, int, int, int, void*);
    using LFn = int (*)(const float*, const void*, int, const float*, float, const void*, float*, int, int, void*);
    using TFn = int (*)(const float*, int, int, int*, void*);
    using GFn = int (*)(const void*, int, const int*, int, int, void*, void*, void*);
    const DFn df = (DFn) dlsym(lib, "talus_ds_dense_mmvq");
    const RmFn rmf = (RmFn) dlsym(lib, "talus_ds_rms_mul");
    const RyFn ryf = (RyFn) dlsym(lib, "talus_ds_rope_yarn");
    const HFn hf = (HFn) dlsym(lib, "talus_ds_f32_to_f16");
    const FFn ff = (FFn) dlsym(lib, "talus_ds_fa_decode");
    const BFn bf = (BFn) dlsym(lib, "talus_ds_bf16_mv");
    const PFn pf = (PFn) dlsym(lib, "talus_ds_comp_pool");
    const LFn lf = (LFn) dlsym(lib, "talus_ds_lidx");
    const TFn tf_ = (TFn) dlsym(lib, "talus_ds_topk_sorted");
    const GFn gf = (GFn) dlsym(lib, "talus_ds_gather_sel");
    if (!df || !rmf || !ryf || !hf || !ff || !bf || !pf || !lf || !tf_ || !gf) { std::printf("dsidx: symbols\n"); return 1; }
    std::printf("dsidx: ratio %d T %d PB768 %d NCM %d NCMAX %d\n", RT, T, PB768, NCM, NCMAX);
    hipStream_t s;
    CK(hipStreamCreate(&s));
    int bad = 0;
    auto chk = [&](int rc) { bad |= rc != 0; };
    auto rf = [&](const std::string& p) { const auto b = rd(p); std::vector<float> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    auto ri = [&](const std::string& p) { const auto b = rd(p); std::vector<int> v(b.size() / 4); std::memcpy(v.data(), b.data(), b.size()); return v; };
    const std::vector<int> steps = ri(DS + "/steps.i32"), ncomp = ri(DS + "/ncomp.i32");
    const int NS = (int) steps.size();
    if ((int) ncomp.size() < T) { std::printf("dsidx: ncomp short\n"); return 1; }
    std::vector<int> slot_of(T, -1);
    for (int i = 0; i < NS; ++i) if (steps[i] < T) slot_of[steps[i]] = i;
    // reference n_comp per step (0: no compressed row visible, llama.cpp attends the window only)
    for (int t = 0; t < T; ++t) {
        const int nv = (t + 1) / RT, mine = nv == 0 ? 0 : std::max(256, (nv + 255) / 256 * 256);
        if (ncomp[t] != mine && !(nv == 0 && ncomp[t] == 256)) { std::printf("dsidx: n_comp t %d ref %d mine %d\n", t, ncomp[t], mine); return 1; }
    }
    void* xq;
    float* scr;
    // TP_DSIDX_DENSE=1: also run llama.cpp's HIP layout in the staged arm (raw cells linear to pad256(t+1), then all n_comp
    // compressed rows under the window + top-k mask, dense FA) for PB 2..48 -> tl_s_dense_pb*.f32, dense_nkv.i32
    const bool dense = std::getenv("TP_DSIDX_DENSE") && std::atoi(std::getenv("TP_DSIDX_DENSE")) == 1;
    constexpr int DPB0 = 2, DPB1 = 48;
    const int NRD = std::max(256, (T + 255) / 256 * 256), NKD = NRD + NCMAX;
    int pbmax = std::max(PB768, dense ? DPB1 : 8);
    for (int p : pbs) pbmax = std::max(pbmax, p);
    CK(hipMalloc(&xq, (size_t) QB / 32 * 36));
    CK(hipMalloc(&scr, (size_t) NH * pbmax * (HD + 2) * 4 + 64));
    struct Ref { std::string name; int n; bool sp; float* d = nullptr; std::vector<float> c, s; };
    struct Ly {
        std::string D;
        bool src;
        uint8_t *wqa, *wqb, *wkv, *woa, *wob;
        uint16_t *wck = nullptr, *wcg = nullptr, *wiq = nullptr, *wip = nullptr, *wik = nullptr;
        float *nat, *nqa, *nkv, *snk, *ncmp = nullptr, *nik = nullptr;
        std::vector<Ref> refs;
        float *xn, *qa, *qr, *qb, *q, *kvr, *kvn, *kvo, *fa, *der, *wo, *out, *stk, *stg, *stk_s, *stg_s, *cp, *cl, *cr;
        float *iqr, *iq, *iw, *ikr, *ikn, *ikr2, *sc, *rsc;
        uint16_t *Kc, *Ks, *Cc = nullptr, *Cs = nullptr, *Mc, *Ms, *Kd = nullptr, *Md = nullptr;
        std::vector<std::vector<float>> dpo;
        std::vector<int> dnkv;
        int *selc, *sels;
        std::vector<float> scc, scs;
        std::vector<int> slc, sls;
        std::vector<std::vector<float>> pbo;
        Ref& R(const char* n) { for (auto& r : refs) if (r.name == n) return r; std::abort(); }
        const float* rp(int t, const char* n, int si = -1) { Ref& r = R(n); return r.d + (size_t) (r.sp ? si : t) * r.n; }
    };
    auto load = [&](Ly& L, const std::string& D, bool src) -> bool {
        L.D = D; L.src = src;
        L.wqa = up(rd(D + "/w_q_a.bin")); L.wqb = up(rd(D + "/w_q_b.bin")); L.wkv = up(rd(D + "/w_kv.bin"));
        L.woa = up(rd(D + "/w_o_a.bin")); L.wob = up(rd(D + "/w_o_b.bin"));
        L.nat = up(rf(D + "/n_attn.f32")); L.nqa = up(rf(D + "/n_q_a.f32")); L.nkv = up(rf(D + "/n_kv.f32")); L.snk = up(rf(D + "/sinks.f32"));
        std::vector<std::tuple<const char*, int, bool>> names = {{"hc_attn_pre", NE, false}, {"attn_norm", NE, false},
            {"qr_norm", QA, false}, {"q", QB, true}, {"kv", KVD, false}, {"attn_comp", QB, true}, {"attn_derope", QB, true},
            {"attn_wo_a", OA, false}, {"attn_out", NE, false}};
        if (src) {
            L.wck = (uint16_t*) up(rd(D + "/w_ckv.bin"));
            if (RT > 1) L.wcg = (uint16_t*) up(rd(D + "/w_cgate.bin"));
            L.wiq = (uint16_t*) up(rd(D + "/w_iqb.bin")); L.wip = (uint16_t*) up(rd(D + "/w_iproj.bin"));
            L.wik = (uint16_t*) up(rd(D + "/w_ik.bin"));
            L.ncmp = up(rf(D + "/n_comp.f32")); L.nik = up(rf(D + "/n_ik.f32"));
            names.push_back({"comp_latent", KVD, false});
            L.rsc = up(rf(D + "/ref_idx_score.f32"));
        }
        for (auto& [n, sz, sp] : names) {
            Ref r; r.name = n; r.n = sz; r.sp = sp;
            const size_t rows = sp ? NS : T;
            const auto h = rf(D + "/ref_" + n + ".f32");
            if (h.size() < rows * sz) { std::printf("dsidx: %s/ref_%s short\n", D.c_str(), n); return false; }
            r.d = up(h); r.c.assign(rows * sz, 0.0f); r.s.assign(rows * sz, 0.0f);
            L.refs.push_back(std::move(r));
        }
        for (float** p : {&L.xn, &L.out}) CK(hipMalloc(p, NE * 4));
        for (float** p : {&L.qa, &L.qr}) CK(hipMalloc(p, QA * 4));
        for (float** p : {&L.qb, &L.q, &L.fa, &L.der}) CK(hipMalloc(p, QB * 4));
        for (float** p : {&L.kvr, &L.kvn, &L.kvo, &L.cp, &L.cl, &L.cr}) CK(hipMalloc(p, KVD * 4));
        for (float** p : {&L.iqr, &L.iq}) CK(hipMalloc(p, IQB * 4));
        for (float** p : {&L.iw, &L.ikr, &L.ikn, &L.ikr2}) CK(hipMalloc(p, ID * 4));
        CK(hipMalloc(&L.sc, (size_t) NCMAX * 4));
        for (float** p : {&L.stk, &L.stg, &L.stk_s, &L.stg_s}) { CK(hipMalloc(p, (size_t) T * KVD * 4)); CK(hipMemset(*p, 0, (size_t) T * KVD * 4)); }
        CK(hipMalloc(&L.wo, OA * 4));
        for (uint16_t** p : {&L.Kc, &L.Ks}) { CK(hipMalloc(p, (size_t) NKVM * HD * 2)); CK(hipMemset(*p, 0, (size_t) NKVM * HD * 2)); }
        for (uint16_t** p : {&L.Mc, &L.Ms}) CK(hipMalloc(p, NKVM * 2));
        for (int** p : {&L.selc, &L.sels}) CK(hipMalloc(p, KTOP * 4));
        if (src) for (uint16_t** p : {&L.Cc, &L.Cs}) { CK(hipMalloc(p, (size_t) std::max(NCM, NCMAX) * CS * 2)); CK(hipMemset(*p, 0, (size_t) std::max(NCM, NCMAX) * CS * 2)); }
        L.pbo.assign(pbs.size(), std::vector<float>((size_t) NS * QB));
        if (dense) {
            CK(hipMalloc(&L.Kd, (size_t) NKD * HD * 2)); CK(hipMemset(L.Kd, 0, (size_t) NKD * HD * 2));
            CK(hipMalloc(&L.Md, (size_t) NKD * 2));
            L.dpo.assign(DPB1 - DPB0 + 1, std::vector<float>((size_t) NS * QB));
            L.dnkv.assign(NS, 0);
        }
        return true;
    };
    Ly LS, LC;
    if (!load(LS, DS, true) || !load(LC, DC, false)) return 1;
    std::vector<size_t> soff(T + 1, 0);
    for (int t = 0; t < T; ++t) soff[t + 1] = soff[t] + ncomp[t];
    uint16_t* cmask;
    CK(hipMalloc(&cmask, (size_t) NCMAX * 2));
    int* iota_d;
    {
        std::vector<int> io(NCMAX);
        for (int i = 0; i < NCMAX; ++i) io[i] = i;
        iota_d = up(io);
    }
    std::vector<int> cell_pos(NRAW, -1);
    int nv = 0, nc = 0, ks = 0, nkv = NRAW;
    auto set_step = [&](int t) {
        cell_pos[t % NRAW] = t;
        std::vector<uint16_t> m(NRAW);
        for (int c = 0; c < NRAW; ++c) m[c] = cell_pos[c] >= 0 && cell_pos[c] <= t && t - cell_pos[c] < WIN ? 0x0000 : 0xFC00;
        for (Ly* L : {&LS, &LC}) for (uint16_t* M : {L->Mc, L->Ms}) CK(hipMemcpyAsync(M, m.data(), NRAW * 2, hipMemcpyHostToDevice, s));
        nv = (t + 1) / RT; nc = ncomp[t]; ks = std::min(nc, KTOP); nkv = NRAW + ks;
        std::vector<uint16_t> cm(std::max(nc, 1));
        for (int j = 0; j < nc; ++j) cm[j] = j < nv ? 0x0000 : 0xFC00;
        if (nc) CK(hipMemcpyAsync(cmask, cm.data(), nc * 2, hipMemcpyHostToDevice, s));
        CK(hipStreamSynchronize(s));
    };
    auto pb_of = [&](int n) { return n == 256 ? 4 : n == 512 ? 8 : PB768; };
    auto gemv = [&](const uint8_t* w, const float* x, float* y, int ni, int no) {
        chk(tk.q(tk.ctx, x, xq, ni, 1, s)); chk(df(14, w, xq, y, ni, no, 1, s));
    };
    auto wo_a = [&](const uint8_t* woa, const float* x, float* y) {
        chk(tk.q(tk.ctx, x, xq, QB, 1, s));
        const size_t gw = (size_t) OR * (QB / G / 256) * 210, gx = (size_t) (QB / G / 32) * 36;
        for (int g = 0; g < G; ++g)
            chk(df(14, woa + g * gw, static_cast<uint8_t*>(xq) + g * gx, y + (size_t) g * OR, QB / G, OR, 1, s));
    };
    auto rope = [&](const float* x, float* y, int ne0, int rows, int noffs, int pos, int fwd) {
        chk(ryf(x, y, ne0, rows, NROT, noffs, pos, theta_scale, fscale, ext, attn_f, corr0, corr1, fwd, s));
    };
    auto get = [&](std::vector<float>& h, int row, int n, const float* d) {
        CK(hipMemcpyAsync(h.data() + (size_t) row * n, d, (size_t) n * 4, hipMemcpyDeviceToHost, s));
    };
    auto block_of = [&](int t, int& first, int& rs, int& slot, int& wpos) {
        if ((t + 1) % RT == 0) { first = t + 1 - RT; rs = KVD; slot = t / RT; wpos = t + 1 - RT; }
        else { first = t; rs = 0; slot = NCM - 1; wpos = 0; }
    };
    auto compress = [&](Ly& L, int t, const float* stk, const float* stg) {
        int first, rs, slot, wpos;
        block_of(t, first, rs, slot, wpos);
        chk(pf(stk + (size_t) first * KVD, RT > 1 ? stg + (size_t) first * KVD : nullptr, L.cp, KVD, RT, rs, s));
        chk(rmf(L.cp, L.ncmp, L.cl, 1, KVD, eps, s));
    };
    // compressed row [rope(comp) | rope(rms(W_ik comp) * n_ik)] f16 at its slot
    auto write_comp = [&](Ly& L, int t, const float* cl, uint16_t* C) {
        int first, rs, slot, wpos;
        block_of(t, first, rs, slot, wpos);
        rope(cl, L.cr, HD, 1, NOPE, wpos, 1);
        chk(hf(L.cr, C + (size_t) slot * CS, KVD, s));
        chk(bf(L.wik, cl, L.ikr, KVD, ID, s));
        chk(rmf(L.ikr, L.nik, L.ikn, 1, ID, eps, s));
        rope(L.ikn, L.ikr2, ID, 1, ID - NROT, wpos, 1);
        chk(hf(L.ikr2, C + (size_t) slot * CS + KVD, ID, s));
    };
    auto indexer = [&](Ly& L, int t, const float* qr, const float* xn, const uint16_t* C) {
        chk(bf(L.wiq, qr, L.iqr, QA, IQB, s));
        rope(L.iqr, L.iq, ID, IH, ID - NROT, t, 1);
        chk(bf(L.wip, xn, L.iw, NE, IH, s));
        chk(lf(L.iq, C + KVD, CS, L.iw, iw_scale, cmask, L.sc, IH, nc, s));
    };
    auto fa = [&](Ly& L, const float* q, const uint16_t* K, const uint16_t* M, int pb) {
        chk(ff(q, K, M, L.snk, L.fa, NH, nkv, kq_scale, pb, scr, s));
    };
    auto put_idx = [&](Ly& L, int t, std::vector<float>& sch, std::vector<int>& slh, const int* sel) {
        const size_t o = sch.size();
        sch.resize(o + nc); slh.resize(slh.size() + ks);
        CK(hipMemcpyAsync(sch.data() + o, L.sc, (size_t) nc * 4, hipMemcpyDeviceToHost, s));
        CK(hipMemcpyAsync(slh.data() + slh.size() - ks, sel, (size_t) ks * 4, hipMemcpyDeviceToHost, s));
        CK(hipStreamSynchronize(s));
    };
    auto chain = [&](Ly& L, int t) {
        chk(rmf(L.rp(t, "hc_attn_pre"), L.nat, L.xn, 1, NE, eps, s));
        gemv(L.wqa, L.xn, L.qa, NE, QA);
        gemv(L.wkv, L.xn, L.kvr, NE, KVD);
        chk(rmf(L.qa, L.nqa, L.qr, 1, QA, eps, s));
        gemv(L.wqb, L.qr, L.qb, QA, QB);
        rope(L.qb, L.q, HD, NH, NOPE, t, 1);
        chk(rmf(L.kvr, L.nkv, L.kvn, 1, KVD, eps, s));
        rope(L.kvn, L.kvo, HD, 1, NOPE, t, 1);
        chk(hf(L.kvo, L.Kc + (size_t) (t % NRAW) * HD, KVD, s));
        if (L.src) {
            chk(bf(L.wck, L.xn, L.stk + (size_t) t * KVD, NE, KVD, s));
            if (RT > 1) chk(bf(L.wcg, L.xn, L.stg + (size_t) t * KVD, NE, KVD, s));
            compress(L, t, L.stk, L.stg);
            write_comp(L, t, L.cl, L.Cc);
            if (nc) {
                indexer(L, t, L.qr, L.xn, L.Cc);
                chk(tf_(L.sc, nc, ks, L.selc, s));
            }
        }
        if (nc) chk(gf(LS.Cc, CS, LS.selc, ks, nv, L.Kc + (size_t) NRAW * HD, L.Mc + NRAW, s));
        fa(L, L.q, L.Kc, L.Mc, pb_of(nkv));
        rope(L.fa, L.der, HD, NH, NOPE, t, 0);
        wo_a(L.woa, L.der, L.wo);
        gemv(L.wob, L.wo, L.out, OA, NE);
    };
    auto chained_get = [&](Ly& L, int t) {
        const int si = slot_of[t];
        get(L.R("attn_norm").c, t, NE, L.xn); get(L.R("qr_norm").c, t, QA, L.qr); get(L.R("kv").c, t, KVD, L.kvo);
        get(L.R("attn_wo_a").c, t, OA, L.wo); get(L.R("attn_out").c, t, NE, L.out);
        if (si >= 0) { get(L.R("q").c, si, QB, L.q); get(L.R("attn_comp").c, si, QB, L.fa); get(L.R("attn_derope").c, si, QB, L.der); }
        if (L.src) get(L.R("comp_latent").c, t, KVD, L.cl);
        CK(hipStreamSynchronize(s));
        if (L.src && nc) put_idx(L, t, L.scc, L.slc, L.selc);
    };
    auto staged = [&](Ly& L, int t) {
        const int si = slot_of[t];
        chk(rmf(L.rp(t, "hc_attn_pre"), L.nat, L.xn, 1, NE, eps, s)); get(L.R("attn_norm").s, t, NE, L.xn);
        gemv(L.wqa, L.rp(t, "attn_norm"), L.qa, NE, QA); chk(rmf(L.qa, L.nqa, L.qr, 1, QA, eps, s)); get(L.R("qr_norm").s, t, QA, L.qr);
        if (si >= 0) { gemv(L.wqb, L.rp(t, "qr_norm"), L.qb, QA, QB); rope(L.qb, L.q, HD, NH, NOPE, t, 1); get(L.R("q").s, si, QB, L.q); }
        gemv(L.wkv, L.rp(t, "attn_norm"), L.kvr, NE, KVD); chk(rmf(L.kvr, L.nkv, L.kvn, 1, KVD, eps, s));
        rope(L.kvn, L.kvo, HD, 1, NOPE, t, 1); get(L.R("kv").s, t, KVD, L.kvo);
        chk(hf(L.rp(t, "kv"), L.Ks + (size_t) (t % NRAW) * HD, KVD, s));
        if (L.src) {
            chk(bf(L.wck, L.rp(t, "attn_norm"), L.stk_s + (size_t) t * KVD, NE, KVD, s));
            if (RT > 1) chk(bf(L.wcg, L.rp(t, "attn_norm"), L.stg_s + (size_t) t * KVD, NE, KVD, s));
            compress(L, t, L.stk_s, L.stg_s); get(L.R("comp_latent").s, t, KVD, L.cl);
            write_comp(L, t, L.rp(t, "comp_latent"), L.Cs);
            if (nc) {
                indexer(L, t, L.rp(t, "qr_norm"), L.rp(t, "attn_norm"), L.Cs);
                chk(tf_(L.rsc + soff[t], nc, ks, L.sels, s));   // top-k of the reference scores
                CK(hipStreamSynchronize(s));
                put_idx(L, t, L.scs, L.sls, L.sels);
            }
        }
        if (nc) chk(gf(LS.Cs, CS, LS.sels, ks, nv, L.Ks + (size_t) NRAW * HD, L.Ms + NRAW, s));
        if (si >= 0) {
            for (size_t i = 0; i < pbs.size(); ++i) if (nkv == NKVM) { fa(L, L.rp(t, "q", si), L.Ks, L.Ms, pbs[i]); get(L.pbo[i], si, QB, L.fa); }
            fa(L, L.rp(t, "q", si), L.Ks, L.Ms, pb_of(nkv)); get(L.R("attn_comp").s, si, QB, L.fa);
            rope(L.rp(t, "attn_comp", si), L.der, HD, NH, NOPE, t, 0); get(L.R("attn_derope").s, si, QB, L.der);
            wo_a(L.woa, L.rp(t, "attn_derope", si), L.wo); get(L.R("attn_wo_a").s, t, OA, L.wo);
        }
        gemv(L.wob, L.rp(t, "attn_wo_a"), L.out, OA, NE); get(L.R("attn_out").s, t, NE, L.out);
        if (dense) {
            chk(hf(L.rp(t, "kv"), L.Kd + (size_t) t * HD, KVD, s));
            if (si >= 0) {
                const int nraw = std::max(256, (t + 1 + 255) / 256 * 256), nkd = nraw + nc;
                std::vector<uint16_t> m(nkd, 0xFC00);
                for (int c = 0; c <= t; ++c) if (t - c < WIN) m[c] = 0x0000;
                if (nc) {
                    chk(gf(LS.Cs, CS, iota_d, nc, nv, L.Kd + (size_t) nraw * HD, L.Md + nraw, s));
                    const int* sel = LS.sls.data() + LS.sls.size() - ks;
                    for (int j = 0; j < ks; ++j) if (sel[j] >= 0 && sel[j] < nv) m[nraw + sel[j]] = 0x0000;
                }
                CK(hipStreamSynchronize(s));
                CK(hipMemcpyAsync(L.Md, m.data(), (size_t) nkd * 2, hipMemcpyHostToDevice, s));
                L.dnkv[si] = nkd;
                const int nkv0 = nkv;
                nkv = nkd;
                for (int p = DPB0; p <= DPB1; ++p) { fa(L, L.rp(t, "q", si), L.Kd, L.Md, p); get(L.dpo[p - DPB0], si, QB, L.fa); }
                nkv = nkv0;
            }
        }
        CK(hipStreamSynchronize(s));
    };
    for (int t = 0; t < T; ++t) {
        set_step(t);
        chain(LS, t); chained_get(LS, t);
        chain(LC, t); chained_get(LC, t);
        staged(LS, t);
        staged(LC, t);
        if (bad) { std::printf("dsidx: a kernel call failed at t %d\n", t); return 1; }
    }
    auto put = [&](const std::string& n, const void* v, size_t nb) {
        FILE* f = std::fopen(n.c_str(), "wb"); std::fwrite(v, 1, nb, f); std::fclose(f);
    };
    for (Ly* L : {&LS, &LC}) {
        for (auto& r : L->refs) {
            put(L->D + "/tl_c_" + r.name + ".f32", r.c.data(), r.c.size() * 4);
            put(L->D + "/tl_s_" + r.name + ".f32", r.s.data(), r.s.size() * 4);
        }
        for (size_t i = 0; i < pbs.size(); ++i) put(L->D + "/tl_s_attn_comp_pb" + std::to_string(pbs[i]) + ".f32", L->pbo[i].data(), L->pbo[i].size() * 4);
        if (dense) {
            for (int p = DPB0; p <= DPB1; ++p) put(L->D + "/tl_s_dense_pb" + std::to_string(p) + ".f32", L->dpo[p - DPB0].data(), L->dpo[p - DPB0].size() * 4);
            put(L->D + "/dense_nkv.i32", L->dnkv.data(), L->dnkv.size() * 4);
        }
    }
    put(DS + "/tl_c_idx_score.f32", LS.scc.data(), LS.scc.size() * 4); put(DS + "/tl_s_idx_score.f32", LS.scs.data(), LS.scs.size() * 4);
    put(DS + "/tl_c_sel.i32", LS.slc.data(), LS.slc.size() * 4); put(DS + "/tl_s_sel.i32", LS.sls.data(), LS.sls.size() * 4);
    const int tl = T - 1;
    const float tt = time_ms(s, 20, [&] { chain(LS, tl); });
    const float tc = time_ms(s, 20, [&] { chain(LC, tl); });
    const float ti = time_ms(s, 20, [&] { indexer(LS, tl, LS.qr, LS.xn, LS.Cc); chk(tf_(LS.sc, nc, ks, LS.selc, s)); });
    const float tfa = time_ms(s, 20, [&] { fa(LS, LS.q, LS.Kc, LS.Mc, pb_of(nkv)); });
    std::printf("dsidx ratio %d T %d: wrote tl_*; t %d n_comp %d k %d n_kv %d: source block %.1f us, consumer %.1f us, "
                "indexer+top-k %.1f us, FA %.1f us%s\n", RT, T, tl, nc, ks, nkv, tt * 1e3, tc * 1e3, ti * 1e3, tfa * 1e3,
                bad ? " (KERNEL FAIL)" : "");
    return bad;
}

int bench_moe(int argc, char** argv) {
    namespace MMQ = strata::prefill::mmq;
    if (argc < 6) { std::fprintf(stderr, "moe TYPE N K E TOPK T [skew]\n"); return 2; }
    const int type = std::atoi(argv[0]), N = std::atoi(argv[1]), K = std::atoi(argv[2]), E = std::atoi(argv[3]);
    const int topk = std::atoi(argv[4]), T = std::atoi(argv[5]);
    const double skew = argc > 6 ? std::atof(argv[6]) : 0.0;   // Zipf-like exponent of the expert popularity
    const bool has_mmq = MMQ::supported(type);   // (IQ1_M: no MMQ; checked against tp_i8gemm on the first experts)
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(99);
    std::vector<double> wgt(E);
    for (int e = 0; e < E; ++e) wgt[e] = 1.0 / std::pow(1.0 + e, skew);
    std::discrete_distribution<int> pick(wgt.begin(), wgt.end());
    std::vector<int> cnt(E, 0);
    for (int t = 0; t < T; ++t) {
        std::vector<int> sel;
        while ((int) sel.size() < topk) { const int e = pick(rng); if (std::find(sel.begin(), sel.end(), e) == sel.end()) sel.push_back(e); }
        for (int e : sel) ++cnt[e];
    }
    std::vector<int32_t> hb(E + 1, 0);
    for (int e = 0; e < E; ++e) hb[e + 1] = hb[e] + cnt[e];
    const int R = hb[E];
    const int mx = *std::max_element(cnt.begin(), cnt.end());
    const size_t eb = MMQ::matrix_bytes(type, N, K);
    std::vector<uint8_t> hw(eb * E + 4096, 0);
    for (auto& b : hw) b = (uint8_t) (rng() & 0xff);
    // sane FP16 scales in every block's first two bytes (Q3_K: last two) - the same trick as bench_i8
    auto block_bytes = [](int t) {
        switch (t) { case 23: return 136; case 21: return 110; case 18: return 98; case 16: return 66; case 20: return 18;
                     case 11: return 110; case 17: return 74; case 22: return 82; case 12: return 144; case 13: return 176;
                     case 14: return 210; case 10: return 84; case 8: return 34; case 29: return 56; case 19: return 50; default: return 0; }
    };
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    const int bb = block_bytes(type);
    if (bb)
        for (size_t b = 0; b < hw.size() / bb; ++b) {
            __half d = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng)), m = __float2half(ud(rng));
            if (type == 11) std::memcpy(&hw[b * bb + bb - 2], &d, 2);
            else if (type == 14) std::memcpy(&hw[b * bb + bb - 2], &d, 2);
            else if (type == 10) { std::memcpy(&hw[b * bb + bb - 4], &d, 2); std::memcpy(&hw[b * bb + bb - 2], &m, 2); }
            else if (type == 29) {
                uint16_t u; std::memcpy(&u, &d, 2);
                uint16_t* sc = (uint16_t*) &hw[b * bb + 48];
                for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | (((u >> (4 * j)) & 0xf) << 12));
            }
            else std::memcpy(&hw[b * bb], &d, 2);
            if (type == 12 || type == 13) std::memcpy(&hw[b * bb + 2], &m, 2);
        }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) R * K);
    for (auto& v : hx) v = nd(rng);
    void *w, *xq;
    float *x, *d;
    int32_t *bounds, *ids;
    CK(hipMalloc(&w, hw.size()));
    CK(hipMalloc(&x, hx.size() * 4));
    CK(hipMalloc(&xq, MMQ::q8_bytes(R, K)));
    CK(hipMalloc(&d, (size_t) R * N * 4));
    CK(hipMalloc(&bounds, (E + 1) * 4));
    CK(hipMalloc(&ids, (size_t) R * 4));
    CK(hipMemcpy(w, hw.data(), hw.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(bounds, hb.data(), (E + 1) * 4, hipMemcpyHostToDevice));
    MMQ::iota(ids, R, s);
    MMQ::quantize(x, nullptr, xq, has_mmq ? type : 22, K, K, R, s);
    MMQ::Context ctx;
    MMQ::Product p;
    p.w = w; p.type = type; p.w_rows = N; p.w_cols = K; p.expert_bytes = eb; p.n = E; p.xq = xq;
    p.bounds = bounds; p.ids = ids; p.total_rows = R; p.max_rows = mx; p.dst = d; p.ld_dst = N;
    static const bool fast = std::getenv("TP_BENCH_MOE_FAST") != nullptr;   // tp_moe timings only (reference still checked)
    const float t = has_mmq && !fast ? time_ms(s, 10, [&] { ctx.run(p, s); }) : -1.f;
    const double ops = 2.0 * N * K * R;
    // the same rows as one dense matrix (expert 0 for all): the no-grouping reference
    MMQ::Product q = p;
    int32_t* b1;
    CK(hipMalloc(&b1, 8));
    MMQ::set_bounds(b1, R, s);
    q.n = 1; q.bounds = b1; q.max_rows = R;
    const float t1 = has_mmq && !fast ? time_ms(s, 10, [&] { ctx.run(q, s); }) : -1.f;
    // tp_moe: same product, bitwise against MMQ grouped
    float* d2;
    CK(hipMalloc(&d2, (size_t) R * N * 4));
    talus::prefill::MoeProduct mp;
    mp.w = w; mp.type = type; mp.expert_bytes = eb; mp.n = N; mp.k = K; mp.n_experts = E; mp.xq = xq; mp.bounds = bounds;
    mp.ids = ids; mp.total_rows = R; mp.max_rows = mx; mp.dst = d2; mp.ld_dst = N;
    float t2 = -1.f, t3 = -1.f;
    size_t ndiff = 0;
    if (talus::prefill::moe_supported(type, N, K)) {
        if (has_mmq) ctx.run(p, s);   // reference into d
        if (const char* vl = std::getenv("TP_BENCH_MOE_VERS")) {   // interleaved A/B of versions, median of rounds
            std::vector<int> vs;
            for (const char* q = vl; *q;) { vs.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
            const int rounds = std::getenv("TP_BENCH_ROUNDS") ? std::atoi(std::getenv("TP_BENCH_ROUNDS")) : 7;
            std::vector<std::vector<float>> tv(vs.size());
            for (int r = 0; r < rounds; ++r)
                for (size_t i = 0; i < vs.size(); ++i) {
                    talus::prefill::moe_set_version(vs[i]);
                    tv[i].push_back(time_ms(s, 5, [&] { talus::prefill::moe_gemm(mp, s); }));
                }
            std::printf("ab %s T %d:", argv[0], T);
            for (size_t i = 0; i < vs.size(); ++i) {
                std::sort(tv[i].begin(), tv[i].end());
                const float med = tv[i][tv[i].size() / 2];
                // bitwise check of this version against the reference
                talus::prefill::moe_set_version(vs[i]);
                CK(hipMemset(d2, 0, (size_t) R * N * 4));
                talus::prefill::moe_gemm(mp, s);
                std::vector<float> ry((size_t) R * N), rr((size_t) R * N);
                CK(hipMemcpy(ry.data(), d2, ry.size() * 4, hipMemcpyDeviceToHost));
                size_t nd = 0;
                if (has_mmq) {
                    CK(hipMemcpy(rr.data(), d, rr.size() * 4, hipMemcpyDeviceToHost));
                    for (size_t j = 0; j < rr.size(); ++j) nd += std::memcmp(&rr[j], &ry[j], 4) != 0;
                }
                std::printf("  v%d %.1f%s", vs[i], ops / med / 1e9, nd ? "*" : "");
            }
            std::printf("\n");
            talus::prefill::moe_set_version(-1);
        }
        t2 = time_ms(s, 10, [&] { talus::prefill::moe_gemm(mp, s); });
        {   // as served (the engines pass max_rows = T, an upper bound)
            talus::prefill::MoeProduct ms = mp;
            ms.max_rows = T;
            t3 = time_ms(s, 10, [&] { talus::prefill::moe_gemm(ms, s); });
        }
        std::vector<float> r((size_t) R * N), y((size_t) R * N);
        CK(hipMemcpy(y.data(), d2, y.size() * 4, hipMemcpyDeviceToHost));
        if (has_mmq) {
            CK(hipMemcpy(r.data(), d, r.size() * 4, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < r.size(); ++i) ndiff += std::memcmp(&r[i], &y[i], 4) != 0;
        } else {   // the first 4 experts' rows against tp_i8gemm on the expanded expert (rows re-quantized alone)
            for (int e = 0; e < std::min(E, 4); ++e) {
                const int r0 = hb[e], re = hb[e + 1] - hb[e];
                if (re == 0) continue;
                talus::prefill::I8Cache cache;
                const void* we = (const char*) w + (size_t) e * eb;
                if (!cache.add(we, type, N, K, s)) { std::printf("moe: expansion failed\n"); ndiff = 1; break; }
                void* xe;
                float* de;
                CK(hipMalloc(&xe, MMQ::q8_bytes(re, K)));
                CK(hipMalloc(&de, (size_t) re * N * 4));
                MMQ::quantize(x + (size_t) r0 * K, nullptr, xe, 22, K, K, re, s);
                talus::prefill::i8gemm(*cache.find(we), xe, re, de, N, s);
                std::vector<float> z((size_t) re * N);
                CK(hipMemcpy(z.data(), de, z.size() * 4, hipMemcpyDeviceToHost));
                for (size_t i = 0; i < z.size(); ++i) ndiff += std::memcmp(&z[i], &y[(size_t) r0 * N + i], 4) != 0;
                CK(hipFree(xe)); CK(hipFree(de));
            }
        }
    }
    if (std::getenv("TP_BENCH_W16") && t2 > 0) {   // the fp16 WMMA kernels on the same product
        float* d3;
        CK(hipMalloc(&d3, (size_t) R * N * 4));
        talus::prefill::MoeProduct mw = mp;
        mw.dst = d3;
        mw.max_rows = T;   // as served
        if (talus::prefill::moe_gemm_w16(mw, s, true)) {
            const float tw = time_ms(s, 10, [&] { talus::prefill::moe_gemm_w16(mw, s, true); });
            talus::prefill::moe_gemm(mp, s);
            talus::prefill::moe_gemm_w16(mw, s, true);
            std::vector<float> a((size_t) R * N), c((size_t) R * N);
            CK(hipMemcpy(a.data(), d2, a.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(c.data(), d3, c.size() * 4, hipMemcpyDeviceToHost));
            std::printf("w16 %d T %d: int8 tp_moe %.3f ms (%.1f TOPS)  fp16 %.3f ms (%.1f TOPS, x%.2f)\n", type, T, t3, ops / t3 / 1e9, tw,
                        ops / tw / 1e9, t3 / tw);
            w16_cmp("w16", a, c, N);
        } else {
            std::printf("w16 %d: not covered\n", type);
        }
        CK(hipFree(d3));
    }
    if (std::getenv("TP_BENCH_BF16") && type == 20 && K % 128 == 0) {
        // Prototype: W4A16-style IQ4_NL experts (bf16 activations) against tp_moe's output (not bitwise)
        std::vector<__bf16> hb((size_t) R * K);
        for (size_t i = 0; i < hb.size(); ++i) hb[i] = (__bf16) hx[i];
        __bf16* xb;
        float* db;
        CK(hipMalloc(&xb, hb.size() * 2));
        CK(hipMemcpy(xb, hb.data(), hb.size() * 2, hipMemcpyHostToDevice));
        CK(hipMalloc(&db, (size_t) R * N * 4));
        const dim3 g((unsigned) ((mx + 127) / 128), (unsigned) (N / 128), (unsigned) E);
        auto run = [&] { k_bench_moe_bf16_iq4nl<<<g, dim3(32, 8), 0, s>>>((const uint8_t*) w, eb, K, xb, bounds, ids, db, N); };
        const float tb = time_ms(s, 10, run);
        talus::prefill::moe_gemm(mp, s);
        std::vector<float> a((size_t) R * N), c((size_t) R * N);
        CK(hipMemcpy(a.data(), d2, a.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(c.data(), db, c.size() * 4, hipMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) { num += (a[i] - c[i]) * (double) (a[i] - c[i]); den += (double) a[i] * a[i]; }
        std::printf("bf16 %d T %d: W4A16 prototype %.3f ms (%.1f TOPS), rel L2 vs tp_moe int8 %.2e\n", type, T, tb, ops / tb / 1e9,
                    std::sqrt(num / (den + 1e-30)));
        CK(hipFree(xb)); CK(hipFree(db));
    }
    if (std::getenv("TP_BENCH_GU") && talus::prefill::moe_gu_supported(type, N, K)) {
        // fused gate/up + SwiGLU (gate = w, up = a second random expert set) against two tp_moe launches + SwiGLU
        void* wu;
        CK(hipMalloc(&wu, hw.size()));
        for (auto& b : hw) b = (uint8_t) (rng() & 0xff);
        if (bb)
            for (size_t b = 0; b < hw.size() / bb; ++b) {
                __half dd = __float2half((rng() & 1 ? 1.f : -1.f) * ud(rng));
                if (type == 29) {
                    uint16_t u; std::memcpy(&u, &dd, 2);
                    uint16_t* sc = (uint16_t*) &hw[b * bb + 48];
                    for (int j = 0; j < 4; ++j) sc[j] = (uint16_t) ((sc[j] & 0x0fff) | (((u >> (4 * j)) & 0xf) << 12));
                } else std::memcpy(&hw[b * bb], &dd, 2);
            }
        CK(hipMemcpy(wu, hw.data(), hw.size(), hipMemcpyHostToDevice));
        const float lim = std::getenv("TP_BENCH_GU_LIMIT") ? std::atof(std::getenv("TP_BENCH_GU_LIMIT")) : 0.f;
        float *g, *u, *h, *h2;
        CK(hipMalloc(&g, (size_t) R * N * 4)); CK(hipMalloc(&u, (size_t) R * N * 4));
        CK(hipMalloc(&h, (size_t) R * N * 4)); CK(hipMalloc(&h2, (size_t) R * N * 4));
        talus::prefill::MoeProduct pg = mp, pu = mp, pf = mp;
        pg.dst = g; pu.w = wu; pu.dst = u;
        pf.w_up = wu; pf.dst = h2; pf.swiglu_limit = lim;
        auto sep = [&] {
            talus::prefill::moe_gemm(pg, s);
            talus::prefill::moe_gemm(pu, s);
            const int64_t n = (int64_t) R * N;
            k_bench_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(g, u, h, n, lim);
        };
        const float ts = time_ms(s, 5, sep), tf = time_ms(s, 5, [&] { talus::prefill::moe_gemm(pf, s); });
        sep();
        talus::prefill::moe_gemm(pf, s);
        std::vector<float> a((size_t) R * N), c((size_t) R * N);
        CK(hipMemcpy(a.data(), h, a.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(c.data(), h2, c.size() * 4, hipMemcpyDeviceToHost));
        size_t nd2 = 0;
        for (size_t i = 0; i < a.size(); ++i) nd2 += std::memcmp(&a[i], &c[i], 4) != 0;
        std::printf("gu %d T %d: gate+up+swiglu separate %.3f ms, fused %.3f ms (x%.2f, %.1f TOPS) %zu differ %s\n", type, T, ts, tf,
                    ts / tf, 2 * ops / tf / 1e9, nd2, nd2 ? "DIFF" : "bitwise");
        if (std::getenv("TP_BENCH_W16")) {   // fused gate/up on the fp16 kernels against the int8 fused
            talus::prefill::MoeProduct pw = pf;
            pw.dst = h;
            pw.max_rows = T;
            if (talus::prefill::moe_gemm_w16(pw, s, true)) {
                const float tw = time_ms(s, 10, [&] { talus::prefill::moe_gemm_w16(pw, s, true); });
                talus::prefill::moe_gemm_w16(pw, s, true);
                CK(hipMemcpy(a.data(), h, a.size() * 4, hipMemcpyDeviceToHost));
                std::printf("w16 gu %d T %d: int8 fused %.3f ms  fp16 %.3f ms (%.1f TOPS, x%.2f)\n", type, T, tf, tw, 2 * ops / tw / 1e9, tf / tw);
                w16_cmp("w16 gu", c, a, N);
            } else {
                std::printf("w16 gu %d: not covered\n", type);
            }
        }
        CK(hipFree(wu)); CK(hipFree(g)); CK(hipFree(u)); CK(hipFree(h)); CK(hipFree(h2));
    }
    std::printf("moe type %2d N %5d K %5d E %3d top %2d T %5d: rows %d (mean %.1f max %d)  MMQ grouped %7.3f ms (%5.1f TOPS)  "
                "dense-same-rows %7.3f ms (%5.1f TOPS)  tp_moe %7.3f ms (%5.1f TOPS, x%.2f) %zu differ %s  served(max=T) %7.3f ms (%5.1f TOPS)\n",
                type, N, K, E, topk, T, R,
                (double) R / E, mx, t, ops / t / 1e9, t1, ops / t1 / 1e9, t2, t2 > 0 ? ops / t2 / 1e9 : 0.0, t2 > 0 ? t / t2 : 0.0,
                ndiff, t2 < 0 ? "n/a" : ndiff ? "DIFF" : "bitwise", t3, t3 > 0 ? ops / t3 / 1e9 : 0.0);
    CK(hipFree(d2));
    CK(hipFree(w)); CK(hipFree(x)); CK(hipFree(xq)); CK(hipFree(d)); CK(hipFree(bounds)); CK(hipFree(ids)); CK(hipFree(b1));
    return 0;
}

int bench_w4(int argc, char** argv) {
    namespace MMQ = strata::prefill::mmq;
    const int T = argc > 0 ? std::atoi(argv[0]) : 512;
    const int shapes[][2] = {{17408, 5120}, {5120, 17408}, {10240, 5120}, {6144, 5120}, {5120, 6144}, {12288, 5120}, {1024, 5120}};
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    MMQ::Context ctx;
    int fails = 0;
    double t_ref_all = 0, t_new_all = 0;
    for (int si = 0; si < 7; ++si) {
        const int N = shapes[si][0], K = shapes[si][1], G = K / 256;
        const bool check = si == 0 || si == 1 || si == 6;   // the host model is slow: check three shapes
        std::vector<int8_t> sg(K);
        for (auto& v : sg) v = rng() & 1 ? 1 : -1;
        std::vector<float> hw((size_t) N * K), hx((size_t) T * K);
        for (auto& v : hw) v = nd(rng) * 0.02f;
        for (auto& v : hx) v = nd(rng);
        for (int t = 0; t < T; ++t) hx[(size_t) t * K + (t * 37) % K] *= 30.f;   // an outlier channel per token
        std::vector<int8_t> wq8;
        std::vector<float> wsc;
        host_quant_rows(hw.data(), N, K, sg.data(), wq8, wsc);
        // the sidecar layout
        std::vector<uint8_t> wq((size_t) N * K / 2);
        std::vector<float> wsl((size_t) (N / 16) * G * 16);
        const int order[16] = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
        for (int r = 0; r < N; ++r)
            for (int g = 0; g < G; ++g) {
                uint8_t* dst = &wq[(((size_t) (r / 16) * G + g) * 16 + r % 16) * 128];
                for (int j = 0; j < 128; ++j) {
                    const int lo = wq8[(size_t) r * K + g * 256 + 2 * j] & 0xF, hi = wq8[(size_t) r * K + g * 256 + 2 * j + 1] & 0xF;
                    dst[j] = (uint8_t) (lo | (hi << 4));
                }
            }
        for (int r16 = 0; r16 < N / 16; ++r16)
            for (int g = 0; g < G; ++g)
                for (int j = 0; j < 16; ++j) wsl[((size_t) r16 * G + g) * 16 + j] = wsc[(size_t) (r16 * 16 + order[j]) * G + g];
        int8_t* dsg;
        uint8_t *dwq, *dxq;
        float *dws, *dx, *dxs, *dy;
        CK(hipMalloc(&dsg, K));
        CK(hipMalloc(&dwq, wq.size()));
        CK(hipMalloc(&dws, wsl.size() * 4));
        CK(hipMalloc(&dx, hx.size() * 4));
        CK(hipMalloc(&dxq, (size_t) T * K / 2));
        CK(hipMalloc(&dxs, (size_t) T * G * 4));
        CK(hipMalloc(&dy, (size_t) T * N * 4));
        CK(hipMemcpy(dsg, sg.data(), K, hipMemcpyHostToDevice));
        CK(hipMemcpy(dwq, wq.data(), wq.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(dws, wsl.data(), wsl.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
        talus::prefill::W4Mat m;
        m.q = dwq; m.s = dws; m.n = N; m.k = K;
        const float t_pack = time_ms(s, 5, [&] { talus::prefill::w4_pack(dx, T, K, K, dsg, dxq, dxs, s); });
        const float t_new = time_ms(s, 5, [&] { talus::prefill::w4_gemm(m, dxq, dxs, T, dy, N, s); });
        // MMQ (IQ4_XS, random blocks) at the same shape for the time
        float t_ref = 0.f;
        {
            const size_t wb = MMQ::matrix_bytes(23, N, K);
            std::vector<uint8_t> hb(wb + 4096, 0);
            for (size_t i = 0; i < wb; ++i) hb[i] = (uint8_t) (rng() & 0xff);
            for (size_t b = 0; b < wb / 136; ++b) { __half d = __float2half(ud(rng)); std::memcpy(&hb[b * 136], &d, 2); }
            void *w, *xq; float* d; int32_t *bounds, *ids;
            CK(hipMalloc(&w, hb.size())); CK(hipMalloc(&xq, MMQ::q8_bytes(T, K))); CK(hipMalloc(&d, (size_t) T * N * 4));
            CK(hipMalloc(&bounds, 8)); CK(hipMalloc(&ids, (size_t) T * 4));
            CK(hipMemcpy(w, hb.data(), hb.size(), hipMemcpyHostToDevice));
            const int32_t b2[2] = {0, T};
            CK(hipMemcpy(bounds, b2, 8, hipMemcpyHostToDevice));
            MMQ::iota(ids, T, s);
            MMQ::quantize(dx, nullptr, xq, 23, K, K, T, s);
            MMQ::Product p;
            p.w = w; p.type = 23; p.w_rows = N; p.w_cols = K; p.expert_bytes = wb; p.n = 1; p.xq = xq;
            p.bounds = bounds; p.ids = ids; p.total_rows = T; p.max_rows = T; p.dst = d; p.ld_dst = N;
            t_ref = time_ms(s, 5, [&] { ctx.run(p, s); });
            CK(hipFree(w)); CK(hipFree(xq)); CK(hipFree(d)); CK(hipFree(bounds)); CK(hipFree(ids));
        }
        t_ref_all += t_ref;
        t_new_all += t_new;
        const double ops = 2.0 * T * N * K;
        std::printf("w4 N %5d K %5d T %d: MMQ(IQ4_XS) %7.3f ms (%5.1f TOPS)  w4_gemm %7.3f ms (%5.1f TOPS, x%.2f)  pack %.3f ms\n",
                    N, K, T, t_ref, ops / t_ref / 1e9, t_new, ops / t_new / 1e9, t_ref / t_new, t_pack);
        if (check) {
            std::vector<uint8_t> gxq((size_t) T * K / 2);
            std::vector<float> gxs((size_t) T * G), y((size_t) T * N);
            CK(hipMemcpy(gxq.data(), dxq, gxq.size(), hipMemcpyDeviceToHost));
            CK(hipMemcpy(gxs.data(), dxs, gxs.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
            std::vector<int8_t> hq8;
            std::vector<float> hsc;
            host_quant_rows(hx.data(), T, K, sg.data(), hq8, hsc);
            size_t qmis = 0;
            for (size_t i = 0; i < (size_t) T * K; ++i) {
                const int8_t gq = (int8_t) (((gxq[i / 2] >> (4 * (i & 1))) & 0xF) << 4) >> 4;
                qmis += gq != hq8[i];
            }
            double smax = 0;
            for (size_t i = 0; i < gxs.size(); ++i) smax = std::max(smax, std::fabs((double) gxs[i] - hsc[i]) / std::max(1e-30, (double) hsc[i]));
            // the GEMM against the host model on the GPU's own packed activations; and W4A4 against fp32 W x
            double e_sim = 0, n_sim = 0, e_true = 0, n_true = 0;
            for (int t = 0; t < T; t += 7)
                for (int n = 0; n < N; n += 3) {
                    double acc = 0, ref = 0;
                    for (int g = 0; g < G; ++g) {
                        long dot = 0;
                        for (int e = 0; e < 256; ++e) {
                            const size_t ix = (size_t) t * K + g * 256 + e;
                            const int8_t gq = (int8_t) (((gxq[ix / 2] >> (4 * (ix & 1))) & 0xF) << 4) >> 4;
                            dot += (long) gq * wq8[(size_t) n * K + g * 256 + e];
                        }
                        acc += (double) dot * wsc[(size_t) n * G + g] * gxs[(size_t) t * G + g];
                    }
                    for (int c = 0; c < K; ++c) ref += (double) hw[(size_t) n * K + c] * hx[(size_t) t * K + c];
                    const double yv = y[(size_t) t * N + n];
                    e_sim += (yv - acc) * (yv - acc); n_sim += acc * acc;
                    e_true += (yv - ref) * (yv - ref); n_true += ref * ref;
                }
            const double rs = std::sqrt(e_sim / std::max(1e-30, n_sim)), rt = std::sqrt(e_true / std::max(1e-30, n_true));
            const bool ok = rs < 1e-5 && qmis < (size_t) T * K / 10000 && smax < 1e-5;
            fails += !ok;
            std::printf("w4 N %5d K %5d: pack vs host %zu of %zu int4 differ, scales max rel %.2g; GEMM vs host model rel rms %.2g; "
                        "W4A4 vs fp32 W x rel rms %.4f  %s\n", N, K, qmis, (size_t) T * K, smax, rs, rt, ok ? "ok" : "FAIL");
        }
        CK(hipFree(dsg)); CK(hipFree(dwq)); CK(hipFree(dws)); CK(hipFree(dx)); CK(hipFree(dxq)); CK(hipFree(dxs)); CK(hipFree(dy));
    }
    std::printf("w4: MMQ(IQ4_XS) %.2f ms, w4_gemm %.2f ms over all shapes (x%.2f); %d failures\n", t_ref_all, t_new_all,
                t_ref_all / std::max(1e-9, t_new_all), fails);
    return fails ? 1 : 0;
}

__device__ __forceinline__ float bench_silu(float v) { return v / (1.0f + expf(-v)); }   // = q36_engine's
__global__ void bench_swiglu(const float* g, const float* u, float* h, int64_t n) {   // = q36_engine's k_swiglu
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = bench_silu(g[i]) * u[i];
}

int bench_fuse(int argc, char** argv) {
    namespace MMQ = strata::prefill::mmq;
    const int T = argc > 0 ? std::atoi(argv[0]) : 512, K = 17408;
    hipStream_t s;
    CK(hipStreamCreate(&s));
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hg((size_t) T * K), hu((size_t) T * K);
    for (auto& v : hg) v = nd(rng) * 2.f;
    for (auto& v : hu) v = nd(rng);
    float *g, *u, *h;
    void *qa, *qb;
    const size_t qn = MMQ::q8_bytes(T, K);
    CK(hipMalloc(&g, hg.size() * 4)); CK(hipMalloc(&u, hu.size() * 4)); CK(hipMalloc(&h, hg.size() * 4));
    CK(hipMalloc(&qa, qn)); CK(hipMalloc(&qb, qn));
    CK(hipMemcpy(g, hg.data(), hg.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(u, hu.data(), hu.size() * 4, hipMemcpyHostToDevice));
    int fails = 0;
    for (int type : {23, 12, 14, 10, 11}) {   // IQ4_XS (D4), Q4_K (DS4), Q6_K, Q2_K, Q3_K
        CK(hipMemset(qa, 0, qn)); CK(hipMemset(qb, 0, qn));
        const int64_t n = (int64_t) T * K;
        const float t_ref = time_ms(s, 5, [&] {
            bench_swiglu<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(g, u, h, n);
            MMQ::quantize(h, nullptr, qa, type, K, K, T, s);
        });
        const float t_new = time_ms(s, 5, [&] { talus::prefill::swiglu_q8_mmq(g, u, qb, type, K, T, s); });
        std::vector<uint8_t> a(qn), b(qn);
        CK(hipMemcpy(a.data(), qa, qn, hipMemcpyDeviceToHost));
        CK(hipMemcpy(b.data(), qb, qn, hipMemcpyDeviceToHost));
        size_t nd2 = 0;
        for (size_t i = 0; i < qn; ++i) nd2 += a[i] != b[i];
        fails += nd2 != 0;
        std::printf("fuse type %2d (layout %d) T %d K %d: swiglu + quantize %.3f ms, fused %.3f ms (x%.2f); %zu of %zu bytes differ  %s\n",
                    type, MMQ::q8_layout(type), T, K, t_ref, t_new, t_ref / t_new, nd2, qn, nd2 ? "DIFF" : "bitwise");
    }
    std::printf("fuse: %d failures\n", fails);
    return fails ? 1 : 0;
}

}  // namespace

// talus-pf-bench lidxb [NC] [G] [NH] [REPS]: talus_ds_lidx_b with k_da_lidx_b vs k_da_lidx_t (talus_ds_lidx_t_force) on
// random q / K / w / mask, G tokens with n_kv NC - 16 g (prefill-like ragged rows); exit 1 unless every score is bitwise
// equal. Prints ms per launch for both.
int bench_lidxb(int argc, char** argv) {
    using namespace iq1s;
    const int NC = argc > 0 ? std::atoi(argv[0]) : 15360, G = argc > 1 ? std::atoi(argv[1]) : 64;
    const int NH = argc > 2 ? std::atoi(argv[2]) : 64, REPS = argc > 3 ? std::atoi(argv[3]) : 20;
    constexpr int ID = 128, KS = 512 + ID, NCMAX = 15360;
    if (NC < 1 || NC > NCMAX || G < 1 || G > 64 || (NH != 32 && NH != 64)) { std::printf("lidxb: args\n"); return 2; }
    const char* lp = std::getenv("TP_BENCH_TK_LIB") ? std::getenv("TP_BENCH_TK_LIB") : "libtalus_kernels.so";
    void* lib = dlopen(lp, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("lidxb: dlopen %s\n", dlerror()); return 1; }
    using BFn = int (*)(const float*, long long, const void*, int, const float*, long long, float, const void*, const int*,
                        float*, long long, int, const int*, int, void*);
    using FFn = void (*)(int);
    const BFn bf = (BFn) dlsym(lib, "talus_ds_lidx_b");
    const FFn force = (FFn) dlsym(lib, "talus_ds_lidx_t_force");
    if (!bf || !force) { std::printf("lidxb: symbols\n"); return 1; }
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) G * NH * ID), w((size_t) G * NH);
    for (auto& v : q) v = nd(rng);
    for (auto& v : w) v = nd(rng);
    std::vector<__half> K((size_t) NC * KS), M(2 * NCMAX);
    for (auto& v : K) v = __float2half(0.5f * nd(rng));
    for (size_t i = 0; i < M.size(); ++i) M[i] = __float2half(i % 7 == 3 ? -INFINITY : 0.0f);
    std::vector<int> nkv(G), moff(G);
    for (int g = 0; g < G; ++g) { nkv[g] = std::max(1, NC - 16 * g); moff[g] = NCMAX - nkv[g]; }
    const float* dq = up(q);
    const float* dw = up(w);
    const __half* dK = up(K);
    const __half* dM = up(M);
    float* d0; float* d1;
    CK(hipMalloc(&d0, (size_t) G * NCMAX * 4));
    CK(hipMalloc(&d1, (size_t) G * NCMAX * 4));
    CK(hipMemset(d0, 0, (size_t) G * NCMAX * 4));
    CK(hipMemset(d1, 0, (size_t) G * NCMAX * 4));
    hipStream_t s;
    CK(hipStreamCreate(&s));
    const float wscale = 1.0f / sqrtf(float(ID * NH));
    auto run = [&](float* d) {
        return bf(dq, NH * ID, dK + 512, KS, dw, NH, wscale, dM, moff.data(), d, NCMAX, NH, nkv.data(), G, s);
    };
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float ms[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
        force(k);
        float* d = k ? d1 : d0;
        if (run(d)) { std::printf("lidxb: launch %d failed\n", k); return 1; }
        CK(hipStreamSynchronize(s));
        CK(hipEventRecord(e0, s));
        for (int r = 0; r < REPS; ++r) run(d);
        CK(hipEventRecord(e1, s));
        CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms[k], e0, e1));
        ms[k] /= REPS;
    }
    std::vector<uint32_t> h0((size_t) G * NCMAX), h1(h0.size());
    CK(hipMemcpy(h0.data(), d0, h0.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), d1, h1.size() * 4, hipMemcpyDeviceToHost));
    long long diff = 0, n = 0;
    for (int g = 0; g < G; ++g)
        for (int i = 0; i < nkv[g]; ++i, ++n) diff += h0[(size_t) g * NCMAX + i] != h1[(size_t) g * NCMAX + i];
    std::printf("lidxb: NC %d G %d NH %d: wave %.3f ms, thread %.3f ms (x%.2f); %lld of %lld scores differ: %s\n", NC, G, NH,
                ms[0], ms[1], ms[0] / ms[1], diff, n, diff ? "DIFF" : "BITWISE");
    return diff ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: talus-pf-bench fa [T] [depth ...]\n");
        return 2;
    }
    const std::string m = argv[1];
    if (m == "fa") return bench_fa(argc - 2, argv + 2);
    if (m == "i8") return bench_i8(argc - 2, argv + 2);
    if (m == "i8m") return bench_i8m(argc - 2, argv + 2);
    if (m == "i8one") return bench_i8one(argc - 2, argv + 2);
    if (m == "w4") return bench_w4(argc - 2, argv + 2);
    if (m == "fuse") return bench_fuse(argc - 2, argv + 2);
    if (m == "moe") return bench_moe(argc - 2, argv + 2);
    if (m == "moe1m") return bench_moe1m(argc - 2, argv + 2);
    if (m == "dsrouter") return bench_dsrouter(argc - 2, argv + 2);
    if (m == "dsmoe") return bench_dsmoe(argc - 2, argv + 2);
    if (m == "dsdense") return bench_dsdense(argc - 2, argv + 2);
    if (m == "dsengram") return bench_dsengram(argc - 2, argv + 2);
    if (m == "dsattn") return bench_dsattn(argc - 2, argv + 2);
    if (m == "dsattnc") return bench_dsattnc(argc - 2, argv + 2);
    if (m == "dsidx") return bench_dsidx(argc - 2, argv + 2);
    if (m == "lidxb") return bench_lidxb(argc - 2, argv + 2);
    if (m == "iq1s" && argc > 2 && std::string(argv[2]) == "parity") return bench_iq1s_parity(argc - 3, argv + 3);
    if (m == "iq1s" && argc > 2 && std::string(argv[2]) == "speed") return bench_iq1s_speed(argc - 3, argv + 3);
    if (m == "iq1s" && argc > 2 && std::string(argv[2]) == "gu") return bench_iq1s_gu(argc - 3, argv + 3);
    if (m == "w16") return bench_w16(argc - 2, argv + 2);
    if (m == "hcd") return bench_hcd(argc - 2, argv + 2);
    if (m == "q8g") return bench_qxg(8, argc - 2, argv + 2);
    if (m == "q6g") return bench_qxg(14, argc - 2, argv + 2);
    if (m == "hcf") return bench_hcf(argc - 2, argv + 2);
    std::fprintf(stderr, "talus-pf-bench: unknown mode %s\n", m.c_str());
    return 2;
}
