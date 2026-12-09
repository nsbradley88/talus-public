// tools/ds41_moe_f16_bench.cu - standalone timing of the ds41 FP16-WMMA routed IQ1_S GEMM (src/kernels/cuda/
// ds41_moe_f16.cu) at the real prompt shapes: 8192 tokens x top-6 of 384 experts, gate/up 2304 x 5120 (div 6) and down
// 5120 x 2304 (div 1). Times the template configurations and the ablations (no decode / no activation staging / no
// WMMA), checks each output against the base configuration (rel rms) and the base against a CPU dot product.
//
// Build (gfx1151): clang++ -x hip --offload-arch=gfx1151 -O3 -std=c++20 -I src tools/ds41_moe_f16_bench.cu -o bench
// Run: bench [skew 0|1] [reps]. The production entry (talus_ds_moe_f16 variant 1) picks gate/up FP16 rows 128/64 2x2
// and FP32 rows 256/32 4x2 from these runs.
//
// Copyright (c) 2026 nsbradley88
// SPDX-License-Identifier: MIT
#include "../src/kernels/cuda/ds41_moe_f16.cu"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x)                                                                         \
    do {                                                                              \
        hipError_t e_ = (x);                                                          \
        if (e_ != hipSuccess) {                                                       \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

namespace {

constexpr int kT = 8192, kTop = 6, kE = 384;

struct Prob {
    int n, k, div, xrows;
    std::vector<uint8_t> w;
    std::vector<float> x;
    void *dw, *dx, *dxh, *dxp, *dxhp;   // FP32 / FP16 rows at stride k and padded (k + 16 / k + 32)
    float *dd, *dref;
    size_t eb;
};

using Fn = int (*)(const void*, size_t, int, int, int, const void*, int64_t, int, const int32_t*, const int32_t*,
                   int64_t, float*, int64_t, hipStream_t);

struct Run {
    const char* name;
    Fn fn;
    int xh, pad;
};

float h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

}  // namespace

int main(int argc, char** argv) {
    const int skew = argc > 1 ? atoi(argv[1]) : 0, reps = argc > 2 ? atoi(argv[2]) : 10;
    std::mt19937_64 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);

    // routes: each token picks 6 distinct experts, uniform or log-normal expert popularity
    std::vector<double> pop(kE, 1.0);
    if (skew)
        for (auto& p : pop) p = std::exp(nd(rng));
    std::vector<std::vector<int>> per(kE);
    for (int t = 0; t < kT; ++t) {
        std::vector<double> p = pop;
        for (int s = 0; s < kTop; ++s) {
            std::discrete_distribution<int> dd(p.begin(), p.end());
            const int e = dd(rng);
            p[e] = 0;
            per[e].push_back(t * kTop + s);
        }
    }
    std::vector<int32_t> bounds(kE + 1, 0), ids;
    int64_t max_rows = 0;
    for (int e = 0; e < kE; ++e) {
        ids.insert(ids.end(), per[e].begin(), per[e].end());
        bounds[e + 1] = (int32_t) ids.size();
        max_rows = std::max<int64_t>(max_rows, (int64_t) per[e].size());
    }
    const int R = (int) ids.size();
    int tiles = 0;
    for (int e = 0; e < kE; ++e) tiles += ((int) per[e].size() + 63) / 64;
    printf("routes %d, max rows/expert %lld, 64-token tiles %d, fill %.1f %%\n", R, (long long) max_rows, tiles,
           100.0 * R / (64.0 * tiles));
    int32_t *dbounds, *dids;
    CK(hipMalloc(&dbounds, bounds.size() * 4));
    CK(hipMalloc(&dids, ids.size() * 4));
    CK(hipMemcpy(dbounds, bounds.data(), bounds.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));

    std::vector<uint32_t> grid(NGRID_IQ1S);
    CK(hipMemcpyFromSymbol(grid.data(), HIP_SYMBOL(iq1s_grid_gpu), grid.size() * 4));

    Prob probs[2] = {{2304, 5120, kTop, kT}, {5120, 2304, 1, kT * kTop}};
    const char* pname[2] = {"gate/up 2304x5120", "down 5120x2304"};
    for (int pi = 0; pi < 2; ++pi) {
        Prob& P = probs[pi];
        P.eb = (size_t) P.n * (P.k / QK_K) * kIq1sBytes;
        P.w.resize(P.eb * kE);
        for (size_t i = 0; i < P.w.size(); i += 8) {
            const uint64_t r = rng();
            memcpy(&P.w[i], &r, std::min<size_t>(8, P.w.size() - i));
        }
        for (size_t b = 0; b < P.w.size(); b += kIq1sBytes) {   // block scale d ~ 0.002..0.02
            const _Float16 d = (_Float16) (0.002f + 0.018f * (float) (rng() % 1000) / 1000.f);
            memcpy(&P.w[b], &d, 2);
        }
        P.x.resize((size_t) P.xrows * P.k);
        for (auto& v : P.x) v = nd(rng);
        std::vector<_Float16> xh(P.x.size());
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = (_Float16) P.x[i];
        CK(hipMalloc(&P.dw, P.w.size()));
        CK(hipMalloc(&P.dx, P.x.size() * 4));
        CK(hipMalloc(&P.dxh, xh.size() * 2));
        CK(hipMalloc(&P.dd, (size_t) R * P.n * 4));
        CK(hipMalloc(&P.dref, (size_t) R * P.n * 4));
        CK(hipMemcpy(P.dw, P.w.data(), P.w.size(), hipMemcpyHostToDevice));
        CK(hipMemcpy(P.dx, P.x.data(), P.x.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(P.dxh, xh.data(), xh.size() * 2, hipMemcpyHostToDevice));
        CK(hipMalloc(&P.dxp, (size_t) P.xrows * (P.k + 16) * 4));
        CK(hipMalloc(&P.dxhp, (size_t) P.xrows * (P.k + 32) * 2));
        CK(hipMemcpy2D(P.dxp, (size_t) (P.k + 16) * 4, P.x.data(), (size_t) P.k * 4, (size_t) P.k * 4, P.xrows,
                       hipMemcpyHostToDevice));
        CK(hipMemcpy2D(P.dxhp, (size_t) (P.k + 32) * 2, xh.data(), (size_t) P.k * 2, (size_t) P.k * 2, P.xrows,
                       hipMemcpyHostToDevice));
    }

    // name: BM/KS MWxNW dec x32|x16 [pad]
    const Run runs[] = {
        {"base 128/64 2x2 d0 x32", launch_iq1s<128, 64, 2, 2, 0, 0, 0>, 0, 0},
        {"128/64 2x2 d0 x32 pad", launch_iq1s<128, 64, 2, 2, 0, 0, 0>, 0, 1},
        {"128/64 2x2 d1 x16", launch_iq1s<128, 64, 2, 2, 1, 1, 0>, 1, 0},
        {"128/64 2x2 d1 x16 pad", launch_iq1s<128, 64, 2, 2, 1, 1, 0>, 1, 1},
        {"  abl no-decode", launch_iq1s<128, 64, 2, 2, 1, 1, 1>, 1, 1},
        {"  abl no-act", launch_iq1s<128, 64, 2, 2, 1, 1, 2>, 1, 1},
        {"  abl wmma-only", launch_iq1s<128, 64, 2, 2, 1, 1, 3>, 1, 1},
        {"128/32 2x2 d1 x16 pad", launch_iq1s<128, 32, 2, 2, 1, 1, 0>, 1, 1},
        {"256/32 2x2 d1 x16 pad", launch_iq1s<256, 32, 2, 2, 1, 1, 0>, 1, 1},
        {"256/32 4x2 d1 x16 pad", launch_iq1s<256, 32, 4, 2, 1, 1, 0>, 1, 1},
        {"256/32 2x4 d1 x16 pad", launch_iq1s<256, 32, 2, 4, 1, 1, 0>, 1, 1},
        {"  abl 4x2 wmma-only", launch_iq1s<256, 32, 4, 2, 1, 1, 3>, 1, 1},
        {"  abl 4x2 no-decode", launch_iq1s<256, 32, 4, 2, 1, 1, 1>, 1, 1},
        {"256/32 2x2 d0 x32 pad", launch_iq1s<256, 32, 2, 2, 0, 0, 0>, 0, 1},
        {"256/32 4x2 d1 x32 pad", launch_iq1s<256, 32, 4, 2, 1, 0, 0>, 0, 1},
    };
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    for (int pi = 0; pi < 2; ++pi) {
        Prob& P = probs[pi];
        const double flop = 2.0 * R * P.n * P.k;
        printf("== %s (%.3f TFLOP per call)\n", pname[pi], flop * 1e-12);
        std::vector<float> ref((size_t) R * P.n), out((size_t) R * P.n);
        for (size_t ri = 0; ri < sizeof(runs) / sizeof(runs[0]); ++ri) {
            const Run& r = runs[ri];
            float* dst = ri == 0 ? P.dref : P.dd;
            CK(hipMemset(dst, 0, (size_t) R * P.n * 4));
            auto go = [&] {
                const void* xp = r.xh ? (r.pad ? P.dxhp : P.dxh) : (r.pad ? P.dxp : P.dx);
                const int64_t ldx = P.k + (r.pad ? (r.xh ? 32 : 16) : 0);
                return r.fn(P.dw, P.eb, P.n, P.k, kE, xp, ldx, P.div, dbounds, dids, max_rows, dst,
                            P.n, nullptr);
            };
            if (go() != 0) {
                printf("%-24s launch failed\n", r.name);
                continue;
            }
            CK(hipDeviceSynchronize());
            go();
            CK(hipEventRecord(e0));
            for (int i = 0; i < reps; ++i) go();
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            float ms = 0;
            CK(hipEventElapsedTime(&ms, e0, e1));
            ms /= reps;
            if (ri == 0) {
                CK(hipMemcpy(ref.data(), P.dref, ref.size() * 4, hipMemcpyDeviceToHost));
                // CPU check of 64 random outputs
                double se = 0, sr = 0;
                for (int c = 0; c < 64; ++c) {
                    const int rr = (int) (rng() % R), row = (int) (rng() % P.n);
                    const int e = (int) (std::upper_bound(bounds.begin(), bounds.end(), rr) - bounds.begin()) - 1;
                    const int id = ids[rr];
                    const float* xr = &P.x[(size_t) (id / P.div) * P.k];
                    const uint8_t* wr = &P.w[e * P.eb + (size_t) row * (P.k / QK_K) * kIq1sBytes];
                    double acc = 0;
                    for (int b = 0; b < P.k / QK_K; ++b) {
                        const uint8_t* bl = wr + b * kIq1sBytes;
                        uint16_t d16;
                        memcpy(&d16, bl, 2);
                        for (int ib = 0; ib < 8; ++ib) {
                            uint16_t qh;
                            memcpy(&qh, bl + 34 + 2 * ib, 2);
                            const float dl = h2f(d16) * (float) (2 * ((qh >> 12) & 7) + 1);
                            const float delta = (qh & 0x8000) ? -1.f - IQ1S_DELTA : -1.f + IQ1S_DELTA;
                            for (int l = 0; l < 4; ++l) {
                                const uint32_t g = grid[bl[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
                                for (int j = 0; j < 8; ++j) {
                                    const int q = (g >> (8 * (j & 3) + 4 * (j >> 2))) & 0xf;
                                    acc += (double) dl * (q + delta) * xr[b * QK_K + ib * 32 + l * 8 + j];
                                }
                            }
                        }
                    }
                    const double gv = ref[(size_t) id * P.n + row];
                    se += (gv - acc) * (gv - acc);
                    sr += acc * acc;
                }
                printf("%-24s %8.3f ms %6.2f TFLOP/s  cpu rel rms %.2e\n", r.name, ms, flop / ms * 1e-9,
                       std::sqrt(se / sr));
            } else {
                CK(hipMemcpy(out.data(), P.dd, out.size() * 4, hipMemcpyDeviceToHost));
                double se = 0, sr = 0;
                for (size_t i = 0; i < out.size(); ++i) {
                    se += (double) (out[i] - ref[i]) * (out[i] - ref[i]);
                    sr += (double) ref[i] * ref[i];
                }
                printf("%-24s %8.3f ms %6.2f TFLOP/s  vs base rel rms %.2e\n", r.name, ms, flop / ms * 1e-9,
                       std::sqrt(se / sr));
            }
        }
    }
    printf("bench done\n");
    return 0;
}
