// src/kernels/qfuse_check.cpp - q4-vfuse: the fused norm / gate q8_1 producers (STRATA_MTP_QFUSE) against the separate
// launches, bit for bit (float output and q8_1 image), on random finite inputs incl. an all-zero block and a large one.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

template <class T> static T* up(const std::vector<T>& h) {
    T* d = nullptr; cudaMalloc((void**) &d, h.size() * sizeof(T)); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
static std::vector<uint8_t> down(const void* d, size_t n) {
    std::vector<uint8_t> h(n); cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost); return h;
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s; cudaStreamCreate(&s);
    int bad = 0;
    // norm: (n_cols, n_rows) as the drafter uses them (2048 x T, 4*2048 x T) plus 256-thread widths
    const int shapes[][2] = {{2048, 1}, {2048, 4}, {8192, 1}, {8192, 2}, {512, 3}, {256, 8}, {2560, 2}, {10240, 1}};
    for (auto& sh : shapes) {
        const int n = sh[0], r = sh[1];
        for (int rep = 0; rep < 4; ++rep) {
            std::vector<float> x((size_t) n * r), g(n);
            for (auto& v : x) v = nd(rng) * (rep == 3 ? 300.f : 1.f);
            for (auto& v : g) v = 1.f + 0.1f * nd(rng);
            if (rep == 1) for (int i = 0; i < 32; ++i) x[i] = 0.f;   // an all-zero block (row 0)
            float *dx = up(x), *dg = up(g), *o1, *o2;
            cudaMalloc((void**) &o1, x.size() * 4); cudaMalloc((void**) &o2, x.size() * 4);
            const size_t qb = K::native_q8_1_bytes(n, r);
            void *q1, *q2; cudaMalloc(&q1, qb); cudaMalloc(&q2, qb); cudaMemset(q1, 0, qb); cudaMemset(q2, 0, qb);
            K::native_qsa_rms_norm_weighted(dx, dg, o1, n, r, 1e-6f, s);
            K::native_quantize_q8_1(o1, q1, n, r, s);
            K::native_qsa_rms_norm_weighted_q8_1(dx, dg, o2, q2, n, r, 1e-6f, s);
            cudaStreamSynchronize(s);
            const bool fo = down(o1, x.size() * 4) == down(o2, x.size() * 4), fq = down(q1, qb) == down(q2, qb);
            if (!fo || !fq) ++bad;
            std::printf("norm %5d x %d rep %d: out %s q8_1 %s\n", n, r, rep, fo ? "same" : "DIFF", fq ? "same" : "DIFF");
            cudaFree(dx); cudaFree(dg); cudaFree(o1); cudaFree(o2); cudaFree(q1); cudaFree(q2);
        }
    }
    // gate: attn [hd, nh], q_full [2 hd, nh]
    const int gshapes[][2] = {{256, 16}, {256, 64}, {128, 32}, {256, 48}};
    for (auto& sh : gshapes) {
        const int hd = sh[0], nh = sh[1];
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<float> a((size_t) hd * nh), q((size_t) 2 * hd * nh);
            for (auto& v : a) v = nd(rng) * (rep == 2 ? 500.f : 1.f);
            for (auto& v : q) v = 3.f * nd(rng);
            if (rep == 1) for (int i = 0; i < 32; ++i) a[i] = 0.f;
            float *da = up(a), *dq = up(q), *o1, *o2;
            cudaMalloc((void**) &o1, a.size() * 4); cudaMalloc((void**) &o2, a.size() * 4);
            const size_t qb = K::native_q8_1_bytes(hd * nh, 1);
            void *q1, *q2; cudaMalloc(&q1, qb); cudaMalloc(&q2, qb); cudaMemset(q1, 0, qb); cudaMemset(q2, 0, qb);
            K::native_qsa_gate_apply(da, dq, o1, nh, hd, s);
            K::native_quantize_q8_1(o1, q1, hd * nh, 1, s);
            K::native_qsa_gate_apply_q8_1(da, dq, o2, q2, nh, hd, s);
            cudaStreamSynchronize(s);
            const bool fo = down(o1, a.size() * 4) == down(o2, a.size() * 4), fq = down(q1, qb) == down(q2, qb);
            if (!fo || !fq) ++bad;
            std::printf("gate %d x %d rep %d: out %s q8_1 %s\n", hd, nh, rep, fo ? "same" : "DIFF", fq ? "same" : "DIFF");
            cudaFree(da); cudaFree(dq); cudaFree(o1); cudaFree(o2); cudaFree(q1); cudaFree(q2);
        }
    }
    std::printf("qfuse_check: %s (%d mismatching cases)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
