// src/kernels/hc_bench.cpp (v3: + the STRATA_HC_TOUCH arms B / C and their bitwise check) - q4-vfuse: isolated cost of the verify hyper-connection read (fused_gr_read_multi, Q8_0
// down/up as STRATA_HC_Q8=1, bf16 inject, the pending write folded: apply) at the Qwen4-35B shape (n_embd 2048, hc 4,
// hc_lr 256). Bench only: the kernels are the engine's own.
//
// v2 (lead 2026-12-05 ~23:50Z): per-read samples with spread.
//   * every timed read has its own event pair (recorded around it in the stream, read back after the round: no host
//     sync between reads, so the GPU never idles and its clock does not drop between samples);
//   * a 3 s busy spin of warm reads first (clock ramp), and each round starts with 50 untimed reads (first touch);
//   * arms per T: cold (layer l = i mod 40: 40 distinct weight sets, 179 MB walked between two uses of a set - far past
//     the 32 MB last-level cache, so every read is a DRAM read), warm (one set), and the B split: down / up / both
//     touched by a GPU gather of that layer's matrix just before its read (the gather is not timed);
//   * ROUNDS rounds, the arms interleaved inside each round; N samples per arm per round;
//   * per cell: samples, min / median / p90 / mean us, plus the old back-to-back mean (hcb1-s's method) for comparison.
// Env: HCB_NO_QFUSE=1 the read without the consumer's q8_1 image (gr_up_q8_fast instead of verify's gr_up_q8_q32);
// HCB_T="1 2 3 4 5" the T list; HCB_N / HCB_ROUNDS the sample counts (default 600 x 5 = 3000 per cell).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace K = strata::kernels;

int main() {
    const int N = 2048, HC = 4, LR = 256, L = 40, TMAX = 8;
    const int NS = std::getenv("HCB_N") ? std::atoi(std::getenv("HCB_N")) : 600;
    const int ROUNDS = std::getenv("HCB_ROUNDS") ? std::atoi(std::getenv("HCB_ROUNDS")) : 5;
    std::vector<int> Ts;
    { std::istringstream is(std::getenv("HCB_T") ? std::getenv("HCB_T") : "1 2 3 4 5"); int v; while (is >> v) Ts.push_back(v); }
    std::mt19937 rng(5); std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s; cudaStreamCreate(&s);
    const int64_t nd_ = (int64_t) LR * HC * N, nu_ = (int64_t) HC * N * LR, ni_ = (int64_t) HC * HC * N;
    std::vector<uint16_t> hb((size_t) std::max(nd_, nu_)); for (auto& v : hb) v = (uint16_t) (0x3c00 + (rng() % 0x0800) - 0x400);
    uint16_t* bf; cudaMalloc((void**) &bf, hb.size() * 2); cudaMemcpy(bf, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
    std::vector<uint8_t*> qd(L), qu(L); std::vector<uint16_t*> wi(L); std::vector<float*> wn(L);
    std::vector<float> hn((size_t) HC * N, 1.0f);
    for (int l = 0; l < L; ++l) {
        cudaMalloc((void**) &qd[l], nd_ / 32 * 34); cudaMalloc((void**) &qu[l], nu_ / 32 * 34);
        K::fused_gr_quantize_q8_0(bf, qd[l], nd_ / 32, s); K::fused_gr_quantize_q8_0(bf, qu[l], nu_ / 32, s);
        cudaMalloc((void**) &wi[l], ni_ * 2); cudaMemcpy(wi[l], hb.data(), ni_ * 2, cudaMemcpyHostToDevice);
        cudaMalloc((void**) &wn[l], hn.size() * 4); cudaMemcpy(wn[l], hn.data(), hn.size() * 4, cudaMemcpyHostToDevice);
    }
    cudaStreamSynchronize(s);
    std::vector<float> hR((size_t) TMAX * HC * N); for (auto& v : hR) v = nd(rng);
    float *R, *bo, *inj, *lo, *rs, *io, *mx, *xn;
    cudaMalloc((void**) &R, hR.size() * 4); cudaMemcpy(R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc((void**) &bo, (size_t) TMAX * N * 4); cudaMemset(bo, 0, (size_t) TMAX * N * 4);
    cudaMalloc((void**) &inj, (size_t) TMAX * HC * 4); cudaMemset(inj, 0, (size_t) TMAX * HC * 4);
    cudaMalloc((void**) &lo, (size_t) TMAX * LR * 4); cudaMalloc((void**) &rs, (size_t) TMAX * HC * 4);
    cudaMalloc((void**) &io, (size_t) TMAX * HC * 4); cudaMalloc((void**) &mx, (size_t) TMAX * N * 4);
    cudaMalloc((void**) &xn, (size_t) TMAX * HC * N * 4);
    const bool qf = std::getenv("HCB_NO_QFUSE") == nullptr;
    uint8_t* q8m; cudaMalloc((void**) &q8m, (size_t) TMAX * (N / 32) * 36);
    unsigned* qcnt; cudaMalloc((void**) &qcnt, (N / 32) * 4); cudaMemset(qcnt, 0, (N / 32) * 4);
    const int64_t nrows = std::max(nd_, nu_) / 32 * 34 / 272;   // gather_rows: 272-byte rows (one Q8_0 row of hc_lr)
    std::vector<int32_t> hid((size_t) nrows); for (int64_t i = 0; i < nrows; ++i) hid[(size_t) i] = (int32_t) i;
    int32_t* gid; cudaMalloc((void**) &gid, nrows * 4); cudaMemcpy(gid, hid.data(), nrows * 4, cudaMemcpyHostToDevice);
    uint8_t* scr; cudaMalloc((void**) &scr, (size_t) nrows * 272);
    std::printf("hc_bench v2: q8_mixed (QFUSE up kernel) %s; %d samples x %d rounds per cell; cold = 40 weight sets (%.0f MB walked between reuses)\n",
                qf ? "on" : "off", NS, ROUNDS, 40.0 * (nd_ / 32 * 34 + nu_ / 32 * 34 + ni_ * 2) / 1e6);

    // v3: a router-shaped bf16 matrix per layer (256 x 2048, 1 MB) read by a GEMV after the HC read (C's consumer)
    std::vector<uint16_t*> rt(L);
    for (int l = 0; l < L; ++l) { cudaMalloc((void**) &rt[l], (size_t) 256 * N * 2); cudaMemcpy(rt[l], hb.data(), (size_t) 256 * N * 2, cudaMemcpyHostToDevice); }
    float* ry; cudaMalloc((void**) &ry, (size_t) TMAX * 256 * 4);
    int touch_b = 0, touch_c = 0;   // STRATA_HC_TOUCH arms: B = down touches this layer's up; C = up touches this layer's router
    auto run = [&](int T, int l) {
        K::FusedGrArgs fa[K::kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            fa[t].R = R + (size_t) t * HC * N; fa[t].R_out = R + (size_t) t * HC * N; fa[t].apply = true;
            fa[t].bo_prev = bo + (size_t) t * N; fa[t].inj_prev = inj + t * HC;
            fa[t].w_norm = wn[l]; fa[t].w_down = bf; fa[t].w_up = bf; fa[t].w_inject = wi[l];
            fa[t].q8_down = qd[l]; fa[t].q8_up = qu[l];
            fa[t].eps = 1e-6f; fa[t].lo = lo + t * LR; fa[t].rs = rs + t * HC; fa[t].inject_out = io + t * HC;
            fa[t].mixed = mx + (size_t) t * N;
            if (qf) { fa[t].q8_mixed = q8m + (size_t) t * (N / 32) * 36; fa[t].q8_cnt = qcnt; }
        }
        if (touch_b) { fa[0].touch_down = qu[l]; fa[0].touch_down_bytes = nu_ / 32 * 34; }
        if (touch_c) { fa[0].touch_up = rt[l]; fa[0].touch_up_bytes = (int64_t) 256 * N * 2; }
        K::fused_gr_read_multi(fa, T, xn, s);
    };
    // clock ramp: 3 s of warm reads
    {
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3)) {
            for (int i = 0; i < 200; ++i) run(4, i % L);
            cudaStreamSynchronize(s);
        }
    }
    std::vector<cudaEvent_t> ev(2 * (size_t) NS);
    for (auto& e : ev) cudaEventCreate(&e);
    // v3 arms: 0 cold, 1 warm, 2 B (down touches up), then read + router GEMV: 3 cold, 4 C (up touches the router), 5 B + C
    const char* names[] = {"cold", "warm", "B touch", "cold+gemv", "C touch+gemv", "B+C+gemv"};
    constexpr int NA = 6;
    auto round = [&](int T, int arm, std::vector<double>& out) {
        touch_b = arm == 2 || arm == 5; touch_c = arm == 4 || arm == 5;
        const bool gemv = arm >= 3;
        auto one = [&](int l) {
            run(T, l);
            if (gemv) K::bf16_gemv_fp32_mmvf_multi(mx, N, rt[l], ry, 256, N, 256, T, s);
        };
        for (int i = 0; i < 50; ++i) one(arm == 1 ? 0 : i % L);   // untimed lead-in
        for (int i = 0; i < NS; ++i) {
            const int l = arm == 1 ? 0 : i % L;
            cudaEventRecord(ev[2 * (size_t) i], s); one(l); cudaEventRecord(ev[2 * (size_t) i + 1], s);
        }
        touch_b = touch_c = 0;
        cudaStreamSynchronize(s);
        for (int i = 0; i < NS; ++i) {
            float ms = 0; cudaEventElapsedTime(&ms, ev[2 * (size_t) i], ev[2 * (size_t) i + 1]);
            out.push_back(ms * 1000.0);
        }
    };
    auto b2b = [&](int T, bool cold) {   // hcb1-s's method: one event pair around 300 back-to-back reads
        for (int i = 0; i < 20; ++i) run(T, cold ? i % L : 0);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a, s);
        for (int i = 0; i < 300; ++i) run(T, cold ? i % L : 0);
        cudaEventRecord(b, s); cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        return ms * 1000.0 / 300;
    };
    for (int T : Ts) {
        // bitwise: the touch arms leave every output as the plain read (R reset before each read: apply updates it)
        {
            long long bad = 0;
            std::vector<uint8_t> o1((size_t) T * N * 4 + (size_t) T * (N / 32) * 36 + (size_t) T * HC * 4 * 3 + (size_t) T * LR * 4), o2(o1.size());
            auto snap = [&](std::vector<uint8_t>& o) {
                size_t off = 0;
                cudaMemcpy(o.data() + off, mx, (size_t) T * N * 4, cudaMemcpyDeviceToHost); off += (size_t) T * N * 4;
                cudaMemcpy(o.data() + off, q8m, (size_t) T * (N / 32) * 36, cudaMemcpyDeviceToHost); off += (size_t) T * (N / 32) * 36;
                cudaMemcpy(o.data() + off, rs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); off += (size_t) T * HC * 4;
                cudaMemcpy(o.data() + off, io, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); off += (size_t) T * HC * 4;
                cudaMemcpy(o.data() + off, R, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); off += (size_t) T * HC * 4;
                cudaMemcpy(o.data() + off, lo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost);
            };
            for (int l = 0; l < 8; ++l)
                for (int tb = 0; tb < 2; ++tb)
                    for (int tc = 0; tc < 2; ++tc) {
                        if (!tb && !tc) continue;
                        cudaMemcpy(R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                        touch_b = touch_c = 0; run(T, l); cudaStreamSynchronize(s); snap(o1);
                        cudaMemcpy(R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
                        touch_b = tb; touch_c = tc; run(T, l); cudaStreamSynchronize(s); snap(o2);
                        touch_b = touch_c = 0;
                        for (size_t q = 0; q < o1.size(); ++q) bad += o1[q] != o2[q];
                    }
            cudaMemcpy(R, hR.data(), hR.size() * 4, cudaMemcpyHostToDevice);
            std::printf("T %d touch bitwise: %s (%lld differing bytes over 24 reads)\n", T, bad ? "FAIL" : "PASS", bad);
        }
        std::vector<std::vector<double>> v(NA);
        for (int r = 0; r < ROUNDS; ++r)
            for (int a = 0; a < NA; ++a) round(T, (a + r) % NA, v[(a + r) % NA]);   // the arm order rotates per round
        for (int a = 0; a < NA; ++a) {
            auto& x = v[a];
            std::sort(x.begin(), x.end());
            double mean = 0; for (double d : x) mean += d; mean /= x.size();
            std::printf("T %d %-10s n %5zu  min %6.2f  median %6.2f  p90 %6.2f  mean %6.2f us\n", T, names[a], x.size(),
                        x.front(), x[x.size() / 2], x[(size_t) (0.9 * (x.size() - 1))], mean);
        }
        std::printf("T %d back-to-back (hcb1-s method): cold %.2f warm %.2f us\n", T, b2b(T, true), b2b(T, false));
    }
    std::printf("hc_bench v2 done\n");
    return 0;
}
