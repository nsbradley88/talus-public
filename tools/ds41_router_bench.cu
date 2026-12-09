// Standalone check + timing of the tiled router logits (TALUS_DS_ROUTER_T) against the 8-token launch loop.
// Usage: ds41_router_bench [n_in=4096] [n_exp=256] [reps=5]; T in {8192, 8191, 140, 17}.
#include "kernels/cuda/ds41_moe.cu"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("hip %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

int main(int argc, char** argv) {
    const int n_in = argc > 1 ? atoi(argv[1]) : 4096, n_exp = argc > 2 ? atoi(argv[2]) : 256;
    const int reps = argc > 3 ? atoi(argv[3]) : 5, Tmax = 8192;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hw((size_t) n_exp * n_in), hx((size_t) Tmax * n_in), hb(n_exp, 0.f);
    for (auto& v : hw) v = nd(rng) * 0.02f;
    for (auto& v : hx) v = nd(rng);
    float *W, *x, *b, *l0, *l1, *wo;
    int32_t* ids;
    CK(hipMalloc(&W, hw.size() * 4)); CK(hipMalloc(&x, hx.size() * 4)); CK(hipMalloc(&b, n_exp * 4));
    CK(hipMalloc(&l0, (size_t) Tmax * n_exp * 4)); CK(hipMalloc(&l1, (size_t) Tmax * n_exp * 4));
    CK(hipMalloc(&wo, (size_t) Tmax * 6 * 4)); CK(hipMalloc(&ids, (size_t) Tmax * 6 * 4));
    CK(hipMemcpy(W, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(b, hb.data(), n_exp * 4, hipMemcpyHostToDevice));
    hipEvent_t a, z; CK(hipEventCreate(&a)); CK(hipEventCreate(&z));
    const int Ts[] = {8192, 8191, 140, 17};
    std::vector<float> r0((size_t) Tmax * n_exp), r1(r0.size());
    for (int T : Ts) {
        float best0 = 1e30f;
        for (int r = 0; r < reps; ++r) {
            CK(hipEventRecord(a, 0));
            if (talus_ds_router(W, b, x, n_in, n_exp, T, n_in, 6, 1.f, l0, ids, wo, 0)) { printf("router rc\n"); return 1; }
            CK(hipEventRecord(z, 0)); CK(hipEventSynchronize(z));
            float ms; CK(hipEventElapsedTime(&ms, a, z)); best0 = std::min(best0, ms);
        }
        CK(hipMemcpy(r0.data(), l0, (size_t) T * n_exp * 4, hipMemcpyDeviceToHost));
        printf("T %5d ref loop (+topk) %8.3f ms\n", T, best0);
        for (int v = 1; v <= 5; ++v) {
            CK(hipMemset(l1, 0xff, (size_t) Tmax * n_exp * 4));
            float best = 1e30f;
            for (int r = 0; r < reps; ++r) {
                CK(hipEventRecord(a, 0));
                if (!ds_router_tiled(v, W, x, l1, n_in, n_exp, n_in, T, 0)) { printf("v%d n/a\n", v); break; }
                CK(hipEventRecord(z, 0)); CK(hipEventSynchronize(z));
                float ms; CK(hipEventElapsedTime(&ms, a, z)); best = std::min(best, ms);
            }
            CK(hipGetLastError());
            CK(hipMemcpy(r1.data(), l1, (size_t) Tmax * n_exp * 4, hipMemcpyDeviceToHost));
            size_t diff = memcmp(r0.data(), r1.data(), (size_t) T * n_exp * 4) ? 1 : 0, tailw = 0;
            for (size_t i = (size_t) T * n_exp; i < r1.size(); ++i) { uint32_t u; memcpy(&u, &r1[i], 4); tailw += u != 0xffffffffu; }
            printf("T %5d v%d tiled logits %8.3f ms  bitwise %s  writes past T %zu\n", T, v, best, diff ? "DIFF" : "EQUAL", tailw);
        }
    }
    return 0;
}
