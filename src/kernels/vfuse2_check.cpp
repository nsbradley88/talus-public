// src/kernels/vfuse2_check.cpp - q4-vfuse2: each verify-window fusion (Qwen4-35B geometry) against the separate launches
// it replaces, bit for bit, on random inputs plus zero / constant / large / non-finite rows. Exit 0 only when every case
// is identical.
//   A1 STRATA_DF_PLE: native_gr_post_multi (strided) + native_ple_postops_batch_snap  vs  gr_write_multi + per token
//      ple_block_projected + ple_history_advance + snapshot copy (verify.cpp's two branches)
//   A2 STRATA_Q4_KVB: kv_append_steps  vs  kv_append_step per token (device pages incl. non-resident, host mirror)
//   F7 STRATA_Q4_FOLD: the commit's GDN replay moved into the next window (fold step / carry replay / flush) vs today
#include "strata/arch/qwen4exp_caps.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace K = strata::kernels;

static int g_bad = 0, g_cases = 0;
template <class T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    (void) cudaMalloc((void**) &d, h.size() * sizeof(T));
    (void) cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> static T* zeros(size_t n) {
    T* d = nullptr;
    (void) cudaMalloc((void**) &d, n * sizeof(T));
    (void) cudaMemset(d, 0, n * sizeof(T));
    return d;
}
static std::vector<uint8_t> down(const void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    (void) cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost);
    return h;
}
static void report(const char* what, const char* name, bool same) {
    ++g_cases;
    if (!same) ++g_bad;
    std::printf("%-4s %-58s %s\n", what, name, same ? "same" : "DIFF");
}
// value patterns: 0 normal, 1 x300, 2 first row zero, 3 first row constant, 4 first row huge (x*x overflows), 5 tiny
static void fill(std::vector<float>& v, int row_len, int pat, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : v) x = nd(rng) * (pat == 1 ? 300.f : pat == 5 ? 1e-20f : 1.f);
    const int n = std::min<int>(row_len, (int) v.size());
    if (pat == 2) for (int i = 0; i < n; ++i) v[i] = 0.f;
    if (pat == 3) for (int i = 0; i < n; ++i) v[i] = 0.75f;
    if (pat == 4) for (int i = 0; i < n; ++i) v[i] = (i % 2 ? -1.f : 1.f) * 3e20f;
}

// ---------------------------------------------------------------------------------------------------- A1
static void check_ple(std::mt19937& rng, cudaStream_t s) {
    constexpr int N = K::NG_N_EMBD, H = K::NG_HC, D = K::NG_HC_DIM, HS = K::NG_HIST * K::NG_HC_DIM;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> nk(D), nq(D), nc(D);
    for (auto& x : nk) x = 1.f + 0.1f * nd(rng);
    for (auto& x : nq) x = 1.f + 0.1f * nd(rng);
    for (auto& x : nc) x = 1.f + 0.1f * nd(rng);
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& x : conv) { const __half h = __float2half(0.3f * nd(rng)); std::memcpy(&x, &h, 2); }
    float *dnk = up(nk), *dnq = up(nq), *dnc = up(nc);
    uint16_t* dconv = up(conv);
    K::PleWeights w;
    w.norm_key = dnk; w.norm_query = dnq; w.norm_conv = dnc; w.conv1d_f16 = dconv;
    K::GrShapes gs; gs.n_embd = N; gs.hc = H; gs.hc_lr = 4;
    void* scratch = nullptr;
    (void) cudaMalloc(&scratch, K::ple_block_scratch_bytes() + (size_t) D * 4);
    float* normalized = (float*) ((uint8_t*) scratch + K::ple_block_scratch_bytes());
    for (int T = 1; T <= 8; ++T) {
        for (int pat = 0; pat < 4; ++pat) {
            std::vector<float> key((size_t) T * D), R((size_t) T * D), z((size_t) T * N), bo((size_t) T * N),
                inj((size_t) T * H), hist(HS);
            fill(key, D, pat, rng); fill(R, D, pat == 3 ? 0 : pat, rng); fill(z, N, pat, rng); fill(bo, N, 0, rng);
            fill(inj, H, 0, rng); fill(hist, HS, 0, rng);
            // the separate path (verify.cpp multi_write branch, ple_batch_kv on)
            float *k1 = up(key), *R1 = up(R), *z1 = up(z), *bo1 = up(bo), *i1 = up(inj), *h1 = up(hist);
            float* snap1 = zeros<float>((size_t) T * HS);
            K::gr_write_multi(R1, bo1, i1, gs, R1, T, s);
            for (int t = 0; t < T; ++t) {
                K::PleOut po;
                po.normalized = normalized;
                po.result = R1 + (size_t) t * D;
                K::ple_block_projected(k1 + (size_t) t * D, z1 + (size_t) t * N, R1 + (size_t) t * D, h1, w, po,
                                       scratch, s);
                K::ple_history_advance(h1, normalized, s);
                (void) cudaMemcpyAsync(snap1 + (size_t) t * HS, h1, (size_t) HS * 4, cudaMemcpyDeviceToDevice, s);
            }
            // the window path (ple_post)
            float *k2 = up(key), *R2 = up(R), *z2 = up(z), *bo2 = up(bo), *i2 = up(inj), *h2 = up(hist);
            float* snap2 = zeros<float>((size_t) T * HS);
            float *qn = zeros<float>((size_t) T * D), *gated = zeros<float>((size_t) T * D), *pg = zeros<float>((size_t) T * H);
            K::native_gr_post_multi(R2, bo2, i2, R2, N, H, T, (long long) H * N, N, H, s);
            K::native_ple_postops_batch_snap(k2, R2, z2, h2, w, qn, gated, pg, T, snap2, s);
            (void) cudaStreamSynchronize(s);
            char name[96];
            std::snprintf(name, sizeof name, "ple T=%d pat %d: residual", T, pat);
            report("A1", name, down(R1, (size_t) T * D * 4) == down(R2, (size_t) T * D * 4));
            std::snprintf(name, sizeof name, "ple T=%d pat %d: history", T, pat);
            report("A1", name, down(h1, (size_t) HS * 4) == down(h2, (size_t) HS * 4));
            std::snprintf(name, sizeof name, "ple T=%d pat %d: snapshots", T, pat);
            report("A1", name, down(snap1, (size_t) T * HS * 4) == down(snap2, (size_t) T * HS * 4));
            for (void* p : {(void*) k1, (void*) R1, (void*) z1, (void*) bo1, (void*) i1, (void*) h1, (void*) snap1, (void*) k2,
                            (void*) R2, (void*) z2, (void*) bo2, (void*) i2, (void*) h2, (void*) snap2, (void*) qn,
                            (void*) gated, (void*) pg})
                (void) cudaFree(p);
        }
    }
    (void) cudaFree(scratch); (void) cudaFree(dnk); (void) cudaFree(dnq); (void) cudaFree(dnc); (void) cudaFree(dconv);
}

// ---------------------------------------------------------------------------------------------------- A2
static void check_kv(std::mt19937& rng, cudaStream_t s) {
    const K::QsaShapes qs = K::qsa_real_shapes();
    const int NKV = (int) qs.n_head_kv, HD = (int) qs.head_dim, P = (int) qs.page_size;
    const int pages = 64, cells = pages * P;
    const size_t pool = (size_t) pages * NKV * P * HD;
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int n = 1; n <= 8; ++n) {
        for (int mode = 0; mode < 3; ++mode) {   // 0 all resident, 1 some pages not resident, 2 + host mirror
            std::vector<int32_t> table(pages);
            for (int p = 0; p < pages; ++p) table[p] = (mode >= 1 && p % 3 == 1) ? -1 : (pages - 1 - p);
            std::vector<int32_t> steps((size_t) n * K::kStepCount, 0);
            const int base = (int) (rng() % (cells - 8));
            for (int j = 0; j < n; ++j) {
                steps[(size_t) j * K::kStepCount + K::kStepPos] = base + j;
                for (int f = 1; f < K::kStepCount; ++f) steps[(size_t) j * K::kStepCount + f] = (int) (rng() % 1000);
            }
            std::vector<float> kc((size_t) n * NKV * HD), vc((size_t) n * NKV * HD);
            for (auto& x : kc) x = nd(rng) * 4.f;
            for (auto& x : vc) x = nd(rng) * 4.f;
            if (n > 1) { kc[3] = std::numeric_limits<float>::infinity(); vc[5] = 70000.f; kc[7] = -0.f; }
            int32_t* dt = up(table);
            int32_t* ds = up(steps);
            float *dk = up(kc), *dv = up(vc);
            std::vector<uint16_t> init(pool);
            for (auto& x : init) x = (uint16_t) (rng() & 0xffff);
            uint16_t *k1 = up(init), *v1 = up(init), *k2 = up(init), *v2 = up(init);
            uint16_t *hk1 = up(init), *hv1 = up(init), *hk2 = up(init), *hv2 = up(init);
            K::KvHostPools h1, h2;
            if (mode == 2) { h1.k_pool = hk1; h1.v_pool = hv1; h2.k_pool = hk2; h2.v_pool = hv2; }
            for (int j = 0; j < n; ++j)
                K::kv_append_step(k1, v1, dt, ds + (size_t) j * K::kStepCount, dk + (size_t) j * NKV * HD,
                                  dv + (size_t) j * NKV * HD, qs, s, &h1);
            K::kv_append_steps(k2, v2, dt, ds, K::kStepCount, dk, dv, NKV * HD, n, qs, s, &h2);
            (void) cudaStreamSynchronize(s);
            const bool same = down(k1, pool * 2) == down(k2, pool * 2) && down(v1, pool * 2) == down(v2, pool * 2) &&
                              down(hk1, pool * 2) == down(hk2, pool * 2) && down(hv1, pool * 2) == down(hv2, pool * 2);
            char name[96];
            std::snprintf(name, sizeof name, "kv append n=%d mode %d (k, v, host k, host v)", n, mode);
            report("A2", name, same);
            for (void* p : {(void*) dt, (void*) ds, (void*) dk, (void*) dv, (void*) k1, (void*) v1, (void*) k2, (void*) v2,
                            (void*) hk1, (void*) hv1, (void*) hk2, (void*) hv2})
                (void) cudaFree(p);
        }
    }
}




// ---------------------------------------------------------------------------------------------------- F7
// item 7 (STRATA_Q4_FOLD): [commit replay of the previous window's kept rows, then the window's step] vs [carry copy at
// commit, then the fold step (or, for a window the split path does not take, the carry replay inside the window then the
// step)]; state, outputs and q8_1. Plus the flush (all layers, layered) and a consumed carry reset to 0.
static void check_fold(std::mt19937& rng, cudaStream_t s) {
    namespace caps = strata::arch::qwen4exp;
    const int SS = (int) caps::kSsmState, HK = (int) caps::kSsmKHeads, HV = (int) caps::kSsmVHeads;
    const int C = (int) caps::kSsmConvChannels, VD = SS * HV;
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rows = [&](size_t n, float sc) { std::vector<float> v(n); for (auto& x : v) x = sc * nd(rng); return v; };
    auto gates = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = -std::fabs(nd(rng)); return v; };
    auto betas = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = 1.f / (1.f + std::exp(-nd(rng))); return v; };
    struct Case { const char* what; int MT, c, T, tb; };
    const Case cases[] = {{"full accept (c = T_prev = 4)", 8, 4, 4, 0}, {"reject at row 1 (c = 1)", 8, 1, 4, 0},
                          {"mid-window (kept 2 + bonus: c = 3)", 8, 3, 5, 0}, {"window group 2 (tb = 2)", 8, 3, 6, 2},
                          {"copy window (MT 16, c = 16, T = 12)", 16, 16, 12, 0}, {"copy window (MT 16, c = 9, T = 16)", 16, 9, 16, 0},
                          {"first window after prefill (c = 0)", 8, 0, 4, 0}, {"zero-draft window (T = 1, c = 2)", 8, 2, 1, 0},
                          {"zero-draft window (T = 1, c = 0)", 8, 0, 1, 0}, {"T = 2 after T = 8 (c = 8)", 8, 8, 2, 0}};
    for (const Case& k : cases) {
        for (int q = 0; q <= 1; ++q) {
            std::vector<float> st = rows((size_t) SS * HV * SS, 0.1f), hp = rows((size_t) k.MT * C, 0.3f), hn = rows((size_t) k.MT * C, 0.3f),
                gp = gates((size_t) k.MT * HV), bp = betas((size_t) k.MT * HV), gn = gates((size_t) k.MT * HV), bn = betas((size_t) k.MT * HV),
                z = rows((size_t) k.MT * VD, 2.f), gm(SS);
            for (auto& x : gm) x = 1.f + 0.1f * nd(rng);
            std::vector<int32_t> nk(1, k.c);
            float *s1 = up(st), *s2 = up(st), *dhp = up(hp), *dhn = up(hn), *dgp = up(gp), *dbp = up(bp), *dgn = up(gn), *dbn = up(bn),
                  *dz = up(z), *dgm = up(gm);
            int32_t* dk = up(nk);
            float *ch = zeros<float>(hp.size()), *cg = zeros<float>(gp.size()), *cb = zeros<float>(bp.size());
            int32_t* cn = zeros<int32_t>(1);
            float *y1 = zeros<float>((size_t) k.MT * VD), *y2 = zeros<float>((size_t) k.MT * VD), *yd = zeros<float>((size_t) k.MT * VD);
            const size_t qb = K::native_q8_1_bytes(VD, k.MT);
            void *q1 = q ? zeros<uint8_t>(qb) : nullptr, *q2 = q ? zeros<uint8_t>(qb) : nullptr;
            // today: the commit's replay (split, no outputs, n_keep = c), then the window's step
            K::gdn_step_norm_multi(s1, dhp, C, dgp, dbp, dz, dgm, 1e-6f, yd, HK, HV, k.MT, dk, s, k.MT);
            K::gdn_step_norm_multi(s1, dhn, C, dgn, dbn, dz, dgm, 1e-6f, y1, HK, HV, k.T, nullptr, s, k.tb, q1);
            // fold: the carry copy at commit, then the window
            K::gdn_carry_copy(dhp, (int64_t) k.MT * C, dgp, dbp, (int64_t) k.MT * HV, ch, cg, cb, C, HV, k.MT, 1, dk, cn, s);
            if (!K::gdn_step_fold(s2, dhn, C, dgn, dbn, dz, dgm, 1e-6f, y2, HK, HV, k.T, s, k.tb, q2, ch, cg, cb, cn)) {
                K::gdn_carry_replay(s2, ch, C, cg, cb, HK, HV, k.MT, cn, s);
                K::gdn_step_norm_multi(s2, dhn, C, dgn, dbn, dz, dgm, 1e-6f, y2, HK, HV, k.T, nullptr, s, k.tb, q2);
            }
            (void) cudaStreamSynchronize(s);
            const size_t yo = (size_t) k.T * VD * 4;
            bool same = down(s1, st.size() * 4) == down(s2, st.size() * 4) && down(y1, yo) == down(y2, yo);
            if (q) same = same && down(q1, qb) == down(q2, qb);
            char name[120];
            std::snprintf(name, sizeof name, "fold %s q8_1 %d (state, y%s)", k.what, q, q ? ", q8_1" : "");
            report("F7", name, same);
            for (void* p : {(void*) s1, (void*) s2, (void*) dhp, (void*) dhn, (void*) dgp, (void*) dbp, (void*) dgn, (void*) dbn,
                            (void*) dz, (void*) dgm, (void*) dk, (void*) ch, (void*) cg, (void*) cb, (void*) cn, (void*) y1,
                            (void*) y2, (void*) yd, q1, q2})
                if (p) (void) cudaFree(p);
        }
    }
    // flush at wait_commit (end of request, session save, next prefill): all layers' carry replayed in one launch vs the
    // per-layer commit replay; and a consumed carry (window ran, no commit) reset to 0 replays nothing
    const int L = 30;
    for (int MT : {8, 16}) {
        for (int c : {0, 1, 3, MT}) {
            const size_t layer = (size_t) SS * HV * SS;
            std::vector<float> st = rows((size_t) L * layer, 0.1f), hp = rows((size_t) L * MT * C, 0.3f), gp = gates((size_t) L * MT * HV),
                bp = betas((size_t) L * MT * HV), zz((size_t) MT * VD, 0.f), gm(SS, 1.f);
            std::vector<int32_t> nk(1, c);
            float *s1 = up(st), *s2 = up(st), *dhp = up(hp), *dgp = up(gp), *dbp = up(bp), *dz = up(zz), *dgm = up(gm);
            float* yd = zeros<float>((size_t) MT * VD);
            int32_t* dk = up(nk);
            float *ch = zeros<float>(hp.size()), *cg = zeros<float>(gp.size()), *cb = zeros<float>(bp.size());
            int32_t* cn = zeros<int32_t>(1);
            for (int l = 0; l < L; ++l)
                K::gdn_step_norm_multi(s1 + l * layer, dhp + (size_t) l * MT * C, C, dgp + (size_t) l * MT * HV, dbp + (size_t) l * MT * HV,
                                       dz, dgm, 1e-6f, yd, HK, HV, MT, dk, s, MT);
            K::gdn_carry_copy(dhp, (int64_t) MT * C, dgp, dbp, (int64_t) MT * HV, ch, cg, cb, C, HV, MT, L, dk, cn, s);
            K::gdn_carry_replay_layers(s2, (int64_t) layer, ch, (int64_t) MT * C, cg, cb, (int64_t) MT * HV, C, HK, HV, MT, L, cn, s);
            (void) cudaStreamSynchronize(s);
            char name[120];
            std::snprintf(name, sizeof name, "flush %d layers MT %d c = %d (all states)", L, MT, c);
            report("F7", name, down(s1, st.size() * 4) == down(s2, st.size() * 4));
            // consumed-without-commit: carry_n reset to 0, the next replay must leave the state untouched
            (void) cudaMemsetAsync(cn, 0, 4, s);
            K::gdn_carry_replay_layers(s2, (int64_t) layer, ch, (int64_t) MT * C, cg, cb, (int64_t) MT * HV, C, HK, HV, MT, L, cn, s);
            (void) cudaStreamSynchronize(s);
            std::snprintf(name, sizeof name, "reset carry (MT %d c = %d): a second replay is a no-op", MT, c);
            report("F7", name, down(s1, st.size() * 4) == down(s2, st.size() * 4));
            for (void* p : {(void*) s1, (void*) s2, (void*) dhp, (void*) dgp, (void*) dbp, (void*) dz, (void*) dgm, (void*) yd,
                            (void*) dk, (void*) ch, (void*) cg, (void*) cb, (void*) cn})
                (void) cudaFree(p);
        }
    }
}

// F7 sequence: windows in a row as the engine runs them - today (window step from the committed state, then the commit's
// replay of its kept rows) vs the fold (window = fold step / in-window carry replay, commit = carry copy, wait_commit =
// flush + clear, a window cancelled before its commit = clear). y of every window and the state at every flush and at the
// end must match. ops: {kind, T, keep}: 'W' window + commit(keep), 'C' window then cancel (no commit), 'F' flush
static void check_fold_sequence(std::mt19937& rng, cudaStream_t s) {
    namespace caps = strata::arch::qwen4exp;
    const int SS = (int) caps::kSsmState, HK = (int) caps::kSsmKHeads, HV = (int) caps::kSsmVHeads;
    const int C = (int) caps::kSsmConvChannels, VD = SS * HV, MT = 16;
    std::normal_distribution<float> nd(0.f, 1.f);
    struct Op { char k; int T, keep; };
    struct Seq { const char* what; std::vector<Op> ops; };
    const Seq seqs[] = {
        {"MTP 4 (keep 2), suffix 3 (keep 3), MTP 5 (keep 5), flush", {{'W', 4, 2}, {'W', 3, 3}, {'W', 5, 5}, {'F', 0, 0}}},
        {"flush, then reject at row 1 right after it, then full accept, flush",
         {{'W', 4, 4}, {'F', 0, 0}, {'W', 4, 1}, {'W', 3, 3}, {'F', 0, 0}}},
        {"copy 16 (keep 9), zero-draft T=1 (keep 1), MTP 4 (keep 2), flush",
         {{'W', 16, 9}, {'W', 1, 1}, {'W', 4, 2}, {'F', 0, 0}}},
        {"cancelled window (consumed, no commit), then MTP 4 (keep 3), flush",
         {{'W', 5, 2}, {'C', 4, 0}, {'F', 0, 0}, {'W', 4, 3}, {'F', 0, 0}}},
        {"suffix 3 (keep 1) after flush, T=2 (keep 2), flush, flush again (no-op)",
         {{'F', 0, 0}, {'W', 3, 1}, {'W', 2, 2}, {'F', 0, 0}, {'F', 0, 0}}}};
    std::vector<float> gm(SS);
    for (auto& x : gm) x = 1.f + 0.1f * nd(rng);
    float* dgm = up(gm);
    for (const Seq& sq : seqs) {
        std::vector<float> st((size_t) SS * HV * SS);
        for (auto& x : st) x = 0.1f * nd(rng);
        float *s1 = up(st), *s2 = up(st);
        float *ch = zeros<float>((size_t) MT * C), *cg = zeros<float>((size_t) MT * HV), *cb = zeros<float>((size_t) MT * HV);
        int32_t* cn = zeros<int32_t>(1);
        float* yd = zeros<float>((size_t) MT * VD);
        bool same = true;
        int step = 0;
        for (const Op& op : sq.ops) {
            ++step;
            if (op.k == 'F') {   // wait_commit: today nothing (the commit already replayed); fold: flush + clear
                K::gdn_carry_replay(s2, ch, C, cg, cb, HK, HV, MT, cn, s);
                (void) cudaMemsetAsync(cn, 0, 4, s);
                (void) cudaStreamSynchronize(s);
                same = same && down(s1, st.size() * 4) == down(s2, st.size() * 4);
                continue;
            }
            std::vector<float> h((size_t) MT * C), g((size_t) MT * HV), b((size_t) MT * HV), z((size_t) MT * VD);
            for (auto& x : h) x = 0.3f * nd(rng);
            for (auto& x : g) x = -std::fabs(nd(rng));
            for (auto& x : b) x = 1.f / (1.f + std::exp(-nd(rng)));
            for (auto& x : z) x = 2.f * nd(rng);
            float *dh = up(h), *dg = up(g), *db = up(b), *dz = up(z);
            float *y1 = zeros<float>((size_t) MT * VD), *y2 = zeros<float>((size_t) MT * VD);
            std::vector<int32_t> nk(1, op.keep);
            int32_t* dk = up(nk);
            // today: the window from the committed state, then (W) the commit's replay of its kept rows
            K::gdn_step_norm_multi(s1, dh, C, dg, db, dz, dgm, 1e-6f, y1, HK, HV, op.T, nullptr, s, 0, nullptr);
            if (op.k == 'W') K::gdn_step_norm_multi(s1, dh, C, dg, db, dz, dgm, 1e-6f, yd, HK, HV, MT, dk, s, MT);
            // fold: the window consumes the carry; (W) the commit copies its kept rows; (C) cancelled: carry cleared
            if (!K::gdn_step_fold(s2, dh, C, dg, db, dz, dgm, 1e-6f, y2, HK, HV, op.T, s, 0, nullptr, ch, cg, cb, cn)) {
                K::gdn_carry_replay(s2, ch, C, cg, cb, HK, HV, MT, cn, s);
                K::gdn_step_norm_multi(s2, dh, C, dg, db, dz, dgm, 1e-6f, y2, HK, HV, op.T, nullptr, s, 0, nullptr);
            }
            if (op.k == 'W') K::gdn_carry_copy(dh, (int64_t) MT * C, dg, db, (int64_t) MT * HV, ch, cg, cb, C, HV, MT, 1, dk, cn, s);
            else (void) cudaMemsetAsync(cn, 0, 4, s);
            (void) cudaStreamSynchronize(s);
            same = same && down(y1, (size_t) op.T * VD * 4) == down(y2, (size_t) op.T * VD * 4);
            for (void* p : {(void*) dh, (void*) dg, (void*) db, (void*) dz, (void*) y1, (void*) y2, (void*) dk}) (void) cudaFree(p);
        }
        char name[160];
        std::snprintf(name, sizeof name, "sequence: %s (y every window, state at every flush)", sq.what);
        report("F7", name, same);
        for (void* p : {(void*) s1, (void*) s2, (void*) ch, (void*) cg, (void*) cb, (void*) cn, (void*) yd}) (void) cudaFree(p);
    }
    (void) cudaFree(dgm);
}

int main(int argc, char** argv) {
    setenv("STRATA_GDN_SPLIT", "1", 1);   // the Qwen4 default (arch_defaults.cpp): the split commit B2 replaces
    const char* only = argc > 1 ? argv[1] : "";
    std::mt19937 rng(20261205);
    cudaStream_t s;
    (void) cudaStreamCreate(&s);
    K::gr_set_native_mmvf(true);   // the engine's native residual write (both branches then use native_gr_post_multi)
    if (!*only || !std::strcmp(only, "A1")) check_ple(rng, s);
    if (!*only || !std::strcmp(only, "A2")) check_kv(rng, s);
    if (!*only || !std::strcmp(only, "F7")) { check_fold(rng, s); check_fold_sequence(rng, s); }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::printf("CUDA error %s\n", cudaGetErrorString(e)); ++g_bad; }
    std::printf("vfuse2_check: %s (%d of %d cases differ)\n", g_bad ? "FAIL" : "PASS", g_bad, g_cases);
    return g_bad ? 1 : 0;
}
