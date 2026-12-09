// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (RDNA4): only the PROMPT half of the gfx1151 table.  Reported exact (identical answers) on an R9700
        // in #1478 and re-checked bitwise here (notes-142-amd.md); the decode half measured slower on that card, so it stays out.
        // STRATA_HCD_EXACT is left out: it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every start
        // and does nothing (measured: with and without it identical, 0.0 to +0.1%).
        // STRATA_GDN_CONVL2 is AMD-only on purpose: it is not bitwise on CUDA 13.3 sm_120 (#1522), and this table is never
        // consulted by a CUDA build.
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"STRATA_GDN_HEAD", "1"},
            {"STRATA_GDN_PP", "2"},
            {"STRATA_GDN_CONVL2", "1"},
            {"STRATA_GDN_NOY", "1"},
            {"STRATA_CVEC_FUSE", "1"},
        };
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    t = {
        // prompt
        {"STRATA_GDN_HEAD", "1"},        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
        {"STRATA_GDN_PP", "3"},          //   two columns per lane; 3 = DPP partial sums
                                         //   (same bits; STRATA_GDN_PP=2 = the earlier variant)
        {"STRATA_GDN_CONVL2", "1"},      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
        {"STRATA_GDN_NOY", "1"},         // no dead FP32 store of the norm (stream A)
        {"STRATA_CVEC_FUSE", "1"},       // a steered layer's write, control vector and next norm in one pass (S23)
        {"STRATA_HCD_EXACT", "1"},       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
        {"STRATA_PF_PAD", "1"},          // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
        // decode
        {"STRATA_Q8_PACKED", "1"},       // the packed Q8_0 decode layout: +2.3% (S26)
        {"STRATA_Q6_PACKED", "1"},       // the packed Q6_K heads (S26)
        {"STRATA_MMVF_ROWS", "1"},       // bf16 multi-row GEMV, 4 rows per block (S25)
        {"STRATA_ATTN_LANECELL", "1"},   // decode attention scores, one cell per thread (S25)
        {"STRATA_EXPERT_V2", "1"},       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
        {"STRATA_TSUM", "1"},            // several warp sums as one transposed butterfly (S26)
        {"STRATA_LFUSE", "1"},           // fewer launches around the shared expert and the KV append (S26)
        {"STRATA_GDN_SPLIT", "1"},       // the GDN step over 4 blocks per head (S25/S26)
        {"STRATA_QFUSE", "1"},           // activation q8_1 images written by their producers (S26)
        {"STRATA_PLE_BATCH", "1"},       // the verify window's PLE key / value projections at once (S25)
        {"STRATA_SH_STREAM", "1"},       // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
    };
    return t;
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch) {
    std::vector<std::string> set;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool g12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
        std::fprintf(stderr, "talus: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : "gfx1151 (Strix Halo)", set.size(),
                     g12 ? "STRATA_GFX12_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

#if defined(STRATA_GEOMETRY_QWEN4_35B)
std::vector<std::string> apply_qwen4_prefill_defaults(const char* gcn_arch) {
    std::vector<std::string> set;
#if defined(STRATA_GEOMETRY_QWEN4_35B)
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return set;
    // Qwen4 numerics: the quality gates were measured with these on, on both prompt paths (C3 and the reference path),
    // so they are on whatever the prompt path; =0 keeps the other arithmetic.
    //   STRATA_PLE_BATCH_EXACT: the batched PLE key / value projections with the per-token path's arithmetic
    //                           (else GEMMs over FP16/BF16-rounded rows)
    //   STRATA_HC_Q8:           the hyper-connection projections' Q8_0 bytes for the verify read (else the bf16 read)
    //   STRATA_PF_W16_Q4 + STRATA_PF_W16_MG (q4-prefill B1, Talus 2.0): the routed experts' gate / up / down on the fp16
    //                           kernels with the magic-number decode (else the int8 kernels)
    //   STRATA_Q4_GDN_AB (q4-prefill T21-L1m #5, Talus 2.0): the GDN alpha / beta projections in one narrow WMMA kernel
    //                           (else the two hipBLASLt products)
    //   STRATA_Q4_IDX_WMMA (merge12 P3a): the indexer's k / q projections on the narrow WMMA kernel (else hipBLASLt)
    //   (STRATA_Q4_KV_WMMA / P3b stays opt-in/off in merge12b: merge12 failed ids-ho200 ref R2 with it on,
    //    and the held-out panel run passed GATE v2.1 at 91.00% / LB -3.00 with P1+P3a and P3b=0.)
    static const std::pair<const char*, const char*> numerics[] = {
        {"STRATA_PLE_BATCH_EXACT", "1"}, {"STRATA_HC_Q8", "1"},
        {"STRATA_PF_W16_Q4", "1"}, {"STRATA_PF_W16_MG", "1"}, {"STRATA_Q4_GDN_AB", "1"},
        {"STRATA_Q4_IDX_WMMA", "1"}};
    std::vector<std::string> nset;
    for (const auto& kv : numerics) {
        if (std::getenv(kv.first) != nullptr) continue;   // the user's setting wins
#if defined(_WIN32)
        _putenv_s(kv.first, kv.second);
#else
        setenv(kv.first, kv.second, 0);
#endif
        nset.push_back(kv.first);
        set.push_back(kv.first);
    }
    if (!nset.empty()) {
        std::fprintf(stderr, "talus: Qwen4 numerics on by default (%zu switches, as gated; =0 turns one off; a switch you set "
                             "is kept):", nset.size());
        for (const auto& n : nset) std::fprintf(stderr, " %s", n.c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    // q4-prefill exact prompt-path switches (Talus 2.0; the same bits as with them off, both prompt paths: h2id / h2ck /
    // h2sq): the first chunk's PLE rows over 4 direct readers, cache first (L1b (c)); the session's K/V cleared only where the
    // requests since the last clear can have written (HWM zero); the prompt-end checkpoint's copy to host off the first
    // token's path (async checkpoint); merge12 P1: the prompt rows whose QSA selection is the identity on the dense
    // attention kernel with the gate in its epilogue, their indexer scores / top-k skipped (h2p1)
    static const std::pair<const char*, const char*> exact[] = {
        {"STRATA_Q4_PLE_READERS", "4"}, {"STRATA_Q4_KV_HWM", "1"}, {"STRATA_Q4_CKPT_ASYNC", "1"},
        {"STRATA_Q4P_DENSE_ATTN", "1"}};
    std::vector<std::string> eset;
    for (const auto& kv : exact) {
        if (std::getenv(kv.first) != nullptr) continue;   // the user's setting wins
#if defined(_WIN32)
        _putenv_s(kv.first, kv.second);
#else
        setenv(kv.first, kv.second, 0);
#endif
        eset.push_back(kv.first);
        set.push_back(kv.first);
    }
    if (!eset.empty()) {
        std::fprintf(stderr, "talus: Qwen4 exact prompt switches on by default (%zu switches; the same bits; =0 turns one off; "
                             "a switch you set is kept):", eset.size());
        for (const auto& n : eset) std::fprintf(stderr, " %s", n.c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    const char* ref = std::getenv("STRATA_Q4_PREFILL_REFERENCE");
    if (ref != nullptr && ref[0] == '1') {
        std::fprintf(stderr, "talus: Qwen4 prompt path: the reference path (STRATA_Q4_PREFILL_REFERENCE=1)\n");
        return set;
    }
    // q4-prefill C3: the K-quant experts on the fused WMMA kernels for every chunk of 128+ tokens, the dequantized
    // projections on the WMMA GEMM, the hyper-connection read's down / up on their WMMA kernels, the QSA prompt attention
    // over 4-query tiles on FP16 K/V and the block scorer on matrix cores (waves/qwen4/prefill/NOTES.md)
    static const std::pair<const char*, const char*> c3[] = {
        {"STRATA_PF_FUSED", "1"}, {"STRATA_PF_FUSED_KQ", "1"}, {"STRATA_PREFILL_STREAM_MIN", "128"}, {"STRATA_PF_GEMM", "1"},
        {"STRATA_PF_HCDOWN", "1"}, {"STRATA_HC_UPMIX", "1"}, {"STRATA_Q4P_TILE_ATTN", "1"}, {"STRATA_SELECT_WMMA", "1"},
    };
    std::vector<std::string> c3set;   // the C3 banner names only the C3 switches (the numerics have their own line)
    for (const auto& kv : c3) {
        if (std::getenv(kv.first) != nullptr) continue;   // the user's setting wins
#if defined(_WIN32)
        _putenv_s(kv.first, kv.second);
#else
        setenv(kv.first, kv.second, 0);
#endif
        set.push_back(kv.first);
        c3set.push_back(kv.first);
    }
    if (!c3set.empty()) {
        std::fprintf(stderr, "talus: Qwen4 prompt path C3 on by default (%zu switches; STRATA_Q4_PREFILL_REFERENCE=1 for the "
                             "reference path; a switch you set is kept):", c3set.size());
        for (const auto& n : c3set) std::fprintf(stderr, " %s", n.c_str() + 7);
        std::fprintf(stderr, "\n");
    }
#else
    (void) gcn_arch;
#endif
    return set;
}

#else
#endif  // STRATA_GEOMETRY_QWEN4_35B
}  // namespace strata::core
