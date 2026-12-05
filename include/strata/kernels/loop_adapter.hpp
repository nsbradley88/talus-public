// include/strata/kernels/loop_adapter.hpp - Looped qwen4exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B) recurrent-core adapter.
//
// Ported from alesha-pro's Strata fork (branch feat/looped-qwen4exp, engine 0.1.70; MIT), itself based on
// jasontitus/loopedqwen (MIT).  See docs/LOOPED.md.
//
// Opt-in (`--loop-adapter <ckpt.safetensors> [--loop-passes N]`).  Unloaded (the default) nothing here runs: every
// hook in the engine checks `loop_adapter().loaded()` first, so stock Talus is unchanged.  Loaded, the model runs
// T passes over its core layers [core_start, core_end):
//   * pass 0 is the stock forward pass over every layer up to core_end;
//   * passes p = 1 .. T-1 run the core layers again, entered through an anchor-grounded 4-stream workspace entry
//     (FP32 grouped RMSNorm + RMS-matched interpolation + a low-rank gate) and mixed before every core layer by a
//     4-stream cross-pass mixer, with pre-folded per-pass LoRAs on the core layers' projections;
//   * the coda [core_end, n_layers) runs once, with LoRAs on its first `coda_lora_layers` layers.
// T = 1 is the reference's matched control ("T=1 (coda on)", loopedqwen-next's control_t1): one pass, no entry or
// mixer, the core layers carry the pass-slot-0 LoRAs (pass_delta[0] + rem_delta[0]) and the coda its LoRAs.
// Each extra pass has its own GDN recurrent state and QSA K/V state (extra session slots); the base weights, the
// expert cache and the RAM experts are shared by every pass.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core { struct ModelGeometry; }

namespace strata::kernels {

enum class LoopTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kCount = 13,
};

struct LoopLoraPair {
    const float* a = nullptr;      ///< device [rank, in_dim] FP32 row-major
    const float* b_eff = nullptr;  ///< device [out_dim, rank] FP32 row-major (alpha/rank * pass gate pre-folded)
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

/// One step of the looped layer order: a physical layer, the pass it runs in, and which state slots it uses.
struct LoopStep {
    int64_t layer = 0;                 ///< physical layer 0..n_layers-1 (base weights & routed experts)
    int pass = 0;                      ///< 0 = prelude / core pass 0 / coda; 1..T-1 = extra core passes
    int core_step = -1;                ///< 0..core_len-1 on pass >= 1, else -1
    int64_t gdn_slot = -1;             ///< GDN state ordinal (SessionState::gdn_state row, before gdn_ord0)
    int64_t qsa_slot = -1;             ///< QSA state ordinal (SessionState::qsa_states index)
    bool save_anchor_before = false;   ///< copy R to the anchor before this step (a stage starting at core_start)
    bool save_anchor_after = false;    ///< copy R to the anchor after this step (layer core_start - 1)
    bool save_mprev_after = false;     ///< copy R to m_prev after this step (core_end - 1, every pass)
    bool run_workspace_entry = false;  ///< before core_step 0 on pass >= 1
    bool run_cross_pass_mixer = false; ///< before every core_step on pass >= 1
    bool materialize_after = false;    ///< the step's FFN write is applied to R at its end (not folded forward)
    bool pending_before = false;       ///< the previous step left its FFN write for this step's first read
};

struct LoopAdapter {
    bool is_loaded = false;
    int num_passes = 1;            ///< T (1 = one pass with the core + coda LoRAs, 2+ = looped)
    int core_start = 16;           ///< inclusive
    int core_end = 32;             ///< exclusive
    int coda_lora_layers = 8;      ///< layers [core_end, core_end + coda_lora_layers)
    int t_max = -1;                ///< trained T_max from the checkpoint (-1: none); caps the pass-gate slots
    int format_version = 0;        ///< the sidecar's "version" (3 for the adapters this was written against)
    float lora_alpha = 32.0f;
    float cd_omega = 0.0f;         ///< LoopCD-Hidden weight (0 = off)
    bool cd_ref_first = false;     ///< LoopCD reference: false = the previous pass ("prev"), true = pass 0 ("first")
    bool cd_rms_match = true;      ///< LoopCD keeps each token's RMS
    bool cd_rms_per_stream = false;///< LoopCD's RMS: per stream ("per_stream") or over all hc streams ("global", v3 default)
    bool s_hat_rms_match = false;  ///< entry s_hat = rms_match(ns, anchor) ("rms_match") or ns * rms(anchor) ("mul_ref_rms", v3 default)
    bool delta_rms_match = false;  ///< entry / mixer deltas RMS-matched per stream to their reference, gates through tanh
    uint64_t mixer_mask = ~0ull;   ///< core steps that have a cross-pass mixer (bit i = core step i; v3 default: all)
    int zero_loras = 0;            ///< LoRAs whose B is all zero, not uploaded (no compute)
    bool per_pass_conditioning = true;
    int64_t n_layers = 48;
    int64_t n_embd = 2560;
    int64_t hc = 4;
    int64_t hc_dim = 10240;
    int entry_rank = 128;
    int mixer_rank = 128;
    int total_lora_hooks = 0;
    uint64_t device_bytes = 0;     ///< device memory the adapter holds (weights + fixed scratch)
    std::string mode = "gated_workspace";
    std::string ckpt_path;
    std::string sidecar_path;      ///< the sidecar `<stem>.json` read at load ("" when there was none)
    bool vhead_tiled = true;       ///< the GDN LoRAs' value heads reordered to the GGUF's tiled order (TALUS_LOOP_VHEAD_ORDER)

    bool loaded() const { return is_loaded && num_passes >= 1; }
    bool looped() const { return loaded() && num_passes >= 2; }   ///< extra core passes run (T >= 2)
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return loaded() ? (num_passes - 1) : 0; }
    bool in_core(int64_t layer) const { return layer >= core_start && layer < core_end; }
    bool has_mixer(int core_step) const { return core_step >= 0 && core_step < 64 && ((mixer_mask >> core_step) & 1ull); }

    /// The pre-folded LoRA for `(pass, physical layer, target)`, or null.
    const LoopLoraPair* lora(int pass, int64_t layer, LoopTarget target) const;
    bool has_lora(int pass, int64_t layer, LoopTarget target) const { return lora(pass, layer, target) != nullptr; }
    bool has_gdn_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kGdnQkv) || has_lora(pass, layer, LoopTarget::kGdnZ) ||
               has_lora(pass, layer, LoopTarget::kGdnA) || has_lora(pass, layer, LoopTarget::kGdnB) ||
               has_lora(pass, layer, LoopTarget::kGdnOut);
    }
    bool has_qsa_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kQsaQ) || has_lora(pass, layer, LoopTarget::kQsaK) ||
               has_lora(pass, layer, LoopTarget::kQsaV) || has_lora(pass, layer, LoopTarget::kQsaO);
    }
    bool has_sh_lora(int pass, int64_t layer) const {
        return has_lora(pass, layer, LoopTarget::kShGate) || has_lora(pass, layer, LoopTarget::kShUp) ||
               has_lora(pass, layer, LoopTarget::kShDown);
    }
};

/// The loaded loop adapter (unloaded by default).
const LoopAdapter& loop_adapter();

/// Load a checkpoint (`.safetensors` + its sibling `.json`), check it against the model's geometry, pre-fold every
/// pass gate for `num_passes`, and upload the FP32 weights and fixed scratch to the current device.
/// `cd_omega` < 0 takes the checkpoint's `loop_cd_omega` (0 when it has none).  False with `err` on any mismatch.
bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega,
                       const core::ModelGeometry& g, std::string& summary, std::string& err);

/// Free the device memory the adapter holds (safe to call when unloaded).
void loop_adapter_free();

/// Extra GDN / QSA state slots the extra passes need for the layer range [layer_lo, layer_hi) (0 when unloaded).
/// They are carved after the range's base slots, so a stage's extra slots of a type start at
/// `(that type's layers below layer_hi)`.
int64_t loop_extra_gdn_slots(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi);
int64_t loop_extra_qsa_slots(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi);

/// The ordered execution steps for [layer_lo, layer_hi).  Unloaded: one step per layer, pass 0, the stock state
/// ordinals.  Loaded (the range must hold the whole core, or none of it): prelude + core pass 0, the extra passes
/// over the core, then the coda.
std::vector<LoopStep> build_loop_schedule(const core::ModelGeometry& g, int64_t layer_lo, int64_t layer_hi);

/// Does a step's output feed a layer tap (DFlash2 / the MTP's taps)?  Outside the core only pass 0 runs; inside it
/// the last pass is the final one.
inline bool loop_tap_pass(const LoopStep& s, const LoopAdapter& la) {
    if (!la.loaded()) return true;
    return la.in_core(s.layer) ? s.pass == la.num_passes - 1 : s.pass == 0;
}

/// Anchor-grounded 4-stream workspace entry for `pass_idx = pass - 1` (0 .. T-2).  `anchor`, `m_prev`, `R_out`
/// are [n_tok, hc_dim] contiguous FP32 (`R_out` may alias `m_prev` but not `anchor`).
void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream);

/// 4-stream cross-pass mixer for `pass_idx = pass - 1` and `core_step` (0 .. core_len-1).  `x`, `m_prev`, `R_out`
/// are [n_tok, hc_dim] contiguous FP32 (`R_out` may alias `x`).
void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream);

/// `y += (x @ A^T) @ B_eff^T` for `n_tok` rows with the given row strides; no-op without a LoRA for the triple.
/// Up to kLoopBlasMinTok - 1 rows (every decode / verify window) this runs the fixed-order kernels (no BLAS, safe
/// inside a captured graph, and each row's result does not depend on how many rows the window has).
void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream);

/// The same, reading IEEE fp16 activations (`uint16_t` bits; the prompt path's GEMM inputs).
void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream);

/// GDN gates from raw alpha/beta projections (with their LoRAs added):
///   gate[t, h] = softplus(alpha[t, h] + dt[h]) * ssm_a[h];  beta_out[t, h] = sigmoid(beta[t, h])
void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream);

/// LoopCD-Hidden on [n_tok, hc_dim]: R_out = m_cur + omega * (m_cur - m_ref), RMS-matched per token over all hc
/// streams when `cd_rms_match` (no-op when omega == 0).  `R_out` may alias `m_cur`.
void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream);

/// Row count from which the prompt path's LoRA / mixer / entry products go through BLAS (fewer rows: the fixed
/// kernels).  Above every verify window size, so no BLAS call is ever captured into a decode graph.
constexpr int kLoopBlasMinTok = 64;

}  // namespace strata::kernels
