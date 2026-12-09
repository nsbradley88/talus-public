// include/strata/core/q4_dflash.hpp - Qwen4-35B-A3B DFlash2 block-parallel speculative drafter (Talus 2.0).
//
// Loads RadixArk/Qwen4-35B-A3B-Dflash2 directly from <dir>/{config.json,model.safetensors}, packs the 2D linear
// projections to Q8_0 on CPU at load time (using Talus's native_mmvq / native_mmvq_w32 kernels on GPU), keeps the
// low-rank candidate selector codebooks in raw BF16, and reuses the target model's NativeEmbed and NativeHead.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeEmbed;
class NativeHead;

class Q4DFlash {
public:
    static constexpr int kTaps = 5;
    static constexpr int kBlockSize = 8;
    static constexpr int kMaxLayers = 8;

    Q4DFlash() = default;
    ~Q4DFlash();
    Q4DFlash(const Q4DFlash&) = delete;
    Q4DFlash& operator=(const Q4DFlash&) = delete;

    /// Load config.json + model.safetensors from `dir`, allocate KV rings and scratch on the current GPU.
    bool load(const std::string& dir, const NativeEmbed* embed, const NativeHead* head, std::string& err);
    void unload();

    bool loaded() const { return loaded_; }
    int block_size() const { return block_size_; }           ///< 8 (1 anchor + 7 drafts)
    int max_drafts() const { return block_size_ - 1; }       ///< 7
    int sliding_window() const { return window_; }           ///< 2048
    int draft_vocab() const { return n_dvocab_ > 0 ? n_dvocab_ : vocab_size_; }   ///< rows the draft head scores
    int tap_mode() const { return tap_mode_; }               ///< 0=attn_in_next (default), 1=attn_in_cur
    const int* tap_layers() const { return tap_layers_; }    ///< 5 target layer indices to tap `mixed` at

    /// Device tap buffers for Verifier (`kTaps` buffers, each `kBlockSize * hidden_size` floats).
    float* const* verify_taps() const { return verify_taps_; }

    /// Device tap buffers for Prefill (`kTaps` buffers, each `window_ * hidden_size` floats).
    float* const* prefill_taps() const { return prefill_taps_; }
    int prefill_tap_cap() const { return prefill_tap_cap_; }

    /// Reset KV state for a new conversation (no-op on ring memory; positions overwrite on inject).
    void reset() { forget(); on_resume(0, nullptr, 0); }

    /// A request starts reading its prompt `toks[0 .. n_toks)` at `read_from` (the reused prefix length; 0 = fresh).
    /// SAME CONVERSATION (proven): the token sequence the ring's rows were computed from (note_followed) has
    /// toks[0 .. read_from) as a prefix. Then the rows below read_from stay visible except the slots the discarded tail
    /// may have overwritten: draft attention starts at max(ring_lo, ring_hi + block - ring_len). Anything else (no
    /// recorded sequence, a different prefix, null toks): the ring is reset and attention starts at read_from.
    /// Draft-side only: verify decides every token.
    void on_resume(int64_t read_from, const int64_t* toks, int64_t n_toks);
    /// End of a request: `toks[0 .. n)` is the sequence the session (and the ring's rows) now follow. Recorded only when
    /// n equals the rows the ring has seen (ring_hi); otherwise nothing is recorded and the next resume resets.
    void note_followed(const int32_t* toks, int64_t n);
    /// The session was replaced by something the ring never followed (a disk restore): the next resume resets.
    void forget() { followed_.clear(); followed_ok_ = false; }
    int64_t ring_lo() const { return ring_lo_; }

    /// Inject `n_rows` (`1..8`) rows from `verify_taps_` into the drafter's KV rings at positions `pos0 .. pos0 + n_rows - 1`.
    /// Synchronizes `wait_stream` (if non-null and different from `stream_`) via an event before reading `verify_taps_`.
    bool inject_verify(int n_rows, int64_t pos0, cudaStream_t wait_stream, std::string& err);

    /// Inject `n_rows` (`1..prefill_tap_cap_`) rows from `prefill_taps_` at positions `pos0 .. pos0 + n_rows - 1`
    /// on `stream` (used at the end of each prefill chunk).
    bool inject_prefill(int n_rows, int64_t pos0, cudaStream_t stream, std::string& err);

    /// Run parallel block-8 draft at anchor token `anchor` and position `pos`, writing `block_size_ - 1` (7) draft
    /// tokens into `out_drafts` and their confidence scores into `out_scores` (optional).
    /// Waits on `stream_` so `out_drafts` is ready on host on return.
    bool draft(int32_t anchor, int64_t pos, int32_t* out_drafts, float* out_scores, std::string& err);

    /// Combined decode round step: inject `n_keep` accepted rows from `verify_taps_` at `pos0`, then draft 7 tokens
    /// from `anchor` at `pos0 + n_keep`. Uses captured HIP graphs on `stream_`.
    bool inject_and_draft(int n_keep, int64_t pos0, int32_t anchor, cudaStream_t verify_stream,
                          int32_t* out_drafts, float* out_scores, std::string& err);

    cudaStream_t stream() const { return stream_; }

    /// Pass 2 sampled path (opt-in TALUS_Q4_DFLASH_PROB=1, needs STRATA_SPEC_PROB on in the verifier): for a sampled
    /// request (temperature > 0, not greedy) each draft is DRAWN from the selector's softmax over its 16 candidates at
    /// `temperature` (Gumbel-max keyed by the request seed and the draft position, a stream of its own), and spec_q()
    /// holds those q lists for the verifier's rejection sampling. Greedy requests keep the argmax chain.
    void set_sampling(float temperature, uint64_t seed, bool greedy);
    bool prob() const { return prob_on_; }
    /// After draft(): draft j's q list at spec_q() + j * kSpecQStride (ids -1 terminated, then probabilities as bits).
    const int32_t* spec_q() const { return spec_q_.data(); }

    // Timing / stats (accumulated across rounds)
    double ms_inject = 0.0;
    double ms_draft = 0.0;
    int64_t rounds = 0;

private:
    struct QMat {
        void* data = nullptr;
        int n_in = 0;
        int n_out = 0;
        int ggml_type = 8;  // GGML_TYPE_Q8_0
    };

    struct Layer {
        float* input_ln = nullptr;       // [E]
        float* post_ln = nullptr;        // [E]
        float* attn_conv_base = nullptr; // [2, 2, E]
        float* mlp_conv_base = nullptr;  // [2, 2, E]
        float* q_norm = nullptr;         // [HD]
        float* k_norm = nullptr;         // [HD]
        QMat attn_kproj;                 // [512, E]
        QMat wq;                         // [H*HD, E]
        QMat wk;                         // [H_kv*HD, E]
        QMat wv;                         // [H_kv*HD, E]
        QMat wo;                         // [E, H*HD]
        QMat mlp_kproj;                  // [512, E]
        QMat w_gate;                     // [F, E]
        QMat w_up;                       // [F, E]
        QMat w_down;                     // [E, F]
    };

    void record_inject(const float* const* taps, int n_rows, int row_offset, const int32_t* pos_d, cudaStream_t s);
    void record_draft(const int32_t* anchor_d, const int32_t* pos_d, cudaStream_t s, bool sampled = false);
    void apply_mm(const QMat& m, const float* x_f32, float* y, int ncols, cudaStream_t s);
    void apply_mm_q8(const QMat& m, float* y, int ncols, cudaStream_t s);

    bool loaded_ = false;
    int device_ = -1;
    const NativeEmbed* embed_ = nullptr;
    const NativeHead* head_ = nullptr;

    // Model hyperparameters (from config.json)
    int n_layers_ = 5;
    int E_ = 2048;
    int F_ = 6144;
    int H_ = 16;
    int H_kv_ = 2;
    int HD_ = 128;
    int window_ = 2048;
    int ring_len_ = 2112;
    int block_size_ = 8;
    int conv_group_ = 16;
    int sel_rank_ = 256;
    int mask_token_id_ = 248077;
    int vocab_size_ = 248320;
    float rms_eps_ = 1e-6f;
    float rope_theta_ = 10000000.0f;

    int tap_mode_ = 0;  // 0 = attn_in_next, 1 = attn_in_cur
    int tap_layers_[kTaps] = {20, 24, 28, 32, 36};

    // Weights
    QMat fc_proj_[kTaps];
    float* hidden_norm_ = nullptr;  // [E]
    float* out_norm_ = nullptr;     // [E]
    QMat sel_hidden_;               // [256, E]
    uint16_t* pred_codebook_ = nullptr;  // [vocab, 256] BF16
    uint16_t* succ_codebook_ = nullptr;  // [vocab, 256] BF16
    // Pass 2 (opt-in TALUS_Q4_DFLASH_DV=<int32 token-id file>, e.g. the MTP draft vocab): the draft head's rows for a
    // token subset, gathered once from the target head (same GGUF blocks, so the subset logits equal the full head's).
    int32_t* dvocab_ = nullptr;     // [n_dvocab_] subset index -> token id
    void* dhead_ = nullptr;         // [n_dvocab_ rows of head_->row_bytes()]
    int n_dvocab_ = 0;              // 0 = the full head
    int dhead_type_ = -1;           // GGUF type of dhead_ (the target head's; Q4_0 with TALUS_Q4_DFLASH_DV_Q4=1)
    Layer layers_[kMaxLayers];

    // KV rings [n_layers_]
    float* k_ring_[kMaxLayers] = {};
    float* v_ring_[kMaxLayers] = {};

    // Tap buffers
    float* verify_taps_[kTaps] = {};
    float* prefill_taps_[kTaps] = {};
    int prefill_tap_cap_ = 0;

    // Scratch buffers
    float* ctx_part_[kTaps] = {};
    float* ctx_vec_ = nullptr;
    float* x_ = nullptr;
    float* h_q_ = nullptr;
    float* conv_out_ = nullptr;
    float* dyn_w_ = nullptr;
    float* q_ = nullptr;
    float* k_ = nullptr;
    float* v_ = nullptr;
    float* att_ = nullptr;
    float* att_part_ = nullptr;
    float* g_ = nullptr;
    float* u_ = nullptr;
    float* s_buf_ = nullptr;
    float* ffn_out_ = nullptr;
    void* x_q8_ = nullptr;
    float* logits_ = nullptr;
    float* trans_gate_ = nullptr;
    int32_t* block_tok_ = nullptr;
    int32_t* cand_id_ = nullptr;
    float* cand_u_ = nullptr;
    float* chain_sc_ = nullptr;
    int32_t* out_d_ = nullptr;
    int32_t* anchor_d_ = nullptr;
    int32_t* pos_d_ = nullptr;
    int32_t* inj_pos_d_ = nullptr;
    int32_t* lo_d_ = nullptr;        // [1] draft attention's lowest visible position (ring_lo_)
    int64_t ring_lo_ = 0, ring_hi_ = 0;   // the ring holds this conversation's rows [ring_lo_, ring_hi_)
    std::vector<int32_t> followed_;       // the token sequence rows [0, ring_hi_) were computed from (note_followed)
    bool followed_ok_ = false;
    void note_inject(int64_t a, int64_t b) {
        if (a > ring_hi_ || a < ring_lo_) ring_lo_ = a;   // not contiguous with what the ring holds: start over at a
        ring_hi_ = b;
    }

    // Pinned host staging
    int32_t* h_stage_ = nullptr;  // [0]=inj_pos, [1]=draft_pos, [2]=anchor, [3..10]=out_drafts
    float* h_score_ = nullptr;    // [8]

    // Stream, event, and captured HIP graphs
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_sync_ = nullptr;
    cudaGraphExec_t inject_exec_[kBlockSize + 1] = {};
    cudaGraphExec_t draft_exec_ = nullptr;

    // Pass 2 sampled path
    bool prob_env_ = false;          // TALUS_Q4_DFLASH_PROB=1
    bool prob_on_ = false;           // this request drafts by sampling
    float* tau_d_ = nullptr;         // [1] draft temperature
    uint32_t* seed_d_ = nullptr;     // [1]
    uint32_t* ctr_d_ = nullptr;      // [1] the anchor position of the round
    float* q_d_ = nullptr;           // [7 * 16]
    int32_t* h_cand_ = nullptr;      // pinned [8 * 16]
    float* h_qd_ = nullptr;          // pinned [7 * 16] the drafts' q over their candidates
    float* h_samp_ = nullptr;        // pinned [1] tau
    uint32_t* h_samp_u_ = nullptr;   // pinned [2] seed, ctr
    std::vector<int32_t> spec_q_;    // [7 * kSpecQStride]
    cudaGraphExec_t draft_exec_q_ = nullptr;
};

}  // namespace strata::core
