// include/strata/kernels/q4p_qsa_tile_attn.hpp - q4-prefill: the prompt path's QSA attention over tiles of 4
// neighbouring queries for FP16 K/V pools (the default --kv fp16), gfx11 matrix cores, the compiled GQA (opt-in
// STRATA_Q4P_TILE_ATTN=1; rounding-level against qsa_decode_attn_batch, quality-gated).  See the .cu for the design.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// Queries per tile (q4p_qsa_tile_attn.cu TQ): the tiles are counted from each prompt chunk's start, so a chunk that starts
/// off a multiple of it regroups the queries (rounding-level); the Qwen4 prompt cuts are snapped to it (message_boundary.hpp).
inline constexpr int kQ4pTileQ = 4;

/// STRATA_Q4P_TILE_ATTN=1 (read once).
bool q4p_tile_attn_requested();
/// Device scratch bytes for `n_q` queries of `cap` selected cells.
uint64_t q4p_qsa_tile_scratch_bytes(int64_t n_q, int64_t cap);
/// q [n_q, n_head, 256] FP32, FP16 pools (k_pool / v_pool / page_table), ids [n_q, cap] ascending per query, steps
/// [n_q, kStepCount], attn [n_q, n_head, 256].  false: not applicable (not FP16 K/V, another geometry, not gfx11);
/// nothing was launched.
bool q4p_qsa_tile_attn_f16(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* scratch, void* stream);
#if defined(STRATA_GEOMETRY_QWEN4_35B)

/// merge12 P1 (STRATA_Q4P_DENSE_ATTN=1, read once): a chunk's leading rows whose selection is the identity (n_kv within
/// qsa_selection_width) on a dense 8-query kernel - the same bits as q4p_qsa_tile_attn_f16 for those rows, without the
/// selection lists.
bool q4p_dense_attn_requested();
/// How many leading rows of a chunk starting at position `pos0` take the dense kernel: those with pos + 1 <= the
/// selection width, cut to a multiple of kQ4pTileQ when rows remain (they keep the tile path's grouping).
int64_t q4p_dense_rows(int64_t pos0, int64_t n_q, const QsaShapes& s);
/// q [n_q, n_head, 256] FP32 (row 0 at position pos0), FP16 pools, attn [n_q, n_head, 256]; false: not applicable.
/// With out16 (merge12 P1b): the output gate applied in the kernel - out16 [n_q][ld16] FP16 = gate_attn's result for these
/// rows (qf: the [q | gate] rows, n_head x 512 per token; ld16 0 = n_head x 256), attn not written.
bool q4p_qsa_dense_attn_f16(const float* q, const QsaAttnPools& pools, const QsaShapes& s, float* attn, int64_t n_q,
                            int64_t pos0, void* stream, const float* qf = nullptr, uint16_t* out16 = nullptr,
                            int64_t ld16 = 0);

/// Phase 1 Lever 3 (STRATA_Q4P_SPARSE8_ATTN=1 opt-in; unset/0 = the 4-query tile): 8-query sparse attention over FP16 K/V
/// with fused output gate (extends P1 dense_attn_f16 to sparse rows >= 2048 via 8-query union bitmask).
bool q4p_sparse8_attn_requested();
uint64_t q4p_qsa_sparse8_scratch_bytes(int64_t n_q, int64_t cap);
bool q4p_qsa_sparse8_attn_f16(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* scratch, void* stream,
                              const float* qf = nullptr, uint16_t* out16 = nullptr, int64_t ld16 = 0);
#endif  // STRATA_GEOMETRY_QWEN4_35B

}  // namespace strata::kernels
