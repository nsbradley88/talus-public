#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(STRATA_GEOMETRY_QWEN4_35B)
#include "strata/core/geometry.hpp"
#include "strata/kernels/q4p_qsa_tile_attn.hpp"
#include <algorithm>
#endif

namespace strata::program {

#if defined(STRATA_GEOMETRY_QWEN4_35B)
// q4-prefill (lead 2026-12-05): the Qwen4 prompt cuts (root / last turn / message) must not change the prompt path's
// arithmetic, so a served cold read equals the --prompt-cache 0 read the quality gate scored, bit for bit.  The serve
// loops read each part [a, b) between cuts with chunks of min(M, b - a rounded up to 256) from a (M = the --prefill chunk),
// i.e. one chunk when b - a <= M, else M-chunks and a rest of (b - a) % M.  The C3 prompt path computes every row of a chunk
// of 128+ tokens the same way whatever the chunk's other rows, as long as the chunk starts on the 4-query grid of its
// prompt attention (q4p_qsa_tile_attn); a chunk under 128 tokens (STRATA_PREFILL_STREAM_MIN) runs the FP16 experts, whose
// per-expert GEMMs depend on the chunk's rows, and a part of <= --short-read tokens goes through the verify windows.
// So the served chunks must be the cold read's chunks, or pieces of them that start on the grid and hold 128+ tokens:
//   - every cut on the grid (kQwen4CutGrain), every part >= kQwen4MinPart, and a part longer than M with a rest of 0 or
//     >= kQwen4MinPart;
//   - when the cold read itself ends in a short chunk ((N - from) % M in 1..127), the last cut on the M-grid from `from`, so
//     that chunk is read exactly as cold.
// A root / last-turn / message cut moves down to the largest position that satisfies all of it, or is dropped; a pin (the
// client's own) and a reread position (STRATA_CKPT_REREAD, a diagnostic) are kept as they are.  The reference prompt path
// (STRATA_Q4_PREFILL_REFERENCE=1) has no such grain (its FP16 experts change with any split): it keeps no template cut.
// The rule lives in qwen4exp/state.rs (q4_finalize_cuts) as well, for the Rust serve loop; tests/q4_cuts_test.cpp and the
// state.rs tests check both against the same cases (waves/qwen4/prefill/q4cuts).
inline constexpr int64_t kQwen4CutGrain = 4;
inline constexpr int64_t kQwen4MinPart = 128;
static_assert(kQwen4CutGrain % strata::kernels::kQ4pTileQ == 0, "a cut on the grid keeps the 4-query tiles");
static_assert(kQwen4CutGrain % strata::core::kCompiledGeometry.idx_block == 0, "a cut on the grid keeps the indexer blocks");
static_assert(16384 % kQwen4CutGrain == 0 && 4096 % kQwen4CutGrain == 0 && 256 % kQwen4CutGrain == 0,
              "the prompt chunk sizes are on the cut grid");
inline int64_t qwen4_snap_cut(int64_t c) { return c > 0 ? c - c % kQwen4CutGrain : c; }
inline bool qwen4_reference_path() {
    static const bool ref = [] { const char* v = std::getenv("STRATA_Q4_PREFILL_REFERENCE"); return v != nullptr && v[0] == '1'; }();
    return ref;
}
// a part of `len` tokens read in chunks of at most m (m <= 0: one chunk): every chunk 128+ tokens
inline bool qwen4_part_ok(int64_t len, int64_t m) {
    if (len < kQwen4MinPart) return false;
    if (m <= 0 || len <= m) return true;
    const int64_t r = len % m;
    return r == 0 || r >= kQwen4MinPart;
}
// the plan's last part [c, n - 1) of a read from `from`: 128+ chunks, or exactly the cold read's own short last chunk
inline bool qwen4_tail_ok(int64_t c, int64_t from, int64_t end, int64_t m) {
    const int64_t span = end - from;
    if (m > 0 && span > m && span % m != 0 && span % m < kQwen4MinPart) return (c - from) % m == 0;
    return qwen4_part_ok(end - c, m);
}
struct Qwen4Cuts {
    std::vector<int64_t> cuts;   // ascending, in (from, n - 1], the last n - 1 (empty when from >= n - 1)
    int64_t root_at = -1, turn_at = -1, message_at = -1;
};
// The served cut plan of a read [from, n - 1) (see above).  root / turn / message: the template positions (-1 = none),
// moved down or dropped; pin_at / reread_to: kept as given when in (from, n - 1) (a pin is the client's own and already on
// the grid, A'; a reread is a diagnostic); m: the --prefill chunk; reference: STRATA_Q4_PREFILL_REFERENCE=1.
//   pass 1, left to right: a template cut goes to the largest grid point <= it and <= n - 1 - 128 whose part from the
//           previous cut is ok, or is dropped;
//   pass 2, from the last part back: a part that is not ok moves its left cut down (else its right cut), keeping both of
//           that cut's parts ok, or drops it; repeated until no part a template cut bounds is short.
// Idempotent: a plan it returns comes back unchanged.
inline Qwen4Cuts qwen4_finalize_cuts(int64_t root_at, int64_t turn_at, int64_t message_at, int64_t pin_at, int64_t reread_to,
                                     int64_t from, int64_t n, int64_t m, bool reference) {
    const int64_t end = n - 1;
    if (reference) root_at = turn_at = message_at = -1;
    struct Cut { int64_t pos, orig; unsigned kinds; bool fixed; };
    std::vector<Cut> items;
    for (const int64_t f : {pin_at, reread_to})
        if (f > from && f < end) items.push_back({f, f, 0u, true});
    const int64_t movable[3] = {root_at, turn_at, message_at};
    unsigned at_end = 0;   // a template position at n - 1 makes no part: it stays, with its kind
    for (unsigned k = 0; k < 3; ++k) {
        if (movable[k] > from && movable[k] < end) items.push_back({movable[k], movable[k], 1u << k, false});
        if (movable[k] == end && end > from) at_end |= 1u << k;
    }
    std::sort(items.begin(), items.end(), [](const Cut& a, const Cut& b) { return a.orig != b.orig ? a.orig < b.orig : a.fixed > b.fixed; });
    auto ok = [&](int64_t a, int64_t b) { return b == end ? qwen4_tail_ok(a, from, end, m) : qwen4_part_ok(b - a, m); };
    std::vector<Cut> kept;
    int64_t prev = from;
    for (const Cut& it : items) {
        if (!kept.empty() && kept.back().orig == it.orig) {   // one position, several kinds
            kept.back().kinds |= it.kinds;
            continue;
        }
        if (it.fixed) {
            kept.push_back(it);
            prev = it.pos;
            continue;
        }
        for (int64_t c = qwen4_snap_cut(std::min(it.orig, end - kQwen4MinPart)); c >= prev + kQwen4MinPart; c -= kQwen4CutGrain)
            if (qwen4_part_ok(c - prev, m)) {
                kept.push_back({c, it.orig, it.kinds, false});
                prev = c;
                break;
            }
    }
    for (bool changed = true; changed;) {
        changed = false;
        std::vector<int64_t> b{from};
        for (const Cut& c : kept) b.push_back(c.pos);
        b.push_back(end);
        const size_t K = kept.size();
        for (size_t j = K + 1; j-- > 0 && !changed;) {   // part j = [b[j], b[j + 1]); the last one first
            if (ok(b[j], b[j + 1])) continue;
            for (int side = 0; side < 2 && !changed; ++side) {
                if (side == 0 ? j == 0 : j >= K) continue;
                const size_t k = side == 0 ? j - 1 : j;   // the cut: kept[k] at b[k + 1], between b[k] and b[k + 2]
                if (kept[k].fixed) continue;
                const int64_t lo = b[k], hi = b[k + 2];
                int64_t placed = -1;
                for (int64_t c = kept[k].pos - kQwen4CutGrain; c >= lo + kQwen4MinPart; c -= kQwen4CutGrain)
                    if (ok(lo, c) && ok(c, hi)) { placed = c; break; }
                if (placed >= 0) kept[k].pos = placed;
                else kept.erase(kept.begin() + (std::ptrdiff_t) k);
                changed = true;
            }
        }
    }
    Qwen4Cuts out;
    for (const Cut& c : kept) {
        out.cuts.push_back(c.pos);
        if (c.kinds & 1u) out.root_at = c.pos;
        if (c.kinds & 2u) out.turn_at = c.pos;
        if (c.kinds & 4u) out.message_at = c.pos;
    }
    if (end > from) out.cuts.push_back(end);   // nothing left to read: no part at all (the serve loops skip it either way)
    if (at_end & 1u) out.root_at = end;
    if (at_end & 2u) out.turn_at = end;
    if (at_end & 4u) out.message_at = end;
    return out;
}
#endif

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

// talus#60: a checkpoint at the prompt's end (n - 1, the state the reply starts from) for a request whose cuts leave
// none near it.  A hybrid-recurrent model (Flash-Next: GDN layers) resumes only from the live state when it is a strict
// prefix of the next prompt, or from a checkpoint; checkpoints were taken only at turn tokens (and every
// --prompt-cache-every tokens), so a raw /completion prompt without a turn token kept none: the same prompt again, a
// longer one, or a /slots restore of it reused 0 tokens.  Returns n - 1, or -1 when a checkpoint of this request is
// within --short-read tokens of the end already (a chat prompt: its turn checkpoint) or there is no conversation cache.
// `resumed_checkpoint`: the checkpoint this request mounted (0 = none, or it resumed from the live state, which is not
// kept): it counts as near too.  A chat prompt sent again resumes at its turn checkpoint with no turn left to read, and
// an extra checkpoint at n - 1 would move where the next turn of that chat resumes, and so change that turn's output.
inline int64_t prompt_end_checkpoint(int64_t n, int64_t turn_at, int64_t root_at, int64_t message_at, int64_t pin_at,
        int prompt_cache, bool req_ckpt, int64_t short_read, int64_t resumed_checkpoint) {
    const int64_t end = n - 1;
    if (prompt_cache <= 0 || !req_ckpt || end < 1) return -1;
    int64_t nearest = 0;
    for (const int64_t c : {turn_at, root_at, message_at, pin_at, resumed_checkpoint})
        if (c <= end && c > nearest) nearest = c;
    return end - nearest > (short_read > 0 ? short_read : 0) ? end : -1;
}

} // namespace strata::program
