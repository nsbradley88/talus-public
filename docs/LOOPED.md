# Looped Qwen3.8-Flash-Next (`--loop-adapter`)

**Status: experimental.** It builds for gfx1151 and runs on Strix Halo. Stock behaviour without
`--loop-adapter` is unchanged (greedy output byte-identical to the base release), speculative decoding stays exact
with the loop on, and both published adapters load and give coherent text. Quality has not been measured against
the reference implementation end to end. [What has been checked](#what-has-been-checked) lists the evidence and
what is still open.

**This tree (v2.0.0 base) carries only the adapter loader and the loop kernels** from talus-public#16:
`loop_adapter.{hpp,cu}`, the shared expert's LoRA calls, the `cublasSgemm` compat define, the CMake entry and
`tools/loop_vhead_check.py`. The flags, the hooks into the prompt, verify and conversation-state paths, the extra
state slots and the session binding described below are #16's and are being redone against 2.0 separately, so
`--loop-adapter` is not accepted yet and nothing calls the loader.

This branch ports the looped recurrent-core adapter from
[alesha-pro's Strata fork](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) (branch
`feat/looped-qwen4exp`, commit `aebf1cf`, engine 0.1.70) into Talus for Qwen3.8-Flash-Next (`qwen4exp`). The
looped architecture comes from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and
[jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next). Both projects are MIT licensed.

Without `--loop-adapter` the engine runs the stock path. Every hook first checks `loop_adapter().loaded()`, and the
stock state sizes, schedules and graphs are unchanged.

## Flags

| Flag | Meaning |
|---|---|
| `--loop-adapter FILE` | The adapter checkpoint (`.safetensors`, format version 3). Its sibling `.json` (same stem) is read too when present. |
| `--loop-passes N\|off` | Core passes T, 2..8. Default 2. `off` skips loading the adapter, which helps when a preset sets the path. |
| `--loop-cd-omega F` | LoopCD-Hidden weight after the last pass. By default the checkpoint's `loop_cd_omega` is used; both published checkpoints have 0 (off). |

These names match Strata's. The engine (`src/program/generate.cpp`) parses the flags. `talus-server` passes them
through like its other engine flags (`rust/crates/talus-server/src/config.rs`, `control.rs`), and run configs pass
them in `engine_args`.

The engine refuses the adapter together with `--batch`, `--layer-split` and `--peer-device`, because it runs on
one GPU only. `--pipeline-windows` needs a layer split, so it stays off as well.

Environment knobs, for A/B runs only:

- `TALUS_LOOP_VHEAD_ORDER=asis` keeps the checkpoint's GDN value-head order. The default reorders it to the GGUF's
  order. See [open question 1](#what-a-first-gpu-run-must-check).
- `TALUS_LOOP_BLAS=0` makes the prompt path use the fixed-order kernels for the LoRA, mixer and entry products
  instead of hipBLAS.

## Adapters

Both adapters have the same v3 layout (863 FP32 tensors) and core `[16, 32)`.

| Adapter | File | Sidecar notes |
|---|---|---|
| [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | `ckpt_final.safetensors` + `ckpt_final.json` | `version` 3, `arch` `qwen4_exp`. `loop_config` has core 16..32, trained `num_passes` 4, `max_passes` 8, `t_max` null, ranks 128/128, LoRA r16 with alpha 32, 8 coda layers, per-pass conditioning, and LoopCD omega 0 with ref `prev` and RMS match on. |
| [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (merged, from jasontitus/loopedqwen-next) | `ckpt_final.safetensors` + `.json` | `version` 3. Top-level `T_max` is 9. `loop_config` has trained `num_passes` 2, `max_passes` 8, `hc_count` 4, `hidden_size` 2560 and LoopCD ref `prev`. The safetensors metadata says `format: alesha-v3`. |

The loader checks the following, and any mismatch stops the engine with a message:

- the version (absent or 3) and the arch (`qwen4_exp`);
- `mode` `gated_workspace`;
- the core range against the model;
- `hidden_size` and `hc_count` against the GGUF's geometry;
- every LoRA shape against the model's projections, and each GDN/QSA target against the layer's kind.

It ignores the `dflash_bridges.*` tensors (Talus's Flash-Next path has no DFlash2 drafter) and reports any other tensor it did not
read.

## Design

### What runs

Pass 0 is the stock forward over layers `[0, core_end)`. Each extra pass p = 1..T-1 then runs the core layers
`[core_start, core_end)` again:

- The pass starts with the anchor-grounded workspace entry: a 4-stream grouped FP32 RMSNorm, then an RMS-matched
  interpolation between the anchor and the previous pass's output, then a low-rank gate.
- Each core layer starts with the cross-pass mixer.
- Each core layer's projections carry that pass's pre-folded LoRA:
  - GDN: `qkv`, `z`, `a`, `b` and `out`;
  - QSA: `q`, `k`, `v` and `o`;
  - the MoE router;
  - the shared expert's gate, up and down.

The coda `[core_end, n_layers)` then runs once, with LoRAs on its first 8 layers. LoopCD-Hidden runs on the last
pass's core output when omega is not 0.

The pass gates fold into the LoRA B matrices at load: `b_eff = b * (1 + pass_delta[p] + rem_delta[T-1-p]) *
alpha/rank`. The slots are clamped to `t_max - 2` when the checkpoint has a `t_max` of 2 or more.

### Where the code is

| Part | File |
|---|---|
| Loader, kernels, schedule | `include/strata/kernels/loop_adapter.hpp`, `src/kernels/cuda/loop_adapter.cu` |
| State slots | `src/core/session.cpp` (`session_bytes`, `session_init`), `src/core/conversation_state.cpp` (carve check) |
| Decode / verify window | `src/core/verify.cpp`, `include/strata/core/verify.hpp` |
| Shared expert LoRAs (verify) | `src/kernels/cuda/shared_expert.cu` |
| Prompt path | `src/prefill/prefill.cpp` |
| Flags, load, refusals | `src/program/generate.cpp` |
| Rust data-plane bypass | `verify.cpp`, `mtp.cpp`, `prefill.cpp`, `src/program/qwen4exp_r2v.cpp`, `generate.cpp` |
| hipBLAS-0.x compat | `include/strata/hip_compat/cublas_v2.h` (`cublasSgemm`) |

### Schedule and state

`build_loop_schedule` lists the window's steps. Each step names its physical layer, its pass, and the GDN or QSA
state slot it uses. Without an adapter the schedule has one step per layer with the stock ordinals.

Each extra pass gets its own GDN recurrent and conv state and its own QSA K/V and indexer state. These slots are
carved after the base slots, so every existing loop over `gdn_alloc` / `qsa_alloc` also covers them:
`session_zero`, snapshots, conversation checkpoints, parking and KV residency.

A slot SAVE file holds the extra passes' state too, so it is bound to the loop: with an adapter loaded, the adapter
file and its sidecar are model inputs of the session fingerprint, and T, the core range, `cd_omega`, the LoopCD
reference and RMS match and the value-head order are config switches. A file saved under another adapter, other
loop settings or no adapter is refused on RESTORE (files written before this binding are refused as well). Without
an adapter nothing is added, so stock fingerprints are unchanged. `TALUS_SAVE_PROFILE=1` logs where a save on this
(C++) path spends its time.

The base weights, the VRAM expert cache and the RAM experts are shared by every pass.

The verify window records one captured graph over the schedule:

- The host's expert-pool loop gets a step-to-physical-layer map (`Verifier::step_layer`), so the expert ring
  counts steps, not layers.
- The commit graph replays every slot. The GDN batch is still one launch, because the slots are contiguous. The
  QSA indexer batch goes in launches of up to 16 slots.

Spec decoding stays exact by construction. The MTP drafter and the suffix drafter only propose tokens. The
verify window computes the looped model's logits for every proposed row and commits the kept rows' state for all
passes.

### Talus's Rust data plane is bypassed when the adapter is loaded

Talus normally runs parts of Flash-Next in Rust: P2 (prompt path), P3 (window recorder), P4 (verify and MTP host
plane), R2 (prompt setup), R2V (Verifier init and MTP load) and P5 (conversation state). None of them know the
loop's schedule.

With the adapter loaded, each hook declines and the C++ body runs. Those bodies are Talus's A/B paths over the
same kernels.

P5 has a second reason to stay in C++: `TK_QWEN4EXP_P5_MAX_QSA` is 32, but T=8 needs 12 + 4×7 = 40 QSA states.
`tk_qwen4exp_p5_register_hooks` returns -1, and the Rust side logs "conversation state stays in C++". This
behaves like `TALUS_FN_CONV_CPP=1`, and no ABI changed.

P1 (weights, expert cache, resident budget) still runs in Rust.

### Talus fast paths that are off on LoRA'd layers only

The verify window turns off the following fast paths, because each would bypass a LoRA hook:

- `STRATA_DF_BRANCH` side streams on a layer with LoRAs;
- the fused conv + a/b kernel when a/b have LoRAs;
- the LFUSE shared-gate ride-along when the router has a LoRA;
- the fused SwiGLU-q8_1 when the shared down projection has a LoRA;
- `STRATA_FUSE_HEAD_GR` while looped.

The prompt path writes R unfused at the loop's checkpoint steps, because the entry or mixer reads R before the
next norm. It also skips the KV prefetch, which assumes layer-ordered QSA slots.

All other layers keep the tuned kernels.

### Memory, and how Talus budgets it

The adapter loads in `generate.cpp` right after the control vector and before anything is sized. That way every
memory decision sees it:

- `session_bytes` and `session_init` count the extra slots;
- `Prefill::bytes_needed*` and `carve` count three `T × 10240` FP32 checkpoints (R_anchor, R_mprev, R_m0);
- the Verifier's arena counts its checkpoints and the a/b scratch;
- `--expert-cache auto` and the resident budget (`--resident-budget-gib`, clamped against MemAvailable) measure
  free memory after all of that.

The load line prints the adapter's device MiB, including its FP32 weights and fixed scratch. The memory grows
with:

- the extra QSA K/V: four QSA layers per extra pass, each sized for `--max-context` like a stock QSA layer;
- the extra GDN state: twelve GDN layers per extra pass, each the size of a stock layer's recurrent state;
- the prompt chunk's three FP32 checkpoints (`T × hc_dim` each). The chunk planner sees them and picks a smaller
  chunk when memory is short.

### Numerics

- LoRA, mixer and entry math is FP32. Training ran in bf16 (`fp32_lora_eval` false), so expect small
  differences.
- Decode and verify always use fixed-order kernels, so a row's result does not depend on the window size and
  nothing BLAS-related is captured into a graph. The prompt path uses hipBLAS SGEMM from 64 rows
  (`kLoopBlasMinTok`). Prompt and decode can therefore differ in the last bits.
- The LoopCD reference follows the checkpoint (`prev` = the previous pass's output, `first` = pass 0's). The RMS
  is per token over all 4 streams, as in the reference implementation. Strata used per-stream RMS and always
  `first`.

### Fixes over Strata's port

- Strata's sidecar parser read only top-level keys and ignored v3's `loop_config`. Its defaults happen to match
  the core range, but `t_max` defaulted to 3, which clamped the pass gates wrongly for T≥3. This loader reads
  `loop_config`, then `T_max` / `t_max`, and treats null as no cap.
- LoopCD: see Numerics above.
- The kernels are token-tiled (8 rows per block). Strata's mixer re-read about 640 MB of weights per 8-row window.
- Each LoRA target has its own scratch, so the shared-expert side stream cannot race the main stream.
- GDN value-head order: the GDN LoRAs are permuted to the GGUF's tiled head order; Strata's port leaves them in HF
  order, which is wrong ([Value-head order](#value-head-order)).

### Not ported

- Strata's cyclic multi-GPU itinerary.
- DFlash2 taps and bridges (Talus's Flash-Next path has neither).
- The vLLM plugin.
- LoopCD's thinking-token gating and outlier masking from the reference. Omega is 0 by default, so this only
  matters with `--loop-cd-omega`.

## What has been checked

On Strix Halo (gfx1151) with the shipped Flash-Next arguments (MTP drafting and the suffix drafter on):

- **Build:** clean for gfx1151; the Rust workspace passes `cargo fmt --check` and `clippy -D warnings`.
- **Stock parity:** without `--loop-adapter`, greedy output on fixed prompts is byte-identical to the base release
  build, at the same speed.
- **Load:** both adapters load (`core=[16,32) coda=8 hooks=210 vheads=tiled`, every tensor used apart from the
  DFlash bridges).
- **Coherence:** short chat and long answers are coherent with both adapters at T=2.
- **Speculative decoding:** with the loop on, greedy output with MTP plus suffix drafting is byte-identical to a run
  with no drafter (`--spec 2` without `--mtp`, `--suffix-draft 0`, `TALUS_COPY=0`; a native pack needs
  `--spec` of at least 2).
- **Rust bypass and conversation state:** the "conversation state stays in C++" line appears. Multi-turn chat
  reuses the prompt cache, an exact resend gives the same answer, and slot SAVE/RESTORE round-trips (the restored
  conversation is reused on the next turn and matches a cold read), and a file from another loop setup is refused.
  A later turn read warm can differ from the same conversation read cold
  in one go, exactly as in stock runs (the prompt is split at other points).
- **Long context:** a ~32K-token prompt is read and answered correctly (a fact buried in it is retrieved) with the
  loop on, within the memory guard.
- **T=3:** both adapters load (`hooks=350`) and give coherent short and long answers.
- **Value-head order:** checked numerically against the reference math (next section).

Still open: T>3, prompt-path BLAS against decode logits, `STRATA_COMMIT_BATCH=0`, `--spec-split`, the expert ring
at T=8, `--expert-cache auto` with a long `--max-context`, and conversation parking (items 5-10 below).

## Value-head order

The adapters were trained on the Hugging Face checkpoint. There a GDN layer's 48 value heads are **grouped** by key
head: value head `v` reads key head `v / 3`. llama.cpp's converter (`_LinearAttentionVReorderBase._reorder_v_heads`
in `conversion/qwen.py`, which the `qwen4exp` converter inherits) stores them **tiled** in the GGUF: slot
`t = r * 16 + k` holds HF head `k * 3 + r`, and the kernels pair value head `t` with key head `t % 16`. It permutes
the V block of `in_proj_qkv`, `in_proj_z`, `in_proj_a` / `in_proj_b`, `A_log`, `dt_bias`, the V channels of
`conv1d`, and the input columns of `out_proj`. A LoRA trained on HF weights therefore has to be permuted the same
way before it is added to GGUF-order activations. `loop_adapter.cu` does this by default (`vhead_reorder`;
`TALUS_LOOP_VHEAD_ORDER=asis` turns it off).

`tools/loop_vhead_check.py --cache DIR` checks this without the full model (numpy; it fetches layer 16's GDN tensors
from the pinned GGUF and the BF16 checkpoint, and both adapters' first core-step LoRAs, by HTTP range):

- the GGUF's F32 GDN tensors (`ssm_dt.bias`, `ssm_a`, `ssm_alpha`, `ssm_beta`) equal the checkpoint's exactly
  after the converter's permutation and not before it, and the Q8_0 ones correlate fully only after it;
- one GDN layer run the engine's way (tiled weights, key head `v % 16`) with the reordered LoRA matches the HF math
  with the LoRA as trained to float rounding; with the LoRA as-is, the error is as large as the LoRA's whole effect
  on the layer;
- `vhead_tiled()` is the converter's permutation.

The QSA projections, the router and the shared expert are stored in HF order, so their LoRAs are used as stored.

Strata's port ([alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) at `aebf1cf`)
uploads every LoRA as stored (`upload_folded_lora`, `engine/src/kernels/cuda/loop_adapter.cu:619-669`) while its
GDN kernels use the tiled order (`native_gdn.cu:55`, `fused_gdn.cu:36`, `verify_kernels.cu:272`; its
`docs/GDN_CONTRACT.md:10` notes that the HF order needs an adapter). There, the GDN LoRA rows of 46 of the 48 value
heads (all but heads 0 and 47, the permutation's fixed points) land on another head.

## TTFT

A prompt segment of at most `--short-read` tokens (default 64) is read through **verify windows** `--spec` tokens
wide (`read_windows` in `generate.cpp`), not through the prompt path, and the turn checkpoint splits a chat prompt
at its last user turn. For short prompts TTFT is therefore a handful of verify windows. With the adapter, each
window costs somewhat more than the layer ratio alone (64 steps instead of 48) because of:

- the C++ verifier in place of Rust's R2V (the Rust hooks decline with the adapter loaded);
- the LoRA kernels, the workspace entry and the cross-pass mixer;
- fast paths that are off on LoRA'd layers (the fused GDN `ab` path, the fused swiglu-q8_1 shared expert when a
  down LoRA applies).

Profiling (`STRATA_TRACE=1`) showed that wider windows and `--short-read 0` both make short prompts slower, in
stock and looped runs alike, and that the window graphs are captured once per width (no recapture). Reducing the
cost of the checkpoint split for short prompts would help stock and looped runs equally and is left for a separate
change. Loop-specific savings: batch the five GDN LoRA A-products of a layer into one launch, and fuse the entry and
mixer launches.

## Checklist

The checks behind the summary above, with the cheapest way to run each.

1. **GDN value-head order (done; see [Value-head order](#value-head-order)).** Talus's GDN kernels map value head v to key head
   `v % HK` (tiled), as llama.cpp's v-head reorder lays out the GGUF. The adapters were trained on the HF
   checkpoint, which groups value heads by key head (`v / R`). The loader therefore reorders the LoRA rows of
   qkv's V block, z, a and b, and the input columns of `out` (`vhead_reorder` in `loop_adapter.cu`). Strata's
   port did not reorder.
   - `tools/loop_vhead_check.py` shows the reorder is exact on layer 16 and as-is is not.
   - Still worth doing: an end-to-end comparison against the vLLM reference plugin (top-1 agreement, KLD).
2. **It builds (done).** Check that `loop_adapter.cu` compiles for gfx1151, that `strata_kernels` links hipBLAS, and that
   `rocblas_sgemm` is used on hipBLAS 0.x.
3. **Stock behaviour is unchanged (done).** Without `--loop-adapter`, compare greedy output and logits on a fixed prompt
   against v0.1.9. They should be byte-identical, and tok/s should be within noise.
4. **The adapter loads (done).** Check the load line: T, core `[16,32)`, `hooks=`, `vheads=tiled`, MiB, and `0 unread`
   apart from the DFlash bridges. Run it for both adapters.
5. **Looped greedy output is sane.** Use T=2 on a short prompt. Then compare prompt-path logits (BLAS, ≥64 rows)
   against decode logits on the same tokens, `TALUS_LOOP_BLAS=0` versus `1`.
6. **Spec decoding stays correct with the loop on (done for MTP + suffix drafting).** Greedy output with `--spec 5`
   matches a run with no drafter. Also try `STRATA_COMMIT_BATCH=0` (the per-layer commit) against the
   default, the split window (`--spec-split`) and one-token windows.
7. **The Rust bypass works (done, apart from parking).** Confirm the "conversation state stays in C++" line appears. Confirm that conversation
   checkpoints, parking and SAVE/RESTORE round-trip with the extra slots (the carve check in
   `conversation_state.cpp` now allows them).
8. **Memory.** Run `--expert-cache auto` with a long `--max-context`. Check that the printed budget includes the
   adapter and that nothing OOMs. Watch the prompt chunk the planner picks.
9. **Performance.** Decode at T=2 is on par with Strata's port. Things to profile:
   - the extra 16 layers per token, which are inherent;
   - the token-tiled LoRA kernels, which are latency-bound at decode;
   - the C++ fallback of the Rust plane;
   - the fast paths turned off on LoRA'd layers.
   One possible speed-up is to batch the five GDN LoRA A-products into one launch (they share the input).
10. **Expert ring sizes.** `flag_sets_` is now 2×160×2 entries. Check that the ring stamps (`sidx * G + grp + 1`)
    and the device plan's skip words behave with 160 steps (T=8).

## Credits

- [alesha-pro/Strata `feat/looped-qwen4exp`](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp): the
  looped adapter engine port this is based on (MIT).
- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and
  [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next): the looped architecture and the
  merged adapter (MIT).
- [Niko1221/Strata](https://github.com/Niko1221/Strata) and Talus: the engine (MIT).
