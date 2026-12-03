# Looped Qwen3.8-Flash-Next (`--loop-adapter`)

**Status: compiles for gfx1151 and runs; numerics not yet checked against a reference.** Built with
TheRock ROCm 7.14.1 (the Talus release pins 10.2.0), engine plus `talus-cli` / `talus-server`. A first run on a
Strix Halo box (128 GB) is in [First GPU run](#first-gpu-run): both adapters load and give coherent text, spec
decoding is exact with the loop on, and stock output is byte-identical to v0.1.9. The GDN value-head order
(checklist item 1) is settled offline: the default reorder matches the reference math exactly, and Strata's port
applies the GDN LoRAs in the wrong order ([Value-head order](#value-head-order-settled)). Quality has not been
measured against the reference model end to end.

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

Both adapters have the same v3 layout (863 FP32 tensors) and core `[16, 32)`. Only the small JSON sidecars and
safetensors headers were read. The weights were not downloaded or loaded.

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

The load line prints the adapter's device MiB, including its FP32 weights and fixed scratch. Strata measured about
268 MiB at T=2. The memory grows with:

- the extra QSA K/V, 4 × (T-1) layers at `--max-context` (around 64 MiB per layer at 262K, per `session.cpp`);
- the extra GDN state, 12 × (T-1) layers at about 3.2 MiB each;
- the prompt chunk's checkpoints. At `--prefill auto:16384` they take 2 GiB, but the chunk planner sees them and
  picks a smaller chunk when memory is short.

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
  order, which is wrong ([Value-head order](#value-head-order-settled)).

### Not ported

- Strata's cyclic multi-GPU itinerary.
- DFlash2 taps and bridges (Talus's Flash-Next path has neither).
- The vLLM plugin.
- LoopCD's thinking-token gating and outlier masking from the reference. Omega is 0 by default, so this only
  matters with `--loop-cd-omega`.

## First GPU run

Strix Halo (gfx1151, 128 GB), TheRock ROCm 7.14.1, UD-IQ4_XS, the shipped Flash-Next arguments with
`--max-context 65536` (MTP `--spec 5`, suffix drafter on). Speed is decode tok/s, streaming, temperature 0, thinking
off, `max_tokens` 700, one warm-up, median of 3; "code" is an LRU-cache module prompt, "prose" a 300-word
explanation.

| Run | Code tok/s | Prose tok/s | TTFT (s) |
|---|---|---|---|
| v0.1.9 (upstream build) | 68.2 | 49.9 | 0.32 / 0.26 |
| this branch, no adapter | 68.1 | 49.8 | 0.32 / 0.26 |
| T=2, sliderforthewin (Titus) adapter | 51.9 | 37.8 | 0.49 / 0.40 |
| T=2, alesha adapter | 53.8 | 35.4 | 0.49 / 0.40 |

For comparison, Strata's port measured 51.3 / 37.3 (Titus) and 48.2 / 36.6 (alesha) on the same box and prompts.

What passed:

- **Build** (item 2): clean for gfx1151; only the usual ignored-`hipError_t` warnings.
- **Stock parity** (item 3): without `--loop-adapter`, greedy output on both bench prompts is byte-identical to the
  upstream v0.1.9 build, at the same speed.
- **Load** (item 4): both adapters load with `core=[16,32) coda=8 hooks=210 vheads=tiled`, 273.1 MiB on device,
  854 tensors read, 9 DFlash bridge tensors ignored, 0 unread.
- **Coherence** (item 5, partly): short chat and ~800-token answers are coherent for both adapters.
- **Spec decoding** (item 6, partly): with the Titus adapter, greedy output with MTP plus suffix drafting is
  byte-identical to a run with no drafter (`--spec 2` without `--mtp`, `--suffix-draft 0`, `TALUS_COPY=0`; the
  native pack refuses `--spec 0`). One-token decode with the loop on runs at 21.4 tok/s.
- **Rust bypass** (item 7, partly): the "conversation state stays in C++" line appears.
- **Memory**: about 79.7 GB of GTT in use with an adapter loaded (77.0 GB stock) and 33 GiB `MemAvailable` (35
  stock); the memory guard never fired.

Still open:

- **Value-head order** (item 1): settled offline, see below. On the GPU, the default (`tiled`) and
  `TALUS_LOOP_VHEAD_ORDER=asis` gave different, equally coherent text.
- Prompt-path BLAS against decode logits, `STRATA_COMMIT_BATCH=0`, `--spec-split`, conversation SAVE/RESTORE, long
  context, T>2 and ring sizes at T=8 (items 5-10).
- TTFT is 0.49 s against Strata's 0.19 s with the loop on (and 0.32 s for stock Talus here); see
  [TTFT](#ttft).

## Value-head order (settled)

The adapters were trained on the Hugging Face checkpoint. There a GDN layer's 48 value heads are **grouped** by key
head: value head `v` reads key head `v / 3`. llama.cpp's converter (`_LinearAttentionVReorderBase._reorder_v_heads`
in `conversion/qwen.py`, which the `qwen4exp` converter inherits) stores them **tiled** in the GGUF: slot
`t = r * 16 + k` holds HF head `k * 3 + r`, and the kernels pair value head `t` with key head `t % 16`. It permutes
the V block of `in_proj_qkv`, `in_proj_z`, `in_proj_a` / `in_proj_b`, `A_log`, `dt_bias`, the V channels of
`conv1d`, and the input columns of `out_proj`. A LoRA trained on HF weights therefore has to be permuted the same
way before it is added to GGUF-order activations. `loop_adapter.cu` does this by default (`vhead_reorder`).

`tools/loop_vhead_check.py --cache DIR` checks this without the full model. It fetches about 200 MB by HTTP range:
layer 16's GDN tensors from the pinned UD-IQ4_XS GGUF, the same tensors from the BF16 checkpoint, and both adapters'
`core_steps.0` LoRAs. Its output:

| Check (layer 16) | As-is (HF order) | Tiled (converter order) |
|---|---|---|
| GGUF `ssm_dt.bias` vs HF `dt_bias`, max abs diff | 6.29 | 0 |
| GGUF `ssm_a` vs `-exp(A_log)`, max abs diff | 47.2 | 8.6e-7 |
| GGUF `ssm_alpha` / `ssm_beta` vs `in_proj_a` / `in_proj_b`, max abs diff | 0.38 / 0.45 | 0 / 0 |
| GGUF Q8_0 `attn_gate` / V rows of `attn_qkv` / `ssm_out` columns, correlation with HF | 0.07 / 0.04 / 0.04 | 1.0000 |

It then runs one GDN layer over 12 random tokens: the HF math (grouped heads, LoRA as trained) is the reference, and
the engine's math (tiled weights, key head `v % 16`) gets the LoRA either reordered or as-is. Relative error of the
layer output:

| Adapter | LoRA's own effect | Reordered, exact weights | As-is, exact weights | Reordered, Q8_0 GGUF | As-is, Q8_0 GGUF |
|---|---|---|---|---|---|
| alesha | 3.20e-2 | 3.1e-15 | 3.28e-2 | 1.41e-2 | 3.58e-2 |
| sliderforthewin | 3.20e-2 | 3.1e-15 | 3.28e-2 | 1.41e-2 | 3.58e-2 |

With the reorder the layer is exact (1.41e-2 is the Q8_0 quantization error with no LoRA at all). As-is, the error
is as large as the LoRA's whole effect on that layer. The script also confirms that `vhead_tiled()` is the
converter's permutation. The QSA `q_proj` / `k_proj` / `v_proj` / `o_proj` (layer 19), the router and the shared
expert (layer 16) are stored in HF order, so their LoRAs need no reorder.

### Strata's port applies the GDN LoRAs in HF order

In [alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) at `aebf1cf`:

- `engine/src/kernels/cuda/loop_adapter.cu:619-669` (`upload_folded_lora`) uploads `lora_a` and the gated `lora_b`
  as stored, for every target including the GDN ones (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`,
  `out_proj`, lines 602-606);
- the engine's GDN kernels run in the GGUF's tiled order, for example `engine/src/kernels/cuda/native_gdn.cu:55`,
  `fused_gdn.cu:36` and `verify_kernels.cu:272` (`q_head = head % h_k`);
- `docs/GDN_CONTRACT.md:10` says so itself: value head `vh` uses key head `vh % HK`, "NOT `vh / 3`; FLA groups the
  other way, an adapter is needed".

So in Strata's port, the LoRA rows of 46 of the 48 value heads (all but heads 0 and 47, the permutation's only
fixed points) land on the wrong head in every GDN layer of the core and coda. The
`out_proj` columns are permuted the same way. The fix is the one in this branch: permute the B rows of the V-headed
targets and the A columns of `out_proj` with the converter's permutation at load time. Strata's measured quality
(and the vLLM plugin's, which runs HF order and is unaffected) should be compared after that fix.

## TTFT

Both TTFT figures (0.32 s stock, 0.49 s looped) are for prompts of about 40-60 tokens. Talus reads a prompt segment
of at most `--short-read` tokens (default 64) through **verify windows** (`read_windows` in `generate.cpp`; the Rust
host picks it in `qwen4exp/engine.rs` when `to - at <= short_read`), not through the prompt path. The looped prompt
path's choices (BLAS from 64 rows, the Rust P2 prompt path turned off) therefore do not apply to the bench prompts.
What does:

- **The C++ verifier instead of Rust's.** With the adapter, the Rust R2V hooks decline and every window, including
  the prompt windows, runs the C++ `record_window` graph.
- **64 layer steps instead of 48** per window (+33 %), plus the workspace entry and the cross-pass mixer.
- **The LoRA kernels on 32-row windows.** Verify windows always use the fixed-order token-tiled LoRA kernels (no
  BLAS), so decode stays bit-identical across window widths. They are cheap at decode widths (≤8 rows) but scale
  with rows, and a prompt window is 32 rows.
- **Fast paths that are off on LoRA'd layers** (fused GDN `ab` path, the fused swiglu-q8_1 shared expert when a down
  LoRA applies).

The window graphs are captured once per width and cached (`exec_[T]`), so recapture is not the cause.

**Measured** (second GPU run; `STRATA_TRACE=1` per-segment times, median of 3, the 34-token chat prompt):

| Run | How the prompt is read | 27-token segment | 6-token segment | Prompt total | TTFT code / prose |
|---|---|---|---|---|---|
| stock | verify windows, `--spec 5` | 165 ms | 55 ms | 228 ms | 0.34 / 0.27 s |
| Titus T=2 | verify windows, `--spec 5` | 231 ms | 80 ms | 368 ms | 0.51 / 0.43 s |
| stock | verify windows, `--spec 16 --mtp-max-t 5` | 187 ms | 55 ms | 250 ms | 0.37 / 0.29 s |
| Titus T=2 | verify windows, `--spec 16 --mtp-max-t 5` | 268 ms | 80 ms | 400 ms | 0.56 / 0.46 s |
| stock | prompt path, `--short-read 0` | 361 ms | 206 ms | 577 ms | 0.63 / 0.62 s |
| Titus T=2 | prompt path, `--short-read 0` | 487 ms | 280 ms | 870 ms | 0.95 / 0.93 s |

(The profiling env costs about 5 % of decode speed; the first run's numbers are the clean ones.)

What this shows:

- **TTFT is the prompt read.** A short prompt is read as verify windows `--spec` tokens wide, in two segments
  (the turn checkpoint splits it at the last user turn), so 34 tokens take 8 windows.
- **Each looped window costs 1.40-1.45x a stock one**, a little more than decode (1.31x): the 16 extra layer steps
  (1.33x) plus the LoRA kernels, the entry and mixer, and the C++ verifier in place of Rust's R2V. The extra 140 ms
  is this ratio applied to the stock read, not a separate fixed cost.
- **Wider windows do not help.** A window's cost grows with its rows (each row brings its own experts), so 16-wide
  windows are slower than 5-wide.
- **The prompt path is worse** for short prompts in both builds (about 200 ms of fixed cost per segment).
- **Stock Talus is already slower than Strata's looped TTFT** (0.27-0.34 s against 0.19 s). Most of the gap to
  Strata is therefore in how Talus reads a short prompt, not in the loop.

Proposed fixes, in order of payoff:

1. Find out how Strata reaches 0.19 s, which is less than Talus's stock prompt read: compare its per-request
   prompt log (tokens reused and read, read time) on the same bench. If its bench requests reuse a cached prefix
   and Talus's do not (`0 reused` in every Talus request here), the gap is the prompt cache, not the read.
2. Make the turn checkpoint split cheaper for short prompts: the 6-token tail costs a full extra window round
   (55 ms stock, 80 ms looped).
3. Shave the looped window's overhead above the 1.33x layer ratio (about 30-40 ms per prompt): batch the five GDN
   LoRA A-products of a layer into one launch, and fuse the entry and mixer launches.

## What a first GPU run must check

Work through these in order. Each item includes the cheapest way to check it.

1. **GDN value-head order (settled offline; see [Value-head order](#value-head-order-settled)).** Talus's GDN kernels map value head v to key head
   `v % HK` (tiled), as llama.cpp's v-head reorder lays out the GGUF. The adapters were trained on the HF
   checkpoint, which groups value heads by key head (`v / R`). The loader therefore reorders the LoRA rows of
   qkv's V block, z, a and b, and the input columns of `out` (`vhead_reorder` in `loop_adapter.cu`). Strata's
   port did not reorder.
   - Done: `tools/loop_vhead_check.py` shows the reorder is exact on layer 16 and as-is is not. The QSA projections,
     the router and the shared expert are in HF order in the GGUF (no reorder needed).
   - Still worth doing: an end-to-end comparison against the vLLM reference plugin (top-1 agreement, KLD).
2. **It builds.** Check that `loop_adapter.cu` compiles for gfx1151, that `strata_kernels` links hipBLAS, and that
   `rocblas_sgemm` is used on hipBLAS 0.x.
3. **Stock behaviour is unchanged.** Without `--loop-adapter`, compare greedy output and logits on a fixed prompt
   against v0.1.9. They should be byte-identical, and tok/s should be within noise.
4. **The adapter loads.** Check the load line: T, core `[16,32)`, `hooks=`, `vheads=tiled`, MiB, and `0 unread`
   apart from the DFlash bridges. Run it for both adapters.
5. **Looped greedy output is sane.** Use T=2 on a short prompt. Then compare prompt-path logits (BLAS, ≥64 rows)
   against decode logits on the same tokens, `TALUS_LOOP_BLAS=0` versus `1`.
6. **Spec decoding stays correct with the loop on.** Compare greedy output with `--spec 5` (MTP + suffix) against
   `--spec 0`. It should be the same text. Also try `STRATA_COMMIT_BATCH=0` (the per-layer commit) against the
   default, the split window (`--spec-split`) and one-token windows.
7. **The Rust bypass works.** Confirm the "conversation state stays in C++" line appears. Confirm that conversation
   checkpoints, parking and SAVE/RESTORE round-trip with the extra slots (the carve check in
   `conversation_state.cpp` now allows them).
8. **Memory.** Run `--expert-cache auto` with a long `--max-context`. Check that the printed budget includes the
   adapter and that nothing OOMs. Watch the prompt chunk the planner picks.
9. **Performance.** Strata measured T=2 at 51 tok/s on code on Strix Halo, against about 74 for stock Talus. Things
   to profile:
   - the extra 16 layers per token, which are inherent;
   - the token-tiled LoRA kernels, which are latency-bound at decode;
   - the C++ fallback of the Rust plane;
   - the fast paths turned off on LoRA'd layers.
   One possible speed-up is to batch the five GDN LoRA A-products into one launch (they share the input).
10. **Expert ring sizes.** `flag_sets_` is now 2×160×2 entries. Check that the ring stamps (`sidx * G + grp + 1`)
    and the device plan's skip words behave with 160 steps (T=8).

## Effort left

About one to two days on the GPU:

- an end-to-end check against a reference (vLLM plugin or a quality eval): half a day to a day;
- TTFT: the 15-minute profile in [TTFT](#ttft), then a fix;
- the remaining spec-decoding, conversation-state and long-context checks: half a day;
- performance work (decode is at Strata's level; TTFT and the LoRA kernels are open-ended).

## Credits

- [alesha-pro/Strata `feat/looped-qwen4exp`](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp): the
  looped adapter engine port this is based on (MIT).
- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and
  [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next): the looped architecture and the
  merged adapter (MIT).
- [Niko1221/Strata](https://github.com/Niko1221/Strata) and Talus: the engine (MIT).
