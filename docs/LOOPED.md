# Looped qwen4exp: Qwen3.8-Flash-Next and Qwen4-35B-A3B (`--loop-adapter`)

**Status: experimental.** It builds for gfx1151 and runs on Strix Halo. Stock behaviour without
`--loop-adapter` is unchanged (greedy output byte-identical to the base release), speculative decoding stays exact
with the loop on, and the published Flash-Next and Qwen4-35B-A3B adapters load and give coherent text. Logits have not
been compared against the reference implementation end to end; for Qwen4 a small reasoning check is in
[Qwen4-35B-A3B](#qwen4-35b-a3b). [What has been checked](#what-has-been-checked) lists the evidence and
what is still open.

This branch ports the looped recurrent-core adapter from
[alesha-pro's Strata fork](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) (branch
`feat/looped-qwen4exp`, commit `aebf1cf`, engine 0.1.70) into Talus for Qwen3.8-Flash-Next (`qwen4exp`), and runs Qwen4-35B-A3B's adapters on the same code
([Qwen4-35B-A3B](#qwen4-35b-a3b)). The
looped architecture comes from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and
[jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next). Both projects are MIT licensed.

Without `--loop-adapter` the engine runs the stock path. Every hook first checks `loop_adapter().loaded()`, and the
stock state sizes, schedules and graphs are unchanged.

## Flags

| Flag | Meaning |
|---|---|
| `--loop-adapter FILE` | The adapter checkpoint (`.safetensors`, format version 3). Its sibling `.json` (same stem) is read too when present. |
| `--loop-passes N\|off` | Core passes T, 1..8. Default 2. `1` is the reference's matched control ("T=1 (coda on)", loopedqwen-next's `control_t1`): one pass, the core layers carry the pass-slot (0, 0) LoRAs and the coda its LoRAs, no entry or mixer. `off` skips loading the adapter, which helps when a preset sets the path. |
| `--loop-cd-omega F` | LoopCD-Hidden weight after the last pass. By default the checkpoint's `loop_cd_omega` is used (0 for the Flash-Next adapters and Titus's Qwen4 one, 0.15 for xupremix's). |
| `--loop-prompt-split on\|off` | [Loop4-HC v3.0](#loop4-hc-v30) only: Prompt-Split (prompt tokens at stock depth, generated tokens at T). Default off (Uniform: both at T). |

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

## Adapters (Qwen3.8-Flash-Next)

Both Flash-Next adapters have the same v3 layout (863 FP32 tensors) and core `[16, 32)`. For Qwen4-35B-A3B see [Qwen4-35B-A3B](#qwen4-35b-a3b).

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
  is per token over all 4 streams (`global`, the v3 default) or per stream when the sidecar says
  `loop_cd_rms_mode: per_stream` (Titus's Qwen4 adapter). Strata used per-stream RMS and always `first`.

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
- LoopCD's thinking-token gating (`loop_cd_thinking`) and outlier masking from the reference. Omega is 0 for the
  Flash-Next adapters and Titus's Qwen4 one, so this only matters with `--loop-cd-omega` or xupremix's adapter.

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
- **After the Qwen4 changes** (`2c063f4`): Titus's Flash-Next adapter at T=2 still loads (`core=[16,32) mixers=16
  hooks=210`) and answers coherently.
- **Value-head order:** checked numerically against the reference math (next section).

Still open: T>3, prompt-path BLAS against decode logits, `STRATA_COMMIT_BATCH=0`, `--spec-split`, the expert ring
at T=8, `--expert-cache auto` with a long `--max-context`, and conversation parking (items 5-10 below).

## Qwen4-35B-A3B

Qwen4-35B-A3B ([QWEN4_35B_A3B.md](QWEN4_35B_A3B.md)) is the same `qwen4exp` architecture at a smaller shape, so the
loop runs on the same code with the shape-1 kernel library. The loader and the schedule read every width from the
GGUF (n_embd 2048, hc_dim 8192, 32 GDN value heads over 16 key heads, 16 query heads, 256 experts, shared expert 512,
40 layers); nothing in the loop was Flash-Next-specific beyond messages.

### Adapters

| Adapter | File | What it has |
|---|---|---|
| [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (Titus, MIT) | `ckpt_best_alesha_v3.safetensors` + `.json` (revision `7b08957`) | 730 tensors, step 40 (phase A). Core 12..28, trained T 3 (`T_max` 3), workspace entry + 4 cross-pass mixers (before layers 15, 19, 23, 27, fed from the previous pass's core exit). Every LoRA B is zero, so only the entry and the mixers act. Sidecar: `s_hat_mode` `rms_match`, `delta_rms_match` true, LoopCD omega 0 with ref `first`, `per_stream` RMS. Titus's [scorecard](https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SCORECARD_QWEN4_35B.md) has the quality numbers. |
| [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B) (Apache-2.0; also supported) | `ckpt_final.safetensors` + `.json` (revision `563e1c1`) | 854 tensors, alesha's v3 forms: a mixer on all 16 core steps and trained LoRAs on every target (core per pass, coda on layers 28..35), trained T 4, LoopCD omega 0.15 ref `prev` (global RMS). No `T_max` (no slot cap). |

Not supported: Strata v0.2.27's own `Qwen4-35B-A3B-Loop.safetensors`
([strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata), format
`strata_dual_coda_loop_v1`, Niko1221/Strata `engine/src/q4lite/q4_loop.*`). It is another design, not a v3 export: no
workspace entry (an extra pass starts from the anchor), a mixer `h += sigmoid(gate) * up(silu(down(rms(m_prev - h) *
(1 + norm))))` (rank 56, one RMS over all streams) before every core layer, LoRAs (r128, scale 0.25) on the token
mixer's and the MoE block's outputs instead of the projections, at most T=3, and coda LoRAs on layers 28..39 in two
variants (`universal` / `compact`, by pack quant) whose delta is scaled per layer by `meta.cd_omega` only on tokens
from the first `</think>` on. Supporting it needs those hooks in verify and prefill plus a per-token `</think>`
flag that survives spec windows, rewinds and the conversation cache.

Coda LoRA `i` sits on layer `core_end + i` (28..35 here), as in loopedqwen-next's `model.py` and its vLLM plugin. The
xupremix card says "32..39"; the code says otherwise, and on Flash-Next both readings coincide (32..39).

### Titus's forms

loopedqwen-next's exports name the forms they were trained with in the sidecar's `loop_config`; the loader reads
them, and a sidecar without them keeps alesha's v3 forms (what loopedqwen-next's own v3 reader assumes):

| Key | alesha v3 (default) | Titus | What changes |
|---|---|---|---|
| mixers | one per core step | `mixer_layers` (the steps with `core_steps.i.mixer.*` tensors; the sidecar list must match) | `run_cross_pass_mixer` only on those steps |
| `s_hat_mode` | `mul_ref_rms`: `ns * rms(anchor)` | `rms_match`: `ns * rms(anchor) / rms(ns)` | entry |
| `delta_rms_match` | false: `gm * delta`, `dk * x + g * delta` | true: `tanh(gm) * delta * rms(anchor) / rms(delta)`; mixer `tanh(dk) * x + tanh(g) * delta * rms(x) / rms(delta)` | entry and mixers (every RMS per stream; tanh folded into the gates at load) |
| `loop_cd_rms_mode` | `global` (per token, all streams) | `per_stream` | LoopCD |
| `mixer_source` | `core_exit` | `core_exit` | anything else is refused |

The RMS-matched forms run as delta (BLAS or the fixed-order kernels) plus one per-(stream, row) combine kernel
(`stream_combine_kernel`). LoRAs whose B is all zero are not uploaded, so Titus's adapter costs no LoRA work (`hooks=0
(342 all-zero LoRAs skipped)` at T=3) and the fused fast paths stay on.

### What has been checked (Qwen4)

On Strix Halo (gfx1151), Qwen4-35B-A3B UD-IQ4_XS with the QWEN4_35B_A3B.md arguments (MTP + draft vocab, int8 KV,
262144 context), 2026-12-04:

- **Load:** Titus's adapter: `T=3 (trained 3) core=[12,28) coda=8 mixers=4 hooks=0 (342 all-zero LoRAs skipped) t_max=3
  s_hat=rms_match delta_rms=1 cd_ref=first cd_rms=per_stream vheads=tiled; 64.6 MiB on device; 730 tensors read, 0
  unread`. xupremix's: `T=2 (trained 4) core=[12,28) coda=8 mixers=16 hooks=210 s_hat=mul_ref_rms delta_rms=0
  cd_omega=0.150 cd_ref=prev cd_rms=global; 215.2 MiB; 854 read, 0 unread`.
- **Value-head order:** `tools/loop_vhead_check.py --model qwen4` (layer 12, Unsloth's Q8_0 GGUF, the BF16
  checkpoint, xupremix's LoRAs): the GGUF's F32 GDN tensors equal the checkpoint's exactly after the tiled
  permutation (`ssm_dt.bias` 0, `ssm_a` 4.8e-7) and not before; the reordered LoRA matches the HF math to 2.5e-15,
  as-is is off by 2.5e-2 (the LoRA's whole effect).
- **Stock parity:** without the adapter, greedy output on four fixed prompts is byte-identical to the build before
  the loop changes, at the same speed.
- **Speculative decoding:** with the loop on (Titus T=3, xupremix T=2), greedy output with MTP drafting is
  byte-identical to a run with no drafter (`SPEC=off`) on all four prompts.
- **Prompt path:** `TALUS_LOOP_BLAS=0` (fixed-order kernels) against hipBLAS: identical greedy output on three
  prompts; on the 675-token prompt the two part at a near-tie 264 characters into the answer (last-bit
  differences, as expected).
- **LoopCD:** omega 0.15 changes the output (Titus: ref `first`, per-stream RMS; xupremix: ref `prev`, global) and
  stays coherent.
- **T=1 control** (xupremix): coherent.
- **Reasoning effort:** `reasoning_effort` medium works with the loop on.
- **Regressions:** after the Titus-form changes, xupremix T=2, stock Qwen4 and looped Flash-Next T=2 give
  byte-identical greedy output to the build before them.

Open for Qwen4: an end-to-end logit comparison against loopedqwen-next's vLLM plugin; a quality measurement on
this engine; xupremix's `loop_cd_thinking` (LoopCD only in thinking mode) is not honoured, LoopCD
applies to every request when omega is not 0.

## Loop4-HC v3.0

[0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) (Apache-2.0,
revision `4799cbc`) is a third adapter format for Qwen4-35B-A3B, supported next to Titus's and xupremix's. It was
asked for in [Niko1221/Strata#8347](https://github.com/Niko1221/Strata/issues/8347) (gmoroz); a port to Strata's
`strata-q4-lite` ([aiordanescu/Strata `qwen4-titus-loop`](https://github.com/aiordanescu/Strata/tree/qwen4-titus-loop))
uses the same bridge kernels file (`src/kernels/cuda/loop4hc_bridge.cuh` here).

```
--loop-adapter loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors --loop-passes 3 [--loop-prompt-split on]
```

The loader knows the format by its sidecar's `"version": "loop4-hc-v3.0-zero-lora"` (the `.json` beside the
`.safetensors`; FP32 or BF16 file, both have SHA-256s on the card). It checks the sidecar against the model (layers,
hidden size, streams, experts, core range, mixer layers inside the core, `query_dim` 64, `rms_eps` 1e-6, LoRA ranks
all 0) and every tensor against the format: a missing, unexpected or wrong-shaped tensor is refused by name. Load line:
`Loop4-HC v3.0 T=3 (trained 4) core=[12,28) entry rank 128, mixers after 15,19,23,27 (rank 128), query 64, Uniform
(prompt and generation T), cd_omega=0.000; 88.9 MiB on device; 76 tensors checked and read, 0 unread`.

### What runs

The same skeleton as Titus's adapter (core layers 12..27 run T times, 4 hyper-connection streams of 2048, own GDN
and QSA state per pass, no LoRAs), with other bridges. Both are softmax depth attention over the pass **history**,
per token and per stream:

- **Workspace entry** before extra pass p: candidates `[a, rms_match(s_0, a), ..., rms_match(s_{p-1}, a)]`, `a` the
  anchor (the residual entering layer 12), `s_k` pass k's core exit.
- **Cross-pass mixers after layers 15, 19, 23 and 27** (not before, as Titus's): candidates `[x, rms_match(m_0, x),
  ...]`, `x` the layer's output on pass p, `m_k` its output on pass k. Pass k's core exit is layer 27's output after
  its mixer.
- Each: `q = unit(base) q_proj + q_pass_emb[p-1] + q_rem_emb[T-1-p]`, `k_j = unit(C_j) k_proj` (per stream, 2048 -> 64),
  `alpha = softmax(q.k / 8 + slot bias)` (anchor / self bias, then `slot_bias`), `s = sum alpha_j C_j`; then
  `delta = B (A [norm_s(s) | norm_a(a)])` (entry, rank 128) or `B (A norm(s))` (mixer), and
  `out = base + tanh(g_open | g_state) * (s - base) + tanh(g_mix | gamma) * delta * rms(base) / rms(delta)`. Every
  norm is a per-stream RMSNorm with `(1 + w)`, every RMS per (token, stream), eps 1e-6, all FP32. The gates' base +
  pass + remaining-pass terms, the query offsets and the slot biases are folded per pass at load (slots clamped to
  `max_trained_passes - 1` = 3 rows, as `vllm_loop4hc` does).
- LoopCD (`--loop-cd-omega`, 0.15 on the card for reasoning) extrapolates the last exit away from pass 0's, RMS-matched
  per stream: Talus's existing LoopCD with reference `first` and per-stream RMS.

So every token keeps, per extra pass, its anchor and every earlier pass's output at the kept steps (the four mixer
layers; layer 27's is also the core exit): `1 + 4 * (T - 1)` FP32 checkpoint rows (9 at T=3) where Titus's adapter
keeps 3. The verify window's arena and the prompt chunk carve them (`loop_ckpt_slots()`), and the chunk planner sees
them. The depth attention is `loop4hc_bridge.cuh` (fixed-order kernels: tiles of 8 rows read `q_proj` / `k_proj` once;
`q.k_j` is computed as `unit(C_j) . (k_proj q)`); the low-rank products are the v3 path's (hipBLAS from 64 rows, the
fixed-order kernels below); one combine kernel finishes each bridge.

### Uniform and Prompt-Split

- **Uniform T=3** (default): prompt and generated tokens all run the loop.
- **Prompt-Split** (`--loop-prompt-split on`, `T_prompt=1 -> T_gen=3`): as `vllm_loop4hc` (`LOOP4HC_PROMPT_SPLIT=1`)
  does it. A prompt token still runs every pass, so each pass's KV and GDN state advances, but with the bridges off:
  an extra pass starts from the anchor and has no mixers, and the coda reads pass 0's exit (so the prompt's logits,
  including the one that picks the first generated token, are the stock model's). On a fresh prompt every pass's
  state is then exactly pass 0's (the reference's MLX runner forks pass 0's caches for this; the exl3 runner runs the
  passes from the anchor as here). Generated tokens run the full loop over those states. The prompt path knows
  every row is a prompt row; a verify window reads one device flag per row, written at staging (a row whose position
  is below the request's prompt length, `loop_set_prompt_end`, is a prompt row), so one captured graph serves both
  kinds of row, and a window can hold both.
- Not the same in the three reference runners: `vllm_loop4hc` puts the last prompt token in the prefill (stock depth);
  its exl3 and MLX runners prefill `prompt[:-1]` and run the last prompt token as a decode step, with the bridges.
  Talus follows vLLM (the card's evaluation path). Talus itself reads a prompt up to its next-to-last token and
  feeds the last one as row 0 of the first decode window (with the first drafts behind it), which is why the flags are
  per row: that row is a prompt row and runs at stock depth, so the first generated token is the stock model's.
- A later turn of a conversation reuses the cached state of the earlier turns, generated tokens included (as vLLM's
  prefix cache does); its new prompt tokens are read in Prompt-Split mode over those states.
- The mode is a start option here (Talus has no per-request loop settings). A slot SAVE file records the format and
  the mode (`loop4hc`, `loop_prompt_split` in the session fingerprint), so a file saved in one mode is refused by an
  engine in the other.

### What has been checked (Loop4-HC)

On Strix Halo (gfx1151), Qwen4-35B-A3B UD-IQ4_XS with the QWEN4_35B_A3B.md arguments (MTP + draft vocab, int8 KV,
262144 context), the FP32 sidecar, 2026-12-06.

- **Kernel parity** (`tools/loop4hc/`): `make_parity_case.py` builds a random Loop4-HC sidecar (every gate, embedding
  and bias random, so every term shows) and computes reference outputs with the adapter's own `loop4hc/modules.py`
  (`fetch_reference.sh` pins it); `run_parity.sh` runs them through the engine's loader and `loop4hc_bridge` (entry
  and the four mixers, K = 2, 3, 4, at 3 rows (fixed kernels) and 80 rows (hipBLAS)). 30 of 30 within 1e-3 of the
  bridge's effect, worst 5.0e-6; Prompt-Split rows give the base back bit for bit and leave the other rows' bits
  alone. The same harness built with `-DLOOP4HC_BREAK_FOR_TEST` (one wrong slot bias) fails 30 of 30 (worst 0.40).
- **Loader**: a missing (`workspace_entry.q_rem_emb`), unexpected (`cross_pass_mixers.19.unexpected_bias`) and
  wrong-shaped (`cross_pass_mixers.23.k_proj [4, 2048, 32]`) tensor are each refused, by name.
- **Regressions**: stock Qwen4 (no adapter) and Titus's adapter at T=3 give byte-identical greedy output to the
  build before the Loop4-HC changes on the four probe prompts, at the same speed.
- **T=1 = stock**: Loop4-HC at `--loop-passes 1` is checked and left unloaded; byte-identical to stock.
- **Speculative decoding**: Uniform T=3 and Prompt-Split T=3 with MTP drafting are byte-identical to `SPEC=off`.
- **Coherence**: code, prose, a short reasoning answer, a 675-token prompt summary, `reasoning_effort` medium, in both modes; LoopCD 0.15 changes the text and stays coherent.
- **Prompt-Split**: each answer starts exactly as stock's does (the first generated token is the stock model's), then
  departs from it.
- **Prompt cache**: a second turn reads only its new tokens (159 reused, 31 read) and an exact resend gives the same
  answer, in both modes; a slot file saved under Uniform is refused by a Prompt-Split engine ("config fingerprint
  differs"), and each mode restores its own.
- **Long prompts**: ~2.3K and ~37K-token prompts with a fact in the middle: found in every mode.
Prompt-Split reads prompts only a little faster than Uniform, because the prompt still runs every pass (only the
bridges are skipped), as in `vllm_loop4hc`. Forking pass 0's state into the other passes instead (what the MLX
runner does) would read a fresh prompt at stock speed; it is not done here because it is exact only on a fresh
context, not on a later turn whose cached passes hold generated tokens.

Not checked: an end-to-end logit comparison against `vllm_loop4hc`; T other than 3 on the model (the kernels are
checked at K up to 4); the BF16 sidecar on the model; LoopCD's effect on quality; quality in general beyond coherence.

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
- [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B): the Loop4-HC v3.0
  adapter and its reference math (`loop4hc/modules.py`, `vllm_loop4hc`; Apache-2.0); gmoroz asked for it in
  [Niko1221/Strata#8347](https://github.com/Niko1221/Strata/issues/8347).
- [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (Jason Titus, MIT)
  and [xupremix/Looped-Qwen4-35B-A3B](https://huggingface.co/xupremix/Looped-Qwen4-35B-A3B) (Apache-2.0): the Qwen4-35B-A3B
  adapters.
