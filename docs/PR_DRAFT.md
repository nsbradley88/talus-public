<!-- Draft of the PR text. Not part of the change: delete this file from the branch before opening the PR
     (its measured numbers would trip tools/check_claims.py). Sections marked TODO are filled after the last GPU check. -->

# Looped Qwen3.8-Flash-Next: `--loop-adapter` / `--loop-passes` (experimental)

## What this adds

Support for the looped recurrent-core adapters for Qwen3.8-Flash-Next (`qwen4exp`): layers 16-31 run T times
(`--loop-passes`, 2..8) with low-rank LoRAs, a gated workspace entry and a cross-pass mixer, plus LoRAs on 8 coda
layers. Ported from [alesha-pro's Strata fork](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp)
(`feat/looped-qwen4exp`, `aebf1cf`); the architecture and the merged adapter come from
[jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next). Both MIT.

- **Engine (C++/HIP):** adapter loader and validation, the looped schedule, LoRA / entry / mixer kernels
  (`src/kernels/cuda/loop_adapter.cu`), hooks in the prompt path, the verify window (MTP and suffix drafting) and
  the shared expert; extra GDN/QSA state slots for the repeated core.
- **Memory:** the adapter's device memory, the extra state slots and the prompt-path checkpoints are counted by the
  session sizing, the prompt-chunk planner, the verifier arena and the expert-cache auto budget, so the resident
  budget and the memory guard see them.
- **Rust host:** `talus-server` passes `--loop-adapter`, `--loop-passes` and `--loop-cd-omega` through. With an
  adapter loaded, the Rust data-plane hooks for prefill, verify and conversation state decline, so the C++ paths
  (which carry the loop) run; the Rust pack/expert loading is unchanged.
- **Docs and tools:** `docs/LOOPED.md` (flags, adapters, design, what has been checked, open items) and
  `tools/loop_vhead_check.py`.

Without `--loop-adapter` nothing changes: every hook checks that an adapter is loaded first.

## Flags

| Flag | Meaning |
|---|---|
| `--loop-adapter FILE` | v3 adapter checkpoint (`.safetensors`, sibling `.json` read when present) |
| `--loop-passes N\|off` | core passes T, 2..8 (default 2); `off` skips the adapter |
| `--loop-cd-omega F` | LoopCD-Hidden weight (default: the checkpoint's, 0 for both published adapters) |

Same names as Strata's. One GPU only: the engine refuses the adapter with `--batch`, `--layer-split` and
`--peer-device`.

## Adapters

- [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (trained
  with 4 passes)
- [sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)
  (merged from jasontitus/loopedqwen-next, trained with 2 passes)

## Correctness evidence

Strix Halo (gfx1151, 128 GB), ROCm TheRock 7.14.1 (not the release's pinned 10.2.0 nightly), Unsloth UD-IQ4_XS at
the pinned commit, the shipped Flash-Next arguments with `--max-context 65536`.

- **Stock unchanged:** without an adapter, greedy output on the code and prose bench prompts is byte-identical to
  a v0.1.9 build from the same toolchain, at the same speed.
- **Speculative decoding exact with the loop on:** greedy output with MTP + suffix drafting equals a run with no
  drafter (`--spec 2`, no `--mtp`, `--suffix-draft 0`, `TALUS_COPY=0`), on both prompts.
- **GDN value-head order:** the GGUF stores GDN value heads tiled (llama.cpp's `_reorder_v_heads`), the adapters are
  trained in HF's grouped order, so the loader permutes the GDN LoRAs. `tools/loop_vhead_check.py` (numpy, ~200 MB
  by HTTP range) shows, on layer 16:
  - `ssm_dt.bias`, `ssm_a`, `ssm_alpha`, `ssm_beta` equal the BF16 checkpoint's exactly after the permutation
    (max abs diff 0, 8.6e-7, 0, 0) and not before it (6.29, 47.2, 0.38, 0.45);
  - one GDN layer with the reordered LoRA matches the HF math to 3e-15 relative error (exact weights; 1.4e-2 with
    the Q8_0 weights, which is the quantization error with no LoRA). With the LoRA as-is the error is 3.3e-2, as
    large as the LoRA's whole effect on the layer (3.2e-2). Same for both adapters.
  - QSA projections, router and shared expert are in HF order in the GGUF (no permutation needed).
  Strata's port uploads the GDN LoRAs unpermuted (`engine/src/kernels/cuda/loop_adapter.cu:619-669` at
  `aebf1cf`) while its kernels use the tiled order, so there 46 of 48 value heads get another head's LoRA rows.
- **Load:** both adapters: `core=[16,32) coda=8 hooks=210`, 273.1 MiB on device, every tensor used except the 9
  DFlash bridge tensors (Talus's Flash-Next path has no DFlash drafter).
- **Coherence:** short chat and ~800-token answers are coherent with both adapters at T=2.
- TODO (final GPU check): conversation reuse and SAVE/RESTORE against cold re-reads, a ~32K-token prompt, T=3.

## Speed and memory

Decode tok/s, streaming, temperature 0, thinking off, `max_tokens` 700, one warm-up, median of 3.

| Run | Code | Prose | TTFT code / prose |
|---|---|---|---|
| v0.1.9 (same toolchain) | 68.2 | 49.9 | 0.32 / 0.26 s |
| this PR, no adapter | 68.1 | 49.8 | 0.32 / 0.26 s |
| this PR, T=2, sliderforthewin | 51.9 | 37.8 | 0.49 / 0.40 s |
| this PR, T=2, alesha | 53.8 | 35.4 | 0.49 / 0.40 s |
| Strata port, T=2, sliderforthewin (same box) | 51.3 | 37.3 | 0.19 s |
| Strata port, T=2, alesha (same box) | 48.2 | 36.6 | 0.19 s |
| TODO: this PR, T=3, both adapters | | | |

GTT in use: 77.0 GB stock, 79.7 GB with an adapter; `MemAvailable` 35 / 33 GiB while serving.

**TTFT.** For short prompts Talus reads the prompt through verify windows (`--short-read`, default 64 tokens), and
the turn checkpoint splits a chat prompt in two segments. The 34-token prose prompt is read in 228 ms stock and
368 ms looped: each looped window costs 1.40-1.45x a stock one (64 layer steps instead of 48, the LoRA kernels, the
C++ verifier in place of the Rust one). Wider windows (`--spec 16 --mtp-max-t 5`) and `--short-read 0` are slower in
both builds. Stock Talus's own short-prompt read is already above Strata's looped TTFT; making the checkpoint split
cheaper for short prompts would help both and is left for a separate PR.

## Not tested / known limits

- Quality against the reference implementation end to end (top-1 agreement / KLD against the vLLM plugin, or an
  eval) has not been measured.
- TODO after the final GPU check: what remains of conversation SAVE/RESTORE, long context, T>2.
- Not run: `STRATA_COMMIT_BATCH=0`, `--spec-split`, prompt-path BLAS against decode logits, T=8 (expert ring),
  `--expert-cache auto` with a long `--max-context`, the pinned ROCm 10.2.0 nightly.
- Single GPU only; no DFlash2 bridges; LoopCD's thinking-token gating is not ported (omega is 0 by default).

## Checks

- `cargo fmt --check` and `cargo clippy --workspace --all-targets -D warnings`: pass. TODO: full `./rust/ci.sh`.
- `tools/check_claims.py check`: `docs/LOOPED.md` adds no figures (the check already fails on the base branch's
  README / RESULTS / MODELS figures).

## Credits

- [alesha-pro/Strata `feat/looped-qwen4exp`](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp): the
  engine port this is based on.
- [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) and
  [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next): the looped architecture and the
  merged adapter.
