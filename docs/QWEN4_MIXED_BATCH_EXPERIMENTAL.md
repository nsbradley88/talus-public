# Several clients at once on Qwen4-35B-A3B (experimental, off by default)

By default the server runs **one request at a time** and queues the rest. The experimental mixed-batch mode lets the
Qwen4-35B-A3B engine keep up to N conversations open and decode them **together**: each verify window carries rows for
every active client, so the weights are read once per window for all of them.

Mixed-batch serving is part of the release's `talus-server`, the one server every model uses (it is built with the Qwen4
feature, which includes it), but it stays inactive unless a run config sets `"experimental_batch": true`. Without that key
the server starts the engine exactly as before: with batching off, the request lines it sends the engine and the outputs
were byte-identical to the previous release's on Qwen4-35B-A3B. The default `talus-cli` and the default kernel library do
not contain it. It has been tested only with the Qwen4-35B-A3B engine and is refused for other models: with
`"experimental_batch"` set (or a batch flag on the command line) and an engine other than `bin/qwen4/talus-cli`, the server
does not start and says why.

## Turning it on

In the run config (`talus-server --config <file>`):

```json
"experimental_batch": true,
"n_parallel": 2,
"batch_mtp": true
```

| key | meaning |
| --- | --- |
| `experimental_batch` | the switch. Without it `n_parallel` is ignored and the engine starts exactly as before (a llama.cpp-style config that carries `n_parallel` does **not** turn batching on). |
| `n_parallel` | batch slots, 1-8 (values above 8 are clamped). Tested: 2 and 4. |
| `batch_mtp` | each slot drafts with the MTP head (recommended; up to 2 drafts per slot by default). |
| `batch_prefill_slice` | optional: prompt tokens read between two batch windows (default 1024 in batch mode), so a long prompt does not freeze the clients that are decoding. |

On the command line, `--parallel N` / `-np N` / `--batch N` / `--slots N`, `--batch-mtp` and `--batch-prefill-slice N`
do the same and imply `experimental_batch`.

## Which drafter

Batching works with every drafter: the default DFlash2 drafter, the MTP drafter, and no drafter. It is off unless a run
config sets `"experimental_batch": true`, and refused for models other than Qwen4-35B-A3B. What it gives depends on the
drafter (measured on a 128 GB Strix Halo):

| drafter | 1 client alone | 2 clients, total¹ | 4 clients, total¹ |
|---|---|---|---|
| MTP | 104 tok/s | 118 tok/s (+14 %) | 143 tok/s (+38 %) |
| DFlash2 (default) | 119 tok/s | 76 tok/s (-36 %) | 109 tok/s (-9 %) |

¹ total tok/s: all tokens generated over the wall time from the first request's start to the last request's end, so
time to first token is included.

With DFlash2 the batch slots decode without drafts (DFlash2 drafts only while one request runs alone), so total
throughput drops. What batching buys there is latency: a second client starts within about half a second instead of
waiting for the first to finish. With MTP each slot keeps its drafts, and total throughput rises. **If you turn batching
on to serve several clients, select the MTP drafter** (talus setup's MTP choice): with the default DFlash2 drafter,
batching lowers total throughput.

Output: greedy answers are unchanged by batching in our tests, except where a conversation resumes at a different point
and a near-tie token flips. Seeded sampled answers in a multi-turn conversation can differ with batching on from
batching off, because each slot drafts and splits its work differently. Both are equally accurate; see
[Reproducibility](ARCHITECTURE.md#reproducibility).

Memory: every slot holds a full session at the configured `--max-context`. With the shipped 262,144-token context and 4
slots, MemAvailable stayed at or above 59.8 GiB during a 10-minute soak on a 128 GB Strix Halo.

## What batches and what runs alone

| request | how it runs |
| --- | --- |
| greedy (temperature 0) | batched. Each client gets the same text it would get alone (checked: 15/15 per slot at 2 and 4 clients, arriving together or staggered). |
| sampled **without** a seed | batched. |
| sampled **with** a seed (temperature > 0 and `seed` ≥ 0) | **runs alone** on the single-client path, so the same seed and request always give the same text (as without batching). The other clients pause while it decodes. |
| a request with an image | **runs alone**: it waits until the clients that are decoding have finished, then runs on the single-client path. Its answer is the single-client answer and the other clients are unaffected. Time to first token grows by the time the batch needs to drain (6.7 s with 2 clients, 12.6 s with 4 in our test). |
| `logprobs`, `json_schema`, repeat / frequency / presence penalties | run on the single-client path, as before. |

When only one client is active, its request runs on the single-client path; when a second arrives, the running request
moves into a batch slot and back again when it is alone (its text does not change).

## Known limits

- Seeded sampled requests and image requests are exclusive (above). Letting them batch needs per-slot position tables
  (images) and a batch sampler that reproduces the single-client sampler (seeded).
- Tested at 2 and 4 slots only.
- The server logs `T21-U50 WARNING: continuation leg ... re-read N generated tokens through the prompt path` if a
  request that moved between the single-client path and a batch slot had to re-read its own output through the prompt
  path (output could then differ from the single-client text). It should never appear; report it if it does.

## What was checked

Per-slot greedy identity (frozen panel, 15 requests) at 2 and 4 clients; seeded repeatability beside other clients (6/6
in 5 arrangements); image answer and the clients beside it; cancelling one client mid-stream (its slot is freed, the
others unchanged); a request that reaches the context limit (16,376 of 16,384, `finish_reason` length) beside a greedy
client; a 10-minute soak with 6 client threads at 4 slots (172 requests, 0 dropped, 0 of 96 checked outputs changed);
with batching off, request lines to the engine byte-identical to the build without batching and outputs identical.
