# DuckLLM: expert prefetching for Qwen3-235B-A22B on llama.cpp

Branch `duckllm` (git worktree of `/scratch/pathak.shr/llama.cpp` at `/scratch/pathak.shr/duckllm`, own `build/`).
DuckLLM scripts and analysis live in `duckllm/`. Logs: `/scratch/pathak.shr/logs/duckllm_*`.
llama.cpp is MIT licensed (LICENSE untouched); the DuckLLM changes are layered on top of upstream commit 9f0e5098a.

## Status

- [ ] Step 1: is prefetching worth it (in progress)
- [ ] Step 2: narration-aware warm
- [ ] Step 3: in-graph next-layer prefetch

## Step 1: predictor accuracy

### Setup

- Model: Qwen3-235B-A22B (94 MoE layers, 128 experts, top-8). One expert (gate+up+down) is 10.1 MiB (Q4_K down)
  or 11.7 MiB (Q6_K down), so a token touches 752 experts, about 7.8 GiB.
- Metrics per (token, layer): the predictor outputs k experts from information available before they are needed;
  precision = hits/k, recall = hits/8.
- **The metric that matters is miss coverage.** A prefetch only helps if the expert would otherwise be a cache miss.
  So every predictor is also scored against a per-layer LRU slice of the cache (10%, 25% or 50% of each layer's
  experts): "miss-cov" is the share of the LRU's misses that the prediction contains, and "waste" is the number of
  predicted experts that are neither cached nor used (bandwidth spent for nothing).

### (a) temporal and (b) frequency-window predictors

Trace `trace_py_lru.bin` (Qwen3-235B-A22B-Instruct-2507, DuckyCode-style prompt, 511 decode tokens); the old-model
trace `trace_235b_flask.bin` (1023 tokens) gives the same picture within a few points.
Reproduce: `python3 duckllm/predictors.py /scratch/pathak.shr/logs/duckllm_step1/trace_py_lru.bin`

| predictor | k | precision | recall | LRU 10%: miss-cov / waste exp/tok | LRU 25% | LRU 50% |
|---|---|---|---|---|---|---|
| temporal (prev token) | 8 | 0.446 | 0.446 | 0.0% / 0 | 0.0% / 0 | 0.0% / 0 |
| window 8 tokens | 8 | 0.417 | 0.417 | 10.4% / 156 | 0.0% / 1 | 0.0% / 0 |
| window 32 | 16 | 0.273 | 0.547 | 29.7% / 748 | 10.0% / 249 | 0.6% / 4 |
| window 128 | 32 | 0.186 | 0.745 | 57.6% / 1950 | 37.7% / 972 | 11.4% / 94 |
| EWMA (half-life 16) | 8 | 0.403 | 0.403 | 16.0% / 254 | 3.0% / 50 | 0.1% / 0 |
| EWMA (half-life 16) | 32 | 0.190 | 0.762 | 54.8% / 1837 | 25.3% / 677 | 1.8% / 10 |
| oracle: in-sample frequency | 32 | 0.187 | 0.749 | 60.2% / 1987 | 44.4% / 1103 | 20.7% / 196 |

LRU miss rate (per-layer slices): 46% at 10% of the experts cached, 23% at 25%, 7% at 50%.

**Reading:** history predictors are decent at "what will be used" (45% of the next token's experts are the previous
token's) but almost useless as *prefetchers*: what they predict is exactly what an LRU/LRFU cache already holds.
The previous token's experts are always cached (0% miss coverage). To cover misses they must predict beyond the
cache's contents, and then they waste far more than they save: covering 38% of the misses of a 25% cache costs
~970 useless expert loads per token, ~10 GiB/token, against ~170 misses/token (~1.8 GiB). Prefetching from history
moves no bytes off the critical path; it only adds bytes. This is the expected result for an MoE whose routing is
re-decided every token: the hard-to-predict tail is what misses.


### (c) cross-layer pre-gating

Instrumentation: `examples/duckllm-dump` (`llama-duckllm-dump`), a greedy generator whose `cb_eval` callback writes,
for every decoded token and layer, the residual before the MoE (`ffn_inp-L`), after the layer (`l_out-L`) and the
router logits (`ffn_moe_logits-L`), plus the prompt's router logits. Router weights (`ffn_gate_inp`, F32) and
`ffn_norm` are read from the GGUF with gguf-py. Prediction for layer L+d: `topk(W_gate[L+d] @ rmsnorm(x) * ffn_norm[L+d])`.
Sanity check: applying layer L's own router to `ffn_inp[L]` reproduces the logged top-8 exactly (max |dlogit| 4e-6).

Reproduce (in a job with the model): `DUCKLLM_DUMP=dump.bin build/bin/llama-duckllm-dump -m <model> -f duckllm/prompts/py_lru.txt -n 200 -ngl 99 -cmoe`,
then `python3 duckllm/pregate.py /scratch/pathak.shr/logs/duckllm_step1/router.npz dump.bin`.
Two DuckyCode-style dumps (py_lru: write code; py_explain: explain mode), 200 tokens each, 94 layers:

| predictor (py_lru / py_explain) | k | precision | recall | miss-cov, LRU 10% | miss-cov, LRU 25% | extra loads/layer (25%) |
|---|---|---|---|---|---|---|
| **pre-gate `ffn_inp[L]` -> L+1** | 8 | **0.902 / 0.910** | 0.902 / 0.910 | 86.8% / 88.7% | 83.9% / 85.9% | 0.27 / 0.26 |
| pre-gate `ffn_inp[L]` -> L+1 | 12 | 0.656 / 0.658 | 0.984 / 0.988 | 97.5% / 98.3% | 96.5% / 97.4% | 1.54 / 1.53 |
| pre-gate `ffn_inp[L]` -> L+2 | 8 | 0.862 / 0.872 | | 81.5% / 84.1% | 77.9% / 80.5% | 0.40 / 0.36 |
| pre-gate `ffn_inp[L]` -> L+3 | 8 | 0.828 / 0.841 | | 77.5% / 80.7% | 73.4% / 76.4% | 0.51 / 0.46 |
| pre-gate `l_out[L]` -> L+1 | 8 | 0.927 / 0.933 | | 91.1% / 92.1% | 90.0% / 90.5% | 0.23 / 0.22 |
| temporal (prev token) | 8 | 0.445 / 0.425 | | 0% | 0% | 0 |
| EWMA frequency | 8 | 0.412 / 0.384 | | 16% | 2-3% | 0.4 |
| prompt hot set (prefill routing) | 8 | 0.179 / 0.257 | | 12-15% | 9% | 2.6-3.7 |

`ffn_inp[L]` exists after layer L's attention, i.e. *before* layer L's experts run, so the L+1 prediction has one
MoE layer (plus L+1's attention) of lead time. `l_out[L]` is slightly more accurate but only leaves L+1's attention.

**Reading:** the residual stream changes little from layer to layer, so the next layer's router applied early is an
excellent predictor: ~9 of 10 next-layer experts, and about 85-88% of what a 10-25% cache would miss, at 0.3-0.5
wasted loads per layer. History predictors cannot do this because they lack the current token. The prompt's prefill
routing is a poor predictor of decode routing (18-26% precision): prompts and generated code use different experts.


### Measured server baselines (L40S 48 GB node d4050, 8 threads, experts pinned with `-lm none`)

`duckllm/step1_timing.sh` (llama-server per config, 4 DuckyCode-style prompts x 192 decoded tokens, temp 0.3;
logs `/scratch/pathak.shr/logs/duckllm_step1/timing_manual_*.txt`):

| setup | decode tok/s | vs no cache |
|---|---|---|
| `-ngl 99 -cmoe`, no MoE cache (the demo's setup) | 5.62 | 1.00 |
| + `--moe-cache-mib 16384` (12% of the experts on the GPU) | 6.45 | 1.15 |
| + `--moe-cache-mib 32768` (25%) | 10.81 | 1.92 |
| `--moe-cache-mib 16384` with *mmap'd* (unpinned) experts, llama-completion | 2.9-3.35 | 0.55 |

The cache is only useful with pinned host experts (`-lm none`); with mmap'd experts the uploads are slow and the
cache makes things *slower* than running the experts on the CPU.

### Projection model

`duckllm/project.py`: per-layer timeline per token (attention, then routing known, then experts), one serial IO
channel, a global LRU over the cache's expert slots, replaying the real routing of the dumps. Prefetched experts are
inserted into the cache (wrong guesses evict useful experts: pollution is modeled) and queued on the same IO channel
as demand misses. Today's behavior is fully serial (llama.cpp's cache callback uploads misses on the compute stream).

Server parameters fitted to the two measured cache sizes: IO per token from the replay is 3.31 GiB (16 GiB cache) and
1.56 GiB (32 GiB), so the measured 155 ms and 92.5 ms per token give **~30 GB/s effective upload and ~37 ms/token of
GPU compute** with all experts resident. The model then reproduces the measurements (6.43 vs 6.45, 10.77 vs 10.81).

Laptop parameters: those of `simulate_cache.py` (32 GB RAM / 8 GB VRAM => 24 GiB expert cache, 0.30 s/token
compute, Gen4 NVMe 7 GB/s; it reproduces the 1.57 tok/s laptop figure).

| setup | today (reactive) | pre-gate L+1, k=8 | pre-gate k=12 | oracle next-layer prefetch | bound: perfect overlap |
|---|---|---|---|---|---|
| laptop, 24 GiB RAM cache, NVMe 7 GB/s | 1.57 | **1.84 (+17%)** | 1.44 | 2.36 (+50%) | 2.96 |
| laptop, NVMe 3.5 GB/s | 1.02 | 1.10 (+8%) | 0.74 | 1.38 | 1.48 |
| server, 16 GiB GPU cache | 6.43 | **6.53 (+2%)** | 4.15 | 8.25 (+28%) | 8.44 |
| server, 32 GiB GPU cache | 10.77 | **12.26 (+14%)** | 9.07 | 14.94 (+39%) | 17.9 |

(k=4/6 on the laptop: 1.60/1.67. Lookahead 2 layers or a separate staging area for prefetched experts change
these by +-5%.)

**Why the gains are modest despite 90% accuracy:** both setups are IO-bound (the server's GPU computes a token in
~37 ms but must upload 1.6-3.3 GiB of missed experts; the laptop needs ~0.34 s of NVMe reads vs 0.30 s compute).
Prefetch does not reduce the bytes, it only overlaps them with compute, so the ceiling is compute time; and every
wrong guess (0.3-0.5 per layer at k=8) adds bytes to the bottleneck channel. k=8 has ~10% waste and is the best
setting; k=12 covers 98% of misses but its 2.8 extra loads per layer make everything slower. Prefetch helps most
where compute and IO are balanced (laptop at 7 GB/s, server at 32 GiB cache) and barely at all where IO dominates.

**The bigger lever is cache size:** 16 -> 32 GiB of GPU cache is +68% measured. On the demo's H200 (141 GB) the whole
Q4_K_M model (132.4 GiB) plus an 8k context very likely fits on the GPU, i.e. `-cmoe` is costing the demo most of
its speed there; that does not apply to the laptop pitch.

**Step 1 verdict:** history-based prefetch (temporal/frequency) is not worth building: ~0 gain. Pre-gating is
accurate enough to be worth trying in-graph (step 3), with an expected +2% to +17% depending on how balanced the
machine is. Step 2 (idle-time warming) has a weak premise: the cache already holds the recent experts after a
generation, and the prompt's prefill routing predicts decode routing poorly; its only clear case is a cold cache
(server start), measured below.

## Step 2: idle-time warm (implemented, small gain)

**API.**
- `llama_moe_cache_warm(ctx, source, max_bytes, max_frac, list, n_list)` in `include/llama.h`.
- `POST /moe-cache/warm` in llama-server, body:
  `{"source": "prompt"|"history"|"list", "max_mib": N, "max_frac": F, "experts": [[layer, expert], ...], "if_idle": true}`.
- It runs on the server's task loop between decodes; with `if_idle` it is skipped if a slot is generating. It synchronizes
  the device, then uploads the best candidates that are not cached into the cache's LRU (at most `max_frac` of the
  slots, at most `max_mib`), synchronously, at full PCIe speed (1502 experts = 16 GiB in 724 ms, ~22 GB/s).
- Sources:
  - `prompt`: experts used by the large batches (prompt processing) since the last decode, recorded by a hook in the
    large-batch expert copy (`llama_context::sched_copy_experts` -> `llama_moe_cache::note_batch`).
  - `history`: decayed use frequency (the cache's CRF).
  - `list`: explicit (layer, expert) pairs, e.g. a hot set computed offline from traces.
- `POST /moe-cache/control` with `{"action": "control", "prefetch_k": K, "reset": bool, "clear": bool}` sets the step-3
  prefetch width, clears the cache (cold start) and returns hit/miss/upload/prefetch/warm counters.

**Measured** (`duckllm/abtest.py warm`, L40S, 16 GiB cache; the cache is cleared, optionally warmed with a hot list
computed from the *other* three traces, then the first 64 tokens of py_lru are timed):

| first 64 tokens after a cold start | tok/s | hit rate |
|---|---|---|
| cold cache (as after server start) | 6.14 / 6.18 | 61.1% |
| warmed with an out-of-sample hot set (724 ms of idle time) | 6.35 (+3%) | 62.3% |

**Why it is small:** a 16 GiB cache refills from its own misses within ~2 tokens, and once warm the reactive LRFU
already holds the recent experts. Warming has nothing better to offer: history is what the cache already holds, and
the prompt's prefill routing is a poor predictor of the generation (step 1c: 18-26% precision). Idle time is real in
DuckyCode, but no predictor available *between* generations can tell what the next one needs better than the cache
already does. The endpoint is still useful as a one-off after server start or slot restore (static hot set), and on
the laptop, where the RAM cache refills from NVMe at ~2 GiB/token, warming 24 GiB takes ~3.5 s of NVMe instead of
the first ~10 tokens of a generation (not measured: the cluster has no laptop-like memory limit + NVMe setup ready).

## Step 3: in-graph next-layer prefetch (implemented, correct; see results)

Design (all in `src/llama-moe-cache.cpp`, `src/llama-graph.cpp`; enable with env `LLAMA_MOE_PREFETCH=K` at load):
- **Prediction in the graph:** in `build_moe_cache_slots` (decode, 1 token, Qwen3-MoE), layer L's MoE input
  `cur = rms(ffn_inp)*ffn_norm[L]` is rescaled by `ffn_norm[L+1]/ffn_norm[L]` and multiplied by layer L+1's router
  (`ffn_gate_inp[L+1]`, already on the GPU), then `argsort_top_k(K)`: 1 matvec (128x4096) per layer. It is computed in
  the same split as layer L's own routing, marked as a graph output, and registered with the moe-cache under the
  lookup's ids tensor (`set_pred`). (A first version added a dummy get_rows of the slot map so the callback could find
  it; a second node reading the host slot map makes the scheduler start an input-less split, so the next layer's
  lookup no longer started its own split and the cache's invariant check aborted. Fixed by the registry.)
- **Prefetch on a second stream:** each GPU of the cache gets a second backend instance (its own CUDA stream) and an
  event. In the lookup callback of layer L, after the demand misses of L are uploaded on the compute stream, the
  predicted experts of L+1 that are not cached get slots (`moe_cache_lru::prefetch`: no use is counted, victims
  exclude L's experts, which the compute stream is reading, and the other predicted experts) and are uploaded with
  `ggml_backend_tensor_set_async` on the prefetch stream; an event is recorded.
- **Ordering:** the next lookup callback on that device makes the compute stream wait for the event
  (`ggml_backend_event_wait`, GPU-side) before its own uploads, so (a) L+1 never computes with a half-written expert
  and (b) a demand fill never races a prefetch into the same slot. The large-batch path waits too.
- **Runtime width:** the graph predicts `LLAMA_MOE_PREFETCH` experts; `prefetch_k` (via the control endpoint) uses
  the first k of them (0 = off), so on/off A/B runs on one loaded server.
- Requires pinned host experts (`-lm none`); with mmap'd experts the async copies are synchronous and nothing overlaps.

**Correctness:** greedy outputs with prefetch off, on, and off again are byte-identical (py_lru and py_explain, 64
tokens). Prefetch only changes which slot an expert lives in; `mul_mat_id` computes each selected expert
independently and the weighted sum follows the router's order, so the arithmetic is identical.
