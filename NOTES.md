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

