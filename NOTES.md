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

(results below)
