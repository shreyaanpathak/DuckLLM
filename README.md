# DuckLLM

DuckLLM is an inference engine for running mixture-of-experts language models much larger than a machine's memory,
at the pace a person can follow. On a laptop-class machine with 32 GB of RAM it runs a 235-billion-parameter model at
about 1.25 tokens per second, against 0.19 tokens per second for the unmodified engine. It is the engine behind
DuckyCode.

DuckLLM is built on [llama.cpp](https://github.com/ggml-org/llama.cpp). Its model formats, tools and server API are
unchanged; see the upstream README for them.

## What it adds
- **Expert RAM tier.** After each MoE layer's router picks its experts, any that are not in memory are read whole
  from the model file with parallel reads, then computed. Whole experts are kept in least-recently-used order.
- **Locked expert pool.** The cached experts live in pinned memory that only DuckLLM evicts, so the operating system
  cannot drop them behind its back. Missed experts are computed on the CPU from the pool, not copied to the GPU.
- **Direct reads.** Experts are read with O_DIRECT through an aligned bounce buffer, using persistent worker threads.
  This skips the OS file cache, so no second copy is kept. If O_DIRECT fails, plain reads are used.
- **Rate-targeted controller.** Given a target speed, it keeps generation at that speed. A stack-distance histogram
  predicts the miss rate for every pool size, the SSD is calibrated at start-up, and the pool can be resized, giving
  memory back to the OS and backing off when memory is short.
- **Per-token profile:** time spent on SSD reads, pool bookkeeping and compute.

## Results
Measured on a laptop stand-in (32 GB of RAM with no spare file cache, a laptop-class Gen4 NVMe SSD, 8 CPU cores,
about 8 GB of GPU memory) with Qwen3-235B-A22B Q4_K_M:

| Configuration | Generation |
|---|---|
| Unmodified llama.cpp (OS file cache) | 0.19 tok/s |
| Expert RAM tier over the OS file cache | 0.66 tok/s |
| Locked pool, plain reads | about 1.0 tok/s |
| **Locked pool, direct reads** | **1.24–1.27 tok/s** |

Each token spends about 0.64 s on SSD reads and 0.18 s on compute. Prompt reading goes from 11 to 35–42 tok/s with
`-b 2048 -ub 2048`.

## Build
```
cmake -B build -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="80-virtual;86-real;89-real"
cmake --build build -j --target llama-server
```

## Run
```
LLAMA_EXPERT_POOL_MIB=18432 LLAMA_EXPERT_RAM_THREADS=16 \
  build/bin/llama-server -m model.gguf -ngl 99 -cmoe -t 8 -c 8192 \
  --moe-cache-mib 900 --moe-cache-cpu-share 1.0 -b 2048 -ub 2048
```
`--moe-cache-mib 900` is the smallest GPU cache the MoE cache code accepts. All experts are still computed from the
RAM pool.

| Variable | Meaning |
|---|---|
| `LLAMA_EXPERT_POOL_MIB` | Size of the locked expert pool |
| `LLAMA_EXPERT_RAM_THREADS` | Read workers (16 was measured faster than 8) |
| `LLAMA_EXPERT_DIRECT` | `0` for plain reads instead of direct reads (default: direct) |
| `LLAMA_TARGET_TPS` / `LLAMA_TARGET_TPS_FILE` | Target speed for the controller; the file is re-read while running |
| `LLAMA_RESERVE_MIB` | Memory to leave free for other programs |
| `LLAMA_DUCKLLM_PROFILE` | `1` logs the per-token profile |
| `LLAMA_EXPERT_POLICY` | `slru` for segmented LRU (tested and rejected: fewer hits) |
| `LLAMA_MOE_PREFETCH`, `LLAMA_MOE_PREFETCH_AUTO` | Next-layer prefetch (tested and rejected on SSD-bound machines) |

## Repository
- **`main`:** the current engine. The DuckLLM changes are the commits on top of the upstream llama.cpp history, mainly
  in `src/llama-moe-cache.cpp`.
- **`duckllm` branch:** the earlier work on next-layer expert prediction.
- **`NOTES.md` and `duckllm/`:** the expert-prediction analysis and the test scripts.

## License
The two kinds of code here are under different terms (see `NOTICE`):
- **llama.cpp code:** MIT License, copyright the ggml authors (`licenses/LICENSE-llama.cpp`).
- **DuckLLM changes:** copyright © 2026 Shreyaan Pathak, all rights reserved. They are not covered by the MIT License,
  and no license is granted unless agreed separately.

Patent pending: U.S. Provisional Patent Application No. 64/223,104.
