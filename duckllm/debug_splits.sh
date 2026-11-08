#!/bin/bash
set -u
cd /scratch/pathak.shr/duckllm
M=/scratch/pathak.shr/models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf
OUT=/scratch/pathak.shr/logs/duckllm_step3
mkdir -p $OUT
for f in $(dirname $M)/*.gguf; do dd if=$f of=/dev/null bs=64M status=none & done; wait
GGML_SCHED_DEBUG=2 LLAMA_MOE_PREFETCH=8 build-dev/bin/llama-completion -m $M -p "def fib(n):" -n 2 -no-cnv --temp 0 -c 1024 -t 8 \
  -ngl 99 -cmoe --moe-cache-mib 4096 -lv 5 > $OUT/debug_splits.log 2>&1
echo "exit $?"
grep -n "SPLIT\|ffn_moe_pred\|ffn_moe_slots\|ffn_moe_topk-[01]\b\|slot_map-[012]" $OUT/debug_splits.log | head -120 > $OUT/debug_splits_grep.txt
wc -l $OUT/debug_splits.log
