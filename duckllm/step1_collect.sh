#!/bin/bash
# DuckLLM step 1 data collection (run inside a GPU job via step1.sbatch, which runs a private copy of this script).
# 1) routing traces (MCT1) of the 2507 model on DuckyCode-style prompts, 2) hidden-state dumps for pre-gating.
set -u
cd /scratch/pathak.shr/duckllm
BIN=build/bin
M=/scratch/pathak.shr/models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf
OUT=/scratch/pathak.shr/logs/duckllm_step1
mkdir -p $OUT
echo "node $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) $(date)"
module load cmake/3.30.2; cmake --build build --target llama-duckllm-dump -j16 2>&1 | tail -1
T0=$(date +%s)
for f in $(dirname $M)/*.gguf; do dd if=$f of=/dev/null bs=64M status=none & done; wait
echo "page-cache prefetch $(( $(date +%s) - T0 ))s"

for task in ${TASKS:-py_lru rs_dedup ts_debounce py_explain}; do
  echo "=== trace $task $(date +%T)"
  LLAMA_MOE_CACHE_TRACE=$OUT/trace_$task.bin $BIN/llama-completion -m $M -f duckllm/prompts/$task.txt -n ${N:-512} -no-cnv \
     --temp 0.3 --top-p 0.9 --seed 1 -c 8192 -t ${THREADS:-8} -ngl 99 -cmoe --moe-cache-mib ${MIB:-16384} --moe-cache-cpu-share 0 \
     > $OUT/gen_$task.txt 2> $OUT/trace_$task.log
  grep -E "llama_moe_cache|eval time" $OUT/trace_$task.log | tail -6
done
for task in ${DUMPS:-py_lru py_explain}; do
  echo "=== dump $task $(date +%T)"
  DUCKLLM_DUMP=$OUT/dump_$task.bin $BIN/llama-duckllm-dump -m $M -f duckllm/prompts/$task.txt -n ${ND:-200} \
     -c 8192 -t ${THREADS:-8} -ngl 99 -cmoe > $OUT/dumpgen_$task.txt 2> $OUT/dump_$task.log
  tail -3 $OUT/dump_$task.log; ls -l $OUT/dump_$task.bin
done
echo "done $(date)"
