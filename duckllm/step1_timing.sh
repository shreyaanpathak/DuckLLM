#!/bin/bash
# DuckLLM step 1: decode speed of the server setup (attention on GPU, experts in pinned RAM) vs MoE cache size.
set -u
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
cd /scratch/pathak.shr/duckllm
BIN=${BIN:-build/bin}
M=/scratch/pathak.shr/models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf
OUT=/scratch/pathak.shr/logs/duckllm_step1
PORT=$((20000 + RANDOM % 10000))
echo "node $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) $(date)"
T0=$(date +%s)
[ -n "${SKIP_DD:-}" ] || for f in $(dirname $M)/*.gguf; do dd if=$f of=/dev/null bs=64M status=none & done; wait
echo "page-cache prefetch $(( $(date +%s) - T0 ))s"
P=${PROMPTS:-"duckllm/prompts/py_lru.txt duckllm/prompts/rs_dedup.txt duckllm/prompts/ts_debounce.txt duckllm/prompts/py_explain.txt"}
IFS="|" read -ra CFGS <<< "${CONFIGS:-0 0|16384 0|32768 0|32768 0.5}"
for cfg in "${CFGS[@]}"; do
  set -- $cfg
  echo "=== cache_mib=$1 cpu_share=$2 $(date +%T)"
  LOG=$OUT/timing_${SLURM_JOB_ID:-x}_$1_$2.log
  $BIN/llama-server -m $M -ngl 99 -cmoe -t ${THREADS:-8} -c 8192 -lm none --moe-cache-mib $1 --moe-cache-cpu-share $2 \
     -lv 3 --host 127.0.0.1 --port $PORT ${EXTRA:-} > $LOG 2>&1 &
  SPID=$!
  until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; kill -0 $SPID 2>/dev/null || { echo "server died"; tail $LOG; break; }; done
  echo "loaded $(date +%T)"
  python3 duckllm/client.py $PORT ${N:-256} $P
  kill $SPID; wait $SPID
  grep -E "llama_moe_cache" $LOG | tail -4
done
echo "done $(date)"
