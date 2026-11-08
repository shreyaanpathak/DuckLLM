#!/bin/bash
# DuckLLM step 2/3 tests on the dev build: correctness and speed of next-layer prefetch, idle-time warm (A/B on one server).
set -u
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
cd /scratch/pathak.shr/duckllm
BIN=${BIN:-build-dev/bin}
M=/scratch/pathak.shr/models/qwen3-235b-2507/Q4_K_M/Qwen3-235B-A22B-Instruct-2507-Q4_K_M-00001-of-00003.gguf
OUT=/scratch/pathak.shr/logs/duckllm_step3
mkdir -p $OUT
PORT=$((20000 + RANDOM % 10000))
echo "node $(hostname) $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) $(date)"
T0=$(date +%s)
for f in $(dirname $M)/*.gguf; do dd if=$f of=/dev/null bs=64M status=none & done; wait
echo "page-cache prefetch $(( $(date +%s) - T0 ))s"
LOG=$OUT/server_${SLURM_JOB_ID:-x}_${MIB:-16384}.log
LLAMA_MOE_PREFETCH=${PF:-12} $BIN/llama-server -m $M -ngl 99 -cmoe -t ${THREADS:-8} -c 8192 -lm none \
   --moe-cache-mib ${MIB:-16384} --moe-cache-cpu-share 0 -lv 3 --host 127.0.0.1 --port $PORT > $LOG 2>&1 &
SPID=$!
until curl -sf --noproxy '*' http://127.0.0.1:$PORT/health > /dev/null; do
  sleep 5; kill -0 $SPID 2>/dev/null || { echo "server died"; tail -20 $LOG; exit 1; }
done
echo "loaded $(date +%T) port $PORT"
A="python3 duckllm/abtest.py $PORT"
P2="duckllm/prompts/py_lru.txt duckllm/prompts/py_explain.txt"
echo "### correctness $(date +%T)"; $A correct --n ${NC:-64} --ks 0,8 --prompts $P2
echo "### speed $(date +%T)";       $A speed --n ${NS:-160} --ks ${KS:-0,8,12}
echo "### warm $(date +%T)";        $A warm --n 64 --hot /scratch/pathak.shr/logs/duckllm_step1/hot_excl_py_lru.json --prompts duckllm/prompts/py_lru.txt
kill $SPID; wait $SPID
grep llama_moe_cache $LOG | tail -8
echo "done $(date)"
