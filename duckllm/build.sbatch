#!/bin/bash
#SBATCH --job-name=duckllm_build
#SBATCH --partition=sharing
#SBATCH --cpus-per-task=28
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pathak.shr/logs/duckllm_build_%j.out
# DuckLLM build (CUDA, no GPU needed to compile). Own build dir: /scratch/pathak.shr/duckllm/build
set -euo pipefail
module load cmake/3.30.2 cuda/12.8.0
cd /scratch/pathak.shr/duckllm
echo "build on $(hostname) $(date)"
cmake -B ${BUILD_DIR:-build} -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
  -DGGML_F16C=ON -DGGML_BMI2=ON -DLLAMA_BUILD_TESTS=OFF "-DCMAKE_CUDA_ARCHITECTURES=${ARCHS:-80-virtual;86-real;89-real;90-real}" > /dev/null
cmake --build ${BUILD_DIR:-build} -j"$SLURM_CPUS_PER_TASK" --target ${TARGETS:-llama-server llama-completion llama-bench llama-duckllm-dump} 2>&1 | grep -E "error|warning: unused|Linking|Built target" | tail -40
ls -l ${BUILD_DIR:-build}/bin
echo "done $(date)"
