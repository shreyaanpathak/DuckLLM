#!/bin/bash
#SBATCH --job-name=duckllm_step1
#SBATCH --partition=sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/pathak.shr/logs/duckllm_step1_%j.out
module load cuda/12.8.0
S=$(mktemp /tmp/duckllm_job.XXXXXX.sh); cp /scratch/pathak.shr/duckllm/duckllm/${JOBSCRIPT:-step1_collect.sh} "$S"
bash "$S"
