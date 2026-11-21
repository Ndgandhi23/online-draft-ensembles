#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/seeds_%j.out
# Seed baseline: Vicuna-7B alone, sampling at T 0.7, 3 seeds, on one prompt set. Resumable.
# Usage: sbatch --exclude=gpuk007,gpu017 --export=ALL,SET=humaneval infra/run_seeds.slurm
# SET: probe_gsm8k (the weak-head run's probe, GSM8K rows) | gsm8k_test500 | humaneval | mbppplus
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
OUT=$BIG/typical/raw
mkdir -p logs "$OUT"
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
export HF_HOME=$BIG/hf_cache
nvidia-smi --query-gpu=name --format=csv,noheader
case "${SET:?set SET}" in
  probe_gsm8k) PROMPTS=$BIG/online_set/probe.jsonl; DOM=(--domain gsm8k) ;;
  *)           PROMPTS=$BIG/typical/prompts/$SET.jsonl; DOM=() ;;
esac
python "$REPO/implementation/typical/sample_seeds.py" --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --prompts "$PROMPTS" --out "$OUT/target_${SET}_sample${TAG:-}.jsonl" --seeds "${SEEDS:-0,1,2}" \
  --n "${N:-100000}" "${DOM[@]}"
