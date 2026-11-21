#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/build_prompts_%j.out
# Typical-acceptance sweep: build task prompt files and run overlap checks (CPU only).
# Usage (from ~/onlinespec-rashomon-experiment): sbatch infra/run_build_prompts.slurm
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
export HF_HOME=$BIG/hf_cache
mkdir -p logs
$HOME/envs/evalplus/bin/python $REPO/implementation/typical/build_prompts.py \
  --out $BIG/typical/prompts \
  --eagle-data $REPO/upstream/EAGLE/data \
  --probes $BIG/online_set/probe.jsonl $BIG/online_set/mixed4_chunks/probe.jsonl
