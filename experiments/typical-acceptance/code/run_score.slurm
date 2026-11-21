#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/score_%j.out
# Score decode_tasks.py outputs (GSM8K answers, HumanEval / MBPP+ tests). Runs generated code: CPU job only.
# Usage: sbatch --export=ALL,FILES="<raw jsonl ...>" infra/run_score.slurm   (paths relative to typical/raw)
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
export PATH=$HOME/envs/evalplus/bin:$PATH
mkdir -p logs
cd $BIG/typical/raw
python $REPO/implementation/typical/score_tasks.py ${CONTROL:+--control} ${FILES:-} \
  --probe-gold $BIG/typical/prompts/gsm8k_probe_gold.json --parallel 4
