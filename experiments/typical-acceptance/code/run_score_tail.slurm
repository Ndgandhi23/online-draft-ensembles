#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/score_%j.out
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
export PATH=$HOME/envs/evalplus/bin:$PATH HF_HOME=$BIG/hf_cache
python $REPO/implementation/typical/overlap_ids.py > $BIG/typical/prompts/codealpaca_overlap_ids.json
cd $BIG/typical/raw
python $REPO/implementation/typical/score_tasks.py ${FILES} --probe-gold $BIG/typical/prompts/gsm8k_probe_gold.json --parallel 4
