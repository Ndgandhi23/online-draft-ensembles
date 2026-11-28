#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/readout_%j.out
# CPU read-outs over typical/raw (no compute on the login node or the Mac).
# Usage: sbatch --export=ALL,SCRIPT=sample_eval.py,OUTMD=sample.md infra/run_readout.slurm
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
mkdir -p logs $BIG/typical/results
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
python $REPO/implementation/typical/${SCRIPT:?set SCRIPT} --dir $BIG/typical/raw --out $BIG/typical/results/${OUTMD:?set OUTMD}
