#!/bin/bash
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/probe_lossy_ci_%j.out
# CPU intervals for the lossy decomposition (probe_lossy_ci.py). Usage: sbatch infra/run_probe_lossy_ci.slurm
set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
mkdir -p logs
eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
python $REPO/implementation/rashomon/probe_lossy_ci.py --dir $BIG/online_set/probe_lossy --out $BIG/online_set/probe_lossy/probe_lossy_ci.md
