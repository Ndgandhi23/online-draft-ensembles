#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/probe_lossy_%j.out

# Slide 5's disagreement sort under Medusa typical acceptance (probe_lossy.py).
# Usage (from ~/onlinespec-rashomon-experiment):
#   sbatch --export=ALL,RUN=set infra/run_probe_lossy.slurm      # RUN: set | set_g_mixed4 | set_g_hard

set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
UP=$REPO/upstream/EAGLE
IMPL=$REPO/implementation/rashomon
OUT=$BIG/online_set/probe_lossy
mkdir -p logs "$OUT"

eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
export HF_HOME=$BIG/hf_cache
export PYTHONPATH=$UP:$IMPL
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "${RUN:?set RUN}" in
  set)          START=$BIG/ckpts/vicuna/gsm_shift;     PROBE=$BIG/online_set/probe.jsonl ;;
  set_g_mixed4) START=$BIG/ckpts/vicuna/eagle_official; PROBE=$BIG/online_set/mixed4_chunks/probe.jsonl ;;
  set_g_hard)   START=$BIG/ckpts/vicuna/eagle_official; PROBE=$BIG/online_set/hard_chunks/probe.jsonl ;;
  *) echo "unknown RUN $RUN"; exit 1 ;;
esac

cd "$UP"
python "$IMPL/probe_lossy.py" \
  --run-dir "$BIG/online_set/$RUN" \
  --start-ckpt "$START" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --probe "$PROBE" \
  --out "$OUT/${RUN}.npz" \
  --temp "${TEMP:-0.7}"
