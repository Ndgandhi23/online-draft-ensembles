#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/decode_order_%j.out

# Queue item 7: real tree decoding per prompt for the 3 order-only heads of a `set` run.
# Usage (from ~/onlinespec-rashomon-experiment):
#   sbatch --exclude=gpuk007,gpu017 --export=ALL,RUN=set_g_mixed4,N=4,TAG=_smoke infra/run_decode_order.slurm
# RUN: set (gsm_shift start, GSM8K/Spider probe) | set_g_mixed4 | set_g_hard (official start)
# VERIFY=typical: queue item 10 (Medusa typical acceptance; TEMP/EPS/ALPHA, defaults 0.7/0.09/0.3), no rescoring.
# Timing is only comparable within one job (one GPU), so each run's heads are decoded in the same job.

set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
UP=$REPO/upstream/EAGLE
IMPL=$REPO/implementation/rashomon
OUT=$BIG/online_set/decode_order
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

if [ "${VERIFY:-greedy}" = typical ]; then
  EXTRA=(--verify typical --temp "${TEMP:-0.7}" --eps "${EPS:-0.09}" --alpha "${ALPHA:-0.3}")
  NAME="${RUN}_typical${TAG:-}"
else
  EXTRA=(--probs-out "$OUT/${RUN}${TAG:-}_probs.npz")
  NAME="${RUN}${TAG:-}"
fi

cd "$UP"
python "$IMPL/decode_order.py" \
  --run-dir "$BIG/online_set/$RUN" \
  --start-ckpt "$START" \
  --config "$BIG/ckpts/vicuna/eagle_official" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --probe "$PROBE" \
  --out "$OUT/${NAME}.jsonl" \
  --n "${N:-400}" --max-new "${MAXNEW:-512}" \
  "${EXTRA[@]}"
