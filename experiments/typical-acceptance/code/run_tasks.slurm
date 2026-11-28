#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/typical_%j.out

# Typical-acceptance sweep: decode one prompt set with one run's heads at one setting.
# Usage (from ~/onlinespec-rashomon-experiment):
#   sbatch --exclude=gpuk007,gpu017 --export=ALL,RUN=set_g_hard,SET=humaneval,VERIFY=typical,EPS=0.25 infra/run_tasks.slurm
# RUN: set | set_g_mixed4 | set_g_hard.  SET: probe (that run's probe) | gsm8k_test500 | humaneval | mbppplus.
# VERIFY=greedy; sample with SEED (lossless speculative sampling, T = TEMP); or typical with EPS (alpha = sqrt(EPS), T = TEMP, default 0.7).
# HEADS default start,h1,h2,h3 (probe sets add h1 again). N limits prompts (smoke tests). Resumable.

set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
UP=$REPO/upstream/EAGLE
OUT=$BIG/typical/raw
mkdir -p logs "$OUT"

eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
export HF_HOME=$BIG/hf_cache
export PYTHONPATH=$UP:$REPO/implementation/rashomon
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "${RUN:?set RUN}" in
  set)          START=$BIG/ckpts/vicuna/gsm_shift;      PROBE=$BIG/online_set/probe.jsonl ;;
  set_g_mixed4) START=$BIG/ckpts/vicuna/eagle_official; PROBE=$BIG/online_set/mixed4_chunks/probe.jsonl ;;
  set_g_hard)   START=$BIG/ckpts/vicuna/eagle_official; PROBE=$BIG/online_set/hard_chunks/probe.jsonl ;;
  *) echo "unknown RUN $RUN"; exit 1 ;;
esac
case "${SET:?set SET}" in
  probe) PROMPTS=$PROBE; DEFHEADS=start,h1,h2,h3,h1 ;;
  *)     PROMPTS=$BIG/typical/prompts/$SET.jsonl; DEFHEADS=start,h1,h2,h3 ;;
esac

if [ "${VERIFY:?set VERIFY}" = greedy ]; then
  EXTRA=(--verify greedy); SETTING=greedy
elif [ "$VERIFY" = sample ]; then
  EXTRA=(--verify sample --temp "${TEMP:-0.7}" --seed "${SEED:?set SEED}"); SETTING=sample_seed${SEED}
else
  ALPHA=$(python -c "print(round(${EPS:?set EPS} ** 0.5, 6))")
  EXTRA=(--verify typical --temp "${TEMP:-0.7}" --eps "$EPS" --alpha "$ALPHA"); SETTING=eps${EPS}
fi

cd "$UP"
python "$REPO/implementation/typical/decode_tasks.py" \
  --run-dir "$BIG/online_set/$RUN" \
  --start-ckpt "$START" \
  --config "$BIG/ckpts/vicuna/eagle_official" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --prompts "$PROMPTS" \
  --out "$OUT/${RUN}_${SET}_${SETTING}${TAG:-}.jsonl" \
  --heads "${HEADS:-$DEFHEADS}" \
  --n "${N:-100000}" --max-new "${MAXNEW:-512}" \
  "${EXTRA[@]}"
