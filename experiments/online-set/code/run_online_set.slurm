#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/online_set_%j.out

# Usage (from ~/onlinespec-rashomon-experiment):
#   sbatch --exclude=gpuk007,gpu017 --export=ALL,STEP=probe infra/run_online_set.slurm
#   sbatch --exclude=gpuk007,gpu017 --dependency=afterok:<probe job> --export=ALL,ARM=set infra/run_online_set.slurm
# ARM: set | merge | single3x | routed | hedge | labeled (single = set's head 1: deterministic, same seed)
# STEP=mixed builds the mixed GSM8K + Spider stream; then STREAM=mixed uses it.
# WARMUP=sharegpt starts from the official EAGLE head (ShareGPT-trained, neutral between domains).
# EXTRA passes more flags to online_set.py, e.g. EXTRA="--pick-order confidence".

set -euo pipefail
BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
UP=$REPO/upstream/EAGLE
IMPL=$REPO/implementation/rashomon
OUT=$BIG/online_set
mkdir -p logs "$OUT"

eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
export HF_HOME=$BIG/hf_cache
export PYTHONPATH=$UP:$IMPL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch; p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30), 'GB'); assert p.total_memory >= 36 * 2**30, 'GPU under 36 GiB'"

cd "$UP"
if [ "${STEP:-train}" = probe ]; then
  python "$IMPL/make_probe.py" \
    --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
    --gsm-chunk-dir "$BIG/results/run_gsm/chunks" \
    --spider-file "$UP/data/spider_online_4k_conv.jsonl" \
    --out "$OUT/probe.jsonl"
  exit 0
fi
if [ "${STEP:-train}" = mixed ]; then
  python "$IMPL/make_mixed.py" "$BIG/results/run_switch_v2A_fix/chunks" "$OUT/mixed_chunks"
  exit 0
fi
CHUNKS=$BIG/results/run_switch_v2A_fix/chunks
[ "${STREAM:-switch}" = mixed ] && CHUNKS=$OUT/mixed_chunks
WARM=$BIG/ckpts/vicuna/gsm_shift
[ "${WARMUP:-gsm}" = sharegpt ] && WARM=$BIG/ckpts/vicuna/eagle_official

python "$IMPL/online_set.py" \
  --arm "${ARM:?set ARM}" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --warmup-ckpt "$WARM" \
  --chunk-dir "$CHUNKS" \
  --probe "$OUT/probe.jsonl" \
  --out-dir "$OUT/${ARM}${SUFFIX:-}" \
  --rounds "${ROUNDS:-100}" --seed-offset "${SEED:-0}" ${EXTRA:-}
