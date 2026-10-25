#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/joint_%j.out

# Offline joint training of 3 EAGLE heads with the coverage term (lecture 09).
# Data: target-greedy GSM8K responses from run_gsm (chunks 0-79 train, 80-89 val, 90-99 test).
#
# Usage:
#   sbatch --exclude=gpuk007 --export=ALL,LAM=0,LR=5e-5 infra/run_joint_amarel.slurm
#   sbatch --exclude=gpuk007 --export=ALL,LOSS=seqreweight,ALPHA=3,LR=1.5e-4 infra/run_joint_amarel.slurm
#   smoke test: add SMOKE=1

set -euo pipefail

BIG=/scratch/$USER/onlinespec-rashomon
REPO=$HOME/onlinespec-rashomon-experiment
UP=$REPO/upstream/EAGLE
IMPL=$REPO/implementation/rashomon
mkdir -p logs

eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
conda activate eagle
export HF_HOME=$BIG/hf_cache
export PYTHONPATH=$UP:$IMPL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "import torch; assert torch.cuda.is_available(); p = torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory / 2**30), 'GB'); assert p.total_memory >= 36 * 2**30, 'GPU under 36 GiB'"

EXTRA=(--run-test --loss "${LOSS:-coverage}" --lam "${LAM:-0}" --alpha "${ALPHA:-1}" --tau "${TAU:-1}"
       --target "${TARGET:-soft}" --anchor "${ANCHOR:-0}")
case "${LOSS:-coverage}" in
  coverage)    TAG=lam${LAM:-0} ;;
  margin)      TAG=margin_lam${LAM:-0}_tau${TAU:-1} ;;
  reweight|seqreweight) TAG=${LOSS}_a${ALPHA:-1} ;;
  *)           TAG=$LOSS ;;
esac
[ "${TARGET:-soft}" = hard ] && TAG=${TAG}_hard
[ "${ANCHOR:-0}" != 0 ] && TAG=${TAG}_anchor${ANCHOR}
OUT=$BIG/joint/${TAG}_lr${LR:?set LR}${SUFFIX:-}
if [ -n "${SMOKE:-}" ]; then
  EXTRA+=(--max-train 48 --max-eval 16 --epochs 1)
  OUT=$BIG/joint/smoke_${TAG}
fi

cd "$UP"
python "$IMPL/train_joint.py" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --warmup-ckpt "${WARMUP:-$BIG/ckpts/vicuna/gsm_shift}" \
  --chunk-dir "$BIG/results/run_gsm/chunks" \
  --out-dir "$OUT" \
  --lr "$LR" --epochs "${EPOCHS:-3}" \
  "${EXTRA[@]}"
