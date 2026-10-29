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
#   SEED=s: run seed (head data orders 3s, 3s+1, 3s+2; SEED=0 matches the original runs)
#   NHEADS=1: one head (seed s), e.g. with EPOCHS=9 for the equal-compute single head
#   MCL_OWN=1 (mcl only): token loss on each head's own batch; UNION_CE=1 (coverage only): token loss on the union
#   WARMUP=official: start from the official ShareGPT EAGLE head instead of gsm_shift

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
S=${SEED:-0}
if [ "${NHEADS:-3}" = 1 ]; then EXTRA+=(--seeds "$S"); else EXTRA+=(--seeds $((3*S)) $((3*S+1)) $((3*S+2))); fi
[ -n "${MCL_OWN:-}" ] && EXTRA+=(--mcl-own)
[ -n "${UNION_CE:-}" ] && EXTRA+=(--union-ce)
case "${WARMUP:-gsm}" in
  gsm)      WARM=$BIG/ckpts/vicuna/gsm_shift ;;
  official) WARM=$BIG/ckpts/vicuna/eagle_official ;;
  *)        WARM=$WARMUP ;;
esac
case "${LOSS:-coverage}" in
  coverage)    TAG=lam${LAM:-0} ;;
  margin)      TAG=margin_lam${LAM:-0}_tau${TAU:-1} ;;
  reweight|seqreweight) TAG=${LOSS}_a${ALPHA:-1} ;;
  *)           TAG=$LOSS ;;
esac
[ "${TARGET:-soft}" = hard ] && TAG=${TAG}_hard
[ "${ANCHOR:-0}" != 0 ] && TAG=${TAG}_anchor${ANCHOR}
[ -n "${MCL_OWN:-}" ] && TAG=${TAG}_own
[ -n "${UNION_CE:-}" ] && TAG=${TAG}_unionce
[ "${NHEADS:-3}" = 1 ] && TAG=single_${TAG}
[ "${EPOCHS:-3}" != 3 ] && TAG=${TAG}_e${EPOCHS}
[ "${WARMUP:-gsm}" != gsm ] && TAG=${WARMUP##*/}_${TAG}
OUT=$BIG/joint/rerun/${TAG}_lr${LR:?set LR}_s${S}${SUFFIX:-}
if [ -n "${SMOKE:-}" ]; then
  EXTRA+=(--max-train 48 --max-eval 16 --epochs 1)
  OUT=$BIG/joint/smoke_${TAG}
fi

cd "$UP"
python "$IMPL/train_joint.py" \
  --base-model-path "$BIG/PTM/vicuna-7b-v1.3" \
  --warmup-ckpt "$WARM" \
  --chunk-dir "$BIG/results/run_gsm/chunks" \
  --out-dir "$OUT" \
  --lr "$LR" --epochs "${EPOCHS:-3}" \
  "${EXTRA[@]}"
