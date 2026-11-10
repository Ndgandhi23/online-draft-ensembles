# Joint coverage training (lecture 09)

Do three EAGLE heads trained with a set-coverage bonus cover more of the target's tokens than three heads trained independently, without any single head getting worse?

## Setup

| | |
|---|---|
| Target | Vicuna-7B-v1.3, frozen |
| Heads | 3 EAGLE-1 heads, all starting from the `gsm_shift` warm-up checkpoint (with the pairing fix) |
| Data | Target-greedy GSM8K responses from the earlier `run_gsm` online run: chunks 0–79 train (3,200), 80–89 val (400), 90–99 test (400) |
| Loss | Each head: upstream EAGLE loss (feature SmoothL1 + 0.1 × soft CE) on its own shuffled batch. The set: λ × mean −log(1 − ∏ₖ(1 − qₖ(y*))) over the union of batches, where y* is the target's greedy token |
| λ = 0 | The v2 setup: heads differ only by data order |
| Training | 3 epochs, 4 samples per head per step, AdamW, 10% linear warm-up, then a constant learning rate; no hidden-state noise |

λ and the learning rate are chosen on val. Test is scored once per run, at the end.

## Metrics (next-token, single step)

Each head's top-1/2/3/9 accuracy; `cover_top{1,2,3}` (at least one head's top-r contains y*); `all_wrong`; pairwise top-1 disagreement (overall and on positions where at least one head is wrong); `best_head_top3`, the equal-candidate comparison for `cover_top1` (one head's top 3 vs three heads' top 1); KL to the target.

## Running

The code runs on Amarel from the onlinespec repo (it imports `measure_round.py` and upstream EAGLE). This folder holds the canonical copy. Sync before launching:

```bash
rsync -a code/train_joint.py amarel:onlinespec-rashomon-experiment/implementation/rashomon/
rsync -a code/run_joint_amarel.slurm amarel:onlinespec-rashomon-experiment/infra/
ssh amarel 'cd ~/onlinespec-rashomon-experiment && sbatch --exclude=gpuk 007 --export=ALL, LAM=0.1, LR=5e-5 infra/run_joint_amarel.slurm'
```

Outputs go to `/scratch/ndg53/onlinespec-rashomon/joint/lam<λ>_lr<lr>/` (`log.jsonl` plus the heads). Pull `log.jsonl` files into `results/`.

## Status

- 2026-09-26: first smoke test ran out of memory (full-vocab log-probs over padding); fixed. Smoke test ran end to end.
- 2026-09-26: grid launched, λ ∈ {0, 0.1, 1} × lr ∈ {5e-5, 1.5e-4}; job IDs in `results/jobs.txt`.
- 2026-09-26: bug: the coverage term was always NaN with zero gradient (`-x.clamp()` clamped before negating), so λ > 0 trained like λ = 0. Fixed, checked against a direct computation, and a non-finite loss now stops training. The λ > 0 jobs were cancelled and resubmitted; the λ = 0 jobs were unaffected and kept running.

## Archived outcome and disposition

**Intuition:** explicitly rewarding set coverage may make three heads cover different teacher tokens while retaining individual quality. The λ=0independent-training control and equal-candidate single-head top 3 comparison separate coverage reward from simply increasing candidate count.

**Results available here:** the smoke completed after an OOM fix; a NaN/zero-gradient coverage bug required cancelling and resubmitting λ>0jobs. The local [job record](results/jobs.txt) contains launch evidence. No final grid logs, selected hyperparameters or held-out comparative scores are archived in this folder. Final success is therefore unknown.

**Status:** launched historical experiment; comparative outcome pending evidence retrieval. Do not infer success from submitted jobs. [Canonical training source](code/train_joint.py).
