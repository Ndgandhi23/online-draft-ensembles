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
ssh amarel 'cd ~/onlinespec-rashomon-experiment && sbatch --exclude=gpuk007 --export=ALL,LAM=0.1,LR=5e-5 infra/run_joint_amarel.slurm'
```

Outputs go to `/scratch/ndg53/onlinespec-rashomon/joint/lam<λ>_lr<lr>/` (`log.jsonl` plus the heads). Pull `log.jsonl` files into `results/`.

## Status

- 2026-09-26: first smoke test ran out of memory (full-vocab log-probs over padding); fixed. Smoke test ran end to end.
- 2026-09-26: grid launched, λ ∈ {0, 0.1, 1} × lr ∈ {5e-5, 1.5e-4}; job IDs in `results/jobs.txt`.
- 2026-09-26: bug: the coverage term was always NaN with zero gradient (`-x.clamp()` clamped before negating), so λ > 0 trained like λ = 0. Fixed, checked against a direct computation, and a non-finite loss now stops training. The λ > 0 jobs were cancelled and resubmitted; the λ = 0 jobs were unaffected and kept running.
- 2026-09-27: all six runs finished. Tables in `results/summary.md`. On val, the coverage term barely moves coverage: λ = 0.1 gives +0.2 to +0.5 points of cover@1 over λ = 0 (one seed, likely noise), and λ = 1 is worse on every measure. In every run, three heads' top-1 (cover@1 0.83–0.85) stays below one head's own top-3 (0.88), so the gate fails for this loss.
- 2026-09-27: round 2, seven loss variants at lr 1.5e-4 (compare against `lam0_lr1.5e-4`): `reweight` α = 1, 3 (upweight positions where every other head's top-1 misses); `seqreweight` α = 3 (same, head k only looks at heads before it); `margin` λ = 0.1, 1 (coverage on a smooth "y* is ranked first" instead of probability); `seqresidual` (head k fits the target with earlier heads' top-1 tokens removed); `mcl` α = 0.1 (relaxed multiple choice learning: each position's soft-CE goes to the head closest to y*). Job IDs in `results/jobs.txt`.
- 2026-09-27: round 3. Added `--target hard` (fit the target's greedy token y* instead of its distribution), `--anchor` (keep some plain training on residual heads), and a `cover_distinct` metric (head k takes its best token not already taken, as a tree would). Launched: hard-target λ = 0 baseline (a hard target may also raise one head's top-3, so the bar moves), `seqresidual` hard, `seqresidual` hard with anchor 0.5. Two round-2 jobs landed on a 24 GB RTX 3090 (gpu017) and were resubmitted excluding it. Round-2 jobs that started before this change don't log `cover_distinct`.

## Prior-art status of each loss

Checked against `prior-art/ensemble-speculative-decoding-landscape.md` (sweeps up to 2026-09-23). "Explored" means the idea exists; the open part is applying it to feature-conditioned draft heads that share one tree.

| Loss | Status | Closest work |
|---|---|---|
| `coverage` (−log(1 − ∏(1 − q_j(y*)))) | Open across drafts; explored for one draft | HASS Recall@k ablation, GTO (one drafter); tensor-decomposition MTP (joint heads, mixture likelihood, collapsed) |
| `margin` (rank-aware coverage) | Open across drafts; one-draft analogue exists | GTO (smooth max over one tree's branches) |
| `reweight`, `seqreweight` (upweight the others' misses) | **Explored as a general idea**: boosting. Token-level boosting of drafts is open | SpecInfer (prompt-level boost-tuning of drafts); EnsemW2S (token-level boosting, not drafting) |
| `seqresidual` (fit what earlier heads leave uncovered) | **Explored as a general idea**: gradient boosting / residual fitting. Not found for drafts | BoostLLM (stage-wise residual adapters, not drafting); D²SD (second drafter at the first one's rejection points, inference only) |
| `mcl` (winner-take-all) | **Explored in general ML and LMs**, not as drafts | Multiple choice learning (2012, 2016), LoRA-MCL, CONDOR; known risk: one head wins everything |
| `--target hard` (fit y* instead of p) | **Explored**: the choice of draft training target/divergence is well studied | DistillSpec and acceptance-aware losses (VAT, LK losses) |
| The ceiling argument (with shared inputs, the best K-slot set is the top-K of one predictor of y*) | **Explored**: standard Bayes-optimal top-K / multi-draft verification theory | SpecTr, "Towards Optimal Multi-draft Speculative Decoding" |
- 2026-10-22: rounds 2–3 finished. `results/rescore_test.jsonl` (rescored on 2026-10-19) has `cover_distinct` for every run on test. **Correction to the round-1 conclusion:** scored the way a tree uses them (each head takes its best token not already taken), three heads beat their own best head's top-3 in 13 of 15 runs, by 0.7–1.7 points. Best: `mcl` 0.904 vs 0.891 (its best head's top-3) and vs 0.883 for the best independent-set head. One seed; the three heads cost 3× the training and drafting of one head, so the equal-compute single head is still untested.
