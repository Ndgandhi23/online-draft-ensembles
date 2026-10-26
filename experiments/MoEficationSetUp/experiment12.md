# Experiment 12: diversity as a signal — epistemic disagreement for allocating the draft tree budget

Pre-registered 2026-10-26, before any E12 result.

## Why

**Diversity as candidates can't pay.** Self-specialized (MCL) heads complement each other at depth: the union gain is +1.1–1.2 points at d ≥ 3 (E7, E9). But extra candidates are worth ≲0.02 τ (E8).

**Diversity as a signal might.** Where the heads disagree (25% top-1 disagreement at d=3), a single head's errors are model-specific, and its own confidence may be miscalibrated by compounding feature error. Disagreement measures epistemic uncertainty. It could decide where a fixed node budget is spent.

**Prior art.** Tree-budget methods (EAGLE-2, TALON, CADDTree, AdaptiveSpec, BASTION, SpecBlock) use draft confidence only (`prior-art/e11-novelty-search.md`). Ensemble or epistemic signals for tree allocation were not found.

**The 1× cost path.** Distill the disagreement into a linear probe on the single head's hidden state, so serving costs about one head.

## Setup

**Checkpoints:**
- trunk: `e9_T1_12k`, the best single draft;
- MCL pair: `e9_MCLA_12k` and `e9_MCLB_12k`.

**Sets:** the 8 eval sets, plus `sharegpt_val` for fitting the probes and calibrators. Probes and calibrators are fitted on `sharegpt_val` only and evaluated on the 8 eval sets.

**Nodes.** Signals are logged along T1-12k's own chain, and at the children of each chain node, up to depth 6.

**Labels:**
- At each logged node (start j, depth d, rank r), the label is whether the node's token equals the teacher token, given that the path to its parent was accepted.
- Pairs that never lie on an accepted parent path are excluded.

**Features:**
- (a) T1-12k's probability of the node, path probability and entropy. This is EAGLE-2's signal.
- (b) Disagreement: MCL-A vs MCL-B at the same node context. Top-1 differ, JS divergence, and the probability the partner assigns to the node token. Each MCL head is rolled along T1-12k's path, using the true path tokens and its own features.
- (c) A probe: logistic or linear on T1-12k's hidden state ĥ at the node, trained on `sharegpt_val` to predict (b) or the acceptance label directly.

## Steps and rules

**Step 1 — signal.** Fit logistic acceptance predictors on `sharegpt_val` and score them on the 8 eval sets: (a) alone vs (a)+(b).
- *Rule H12.1:* at depth ≥ 2, (a)+(b) improves AUROC by ≥ 0.01 **or** cuts log-loss by ≥ 3% relative, with CI over prompts excluding 0.
- *Also reported:* calibration curves of (a) by depth (is single-head confidence miscalibrated at depth?).

**Step 2 — 1× probe.** (a) + (c) vs (a) alone.
- *Rule H12.2:* the probe recovers ≥ 50% of the step-1 gain.

**Step 3 — dynamic tree.** An EAGLE-2-style dynamic tree with a fixed budget of 26 nodes and max depth 6. Nodes expand greedily by predicted path acceptance, i.e. the product of predicted node acceptances.
- *Arms:* the static `mc_sim_7b_63` tree, CONF (a), CONF+PROBE (a)+(c), and CONF+DIS (a)+(b), the last as a 2×-cost reference.
- *Rule H12.3 (main):* CONF+PROBE τ ≥ CONF τ + 0.03, CI > 0. Cost: 1× plus the probe's FLOPs.

## Stated prior

- H12.1 is about 50%: EAGLE-2 already reports confidence as well calibrated.
- H12.3 is about 25%.

Steps 2 and 3 run only if H12.1 passes.

## Result (2026-10-26): H12.1 fails, so steps 2 and 3 were not run (binding gate)

Full tables are in `results/e12_report.txt`; the figure is `results/fig_e12.png`.

**Gate H12.1: fail.** At depth ≥ 2, adding the MCL disagreement features to T1-12k's confidence improves the acceptance predictor only trivially. The CIs exclude 0, but both changes are far below the thresholds.

| Measure | Change | Threshold |
|---|---|---|
| AUROC | +0.0006 [+0.0005, +0.0008] | +0.01 |
| Log-loss | −0.5% | −3% |

**Calibration.**
- Single-head confidence is well calibrated at every depth: ECE is 0.016–0.019 for the fitted model and 0.01–0.026 for the raw node probability.
- That refutes the hypothesis that miscalibration compounds with depth, and agrees with EAGLE-2's claim.
- The raw path-product probability does degrade as a conditional estimate, reaching ECE 0.09 at depth 6.

**Disagreement on its own.**
- Disagreement does track acceptance marginally. At d=3, rank-0 acceptance is 0.83 when the MCL heads agree and 0.43 when they disagree.
- T1's own confidence already captures that information. Disagreement's standalone AUROC is about 0.52.

**Conclusion.** Under a fixed distribution, diversity adds nothing a single well-trained head lacks, either as candidates (E8) or as an uncertainty signal (E12). The one setting left where it could matter is shift and novelty, which E11 tests.
