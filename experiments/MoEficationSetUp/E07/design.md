# Experiment 7: self-specializing draft heads at depth (training-time test + winner-take-all)

Pre-registered 2026-10-23, before any E7 result.

## Why

- **E6 validated an exact acceptance-length (τ) simulator** against the EAGLE-1 paper: MT-Bench tree τ 3.71 vs 3.94, HumanEval 4.28 vs 4.29.
- **B0's per-depth acceptance decays** from 0.77 at d=1 to 0.65 at d≥3, because the draft feeds on its own predicted features, which it was never trained on. That decay is the headroom. Training-time test (TTT), i.e. training on the draft's own unrolled predictions, is how HASS and EAGLE-3 address it.
- **At depth ≥ 2, errors come from each head's own feature mistakes**, so they are model-specific. That is where self-specialization might finally decorrelate drafts. Everything we tested earlier was either input-determined (depth 1) or a near-clone (E6).

**Hypothesis.** Two heads trained *jointly* with TTT unrolling and a **winner-take-all (multiple-choice learning, MCL)** loss will self-specialize on different rollout error modes. A tree whose branches come from both heads then beats the best single head's tree at the same node count. This puts the user's self-specialization intuition where E6 says it can matter. Per `prior-art/`, MCL across speculative drafts has not been done (CONDOR and LoRA-MCL are not speculative decoding; GTO uses one drafter).

## Setup

**Data.**
- Training: `cache/views/sharegpt_train_Lfinal.pt` plus its meta (exact sequences only).
- Early stopping: a fixed 100-prompt subset of `sharegpt_val`, using the macro τ_chain from the E6 simulator.
- Final evaluation: the 8 E6 eval sets, with E6's exact simulator and the `mc_sim_7b_63` tree.

**Head.** The full EAGLE-1 head (fc, decoder layer, FFN), initialized from B0. Embeddings and lm_head stay frozen. Code: `e3_views.py`, `e6_sim.py`.

**TTT unrolling** (HASS-style parallel approximation), depth U = 3:
- Unroll step 1 is ordinary teacher-forced EAGLE training.
- At unroll step k, each position's feature input is the head's own step-(k−1) prediction from the previous position, and the token is the true token.
- Attention runs over the step-k inputs.
- The loss at each step is the EAGLE loss (feature SmoothL1 + 0.1 × soft CE) against the teacher, summed over steps with equal weights.

**Optimization.**
- lr grid {1e-5, 3e-5}, at most 2 epochs, constant lr after warmup.
- Evaluate val τ_chain every 0.25 epoch and keep the best checkpoint.

## Arms

| Arm | Description | Draft compute per cycle |
|---|---|---|
| B0 | Public head | 1× |
| T1 | One head, TTT, seed 0 | 1× |
| T1s | One head, TTT, seed 1 (different data order and noise) | 1× |
| MCL2 | Two heads (A, B), both from B0, trained jointly with TTT. Per position and unroll step, the head with the lower loss gets weight 1 − ε, the other ε, with ε = 0.1. Each head unrolls on its own predictions. Symmetry is broken with different noise seeds and small weight noise. | 2× when both are used |

**Trees evaluated**, all with the same node budget as `mc_sim_7b_63`:
- B0 tree;
- T1 tree;
- each MCL head's own tree;
- MIX(T1, T1s), the seed control;
- MIX(MCL-A, MCL-B).

A MIX tree alternates children between the two heads' ranked tokens, deduplicated. Each child's subtree continues with the head that proposed it. This is the E6c mixed-tree code.

**Speedup estimate.**
- Formula: τ / (1 + F · c), where F is the number of draft forwards per cycle and c ≈ 0.036 is the draft/target cost ratio from parameter counts (0.24B / 6.7B). F doubles for MIX trees.
- Raw τ is reported alongside.

## Hypotheses and rules

Statistics: paired bootstrap over prompts, 2000 resamples, 95% CI, macro over the 8 eval sets.

| | Claim | Rule | Prior |
|---|---|---|---|
| **H7.1 (gate)** | TTT helps at our data scale | T1 tree τ − B0 tree τ ≥ +0.05 with CI > 0 | Plausible: HASS reports about +8% τ. But data is small (3000 prompts), and E5 showed overfitting risk. |
| **H7.2** | Self-specialization emerges | The MCL heads' top-1 disagreement at d = 3 is at least 2× that of the (T1, T1s) seed pair. The win share of the less-used head is ≥ 20% (no collapse). | Likely |
| **H7.3 (main)** | MCL beats seeds and the best single head | MIX(MCL-A, MCL-B) tree τ ≥ max(T1 tree τ, best single MCL-head tree τ) + 0.05 with CI > 0, **and** > MIX(T1, T1s) tree τ with CI > 0 | Uncertain; my honest guess is a small or null effect |
| **H7.4** | Gain in speedup terms | H7.3's τ gain survives the 2× draft cost in the speedup estimate | If H7.3 passes |

If H7.1 fails, the MCL arms still run, judged against B0 and the seed control. The write-up then says that our scale cannot train better single heads than B0.

## Secondary

- Per-depth conditional acceptance for every arm.
- Per-depth union gain (as in E6b) for MCL vs seeds.
- Win shares of the MCL heads by depth and by eval set: do the heads split by depth, by domain, or by token type?
- The 8-set per-set table of τ_tree.

## Result (2026-10-23)

H7.1 and H7.2 pass, and the expected complementarity at depth appears. H7.3 and H7.4 fail. Full tables are in `results/e7_report.txt`, and the figure is `results/fig_e7.png`.

All numbers are macro tree τ over the 8 eval sets. "Speedup" is the estimate τ / (1 + 0.036 · F), where F is the number of draft forward passes (5 for one head, 10 for a MIX tree).

| Draft | Tree τ | Speedup |
|---|---|---|
| B0 | 3.794 | 3.217 |
| **T1 (TTT)** | **3.848** | **3.264** |
| T1s | 3.855 | 3.269 |
| MCL-A | 3.793 | 3.217 |
| MCL-B | 3.732 | 3.165 |
| MIX(T1, T1s) | 3.854 | 2.837 |
| MIX(MCL-A, MCL-B) | 3.826 | 2.817 |

- **H7.1 PASS.** T1 − B0 = +0.055 τ [+0.051, +0.059]. This is the first method in the project to beat the original EAGLE head on broad held-out data.
- **H7.2 PASS.** The MCL heads disagree on top-1 at d=3 on 24.9% of positions, against 9.8% for the seed pair. Neither head collapses: the win share is 0.47.
- **The first real complementarity in the project, and it grows with depth.** For the MCL pair, the union gain from d=1 to d=5 is +0.50, +0.91, +1.14 [1.00, 1.28], +1.11 and +1.12 points. For the seed pair it is about 0 at every depth.
- **H7.3 FAIL.** MIX(MCL) is 0.022 below T1. Two causes:
  - the MCL heads are individually weaker;
  - the naive MIX tree splits children at every depth, which halves the depth-1 slots, where there is no complementarity.
- **H7.4 FAIL.** Running two heads doubles the draft cost, so MIX(MCL)'s speedup (2.82) is far below T1's (3.26).

**Next (E8).** Each failure mode has a design fix:
- *Depth-gated* mixing: the primary head owns depth 1, and the partner adds siblings only at depth ≥ 2.
- MCL warm-started from T1, so the heads keep T1's quality.
- A one-trunk, K-expert (LoRA) MCL head: self-specializing experts inside one draft at about 1× cost. This is the MoE intuition in its efficient form.
