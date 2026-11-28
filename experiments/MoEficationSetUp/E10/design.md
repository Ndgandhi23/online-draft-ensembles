# Experiment 10: token-level boosting inside one TTT draft ("cover what's missed" at 1× cost)

Pre-registered 2026-10-24, before any E10 result.

## Why

The multi-draft diversity line is closed (E1–E9, `SYNTHESIS.md`). Separate or specialized drafts do cover what each other miss at depth, by about 1.2 points, but a second draft costs about 2× the draft compute. What works is single-draft training-time test (TTT) plus data: T1-12k gives τ 3.890, +0.097 over EAGLE B0, and was still improving at its 2-epoch cap.

The user's intuition is about coverage of the tokens a draft misses. The 1×-cost version of that idea is **token-level boosting**: during TTT, upweight the positions and unroll steps where the draft currently misses the teacher token, so the draft's capacity specializes on its own failures. Per `prior-art/`, per-token weighting on rejected tokens has not been done in speculative decoding (SpecInfer filters at the prompt level; EnsemW2S is not speculative decoding).

## Setup

- **Data:** the E9 12k training set (11,918 exact sequences). Validation uses the same 100-prompt `sharegpt_val` subset. Evaluation covers the 8 sets with the E6 simulator.
- **Common start:** every arm continues from `cache/ckpt/e9_T1_12k.pt` (T1-12k). Each runs 2 more epochs of TTT (U = 3, lr 1e-5, E7 recipe), with early stopping on val chain τ.

## Arms

| Arm | Loss weighting per (position, unroll step) |
|---|---|
| T1-long | Uniform: plain TTT continued. Controls for the extra training. |
| BOOST-miss(α) | w = 1 + α · 1[teacher token ∉ draft top-2], with α ∈ {1, 3}. The indicator is computed from the current model's step output and detached. |
| BOOST-focal(γ) | w = (1 − p_draft(teacher token))^γ, with γ ∈ {1, 2}, detached, then normalized so the mean weight in each batch is 1. |

Weights are applied to the full EAGLE loss (feature regression plus soft CE) at that position and step. BOOST-miss is also normalized to mean 1 per batch, so the effective learning rate is unchanged.

Hyperparameters (α, γ) are chosen on val tree τ; the eval sets are never used to choose. Each family keeps only its best value.

## Hypotheses and rules

Macro tree τ over the 8 eval sets; paired bootstrap over prompts, 2000 resamples, 95% CI.

- **H10.1 (informational):** extra TTT training helps. T1-long − T1-12k ≥ +0.02.
- **H10.2 (main):** the better boosting family, chosen on val, reaches tree τ ≥ T1-long + 0.03 with CI > 0. No eval set may lose more than 0.05 τ against T1-long.
- **H10.3:** the boosting gain is larger on entropy-Q4 start positions and at depth ≥ 3 (per-depth conditional acceptance) than elsewhere.

**Stated prior:**
- H10.1: likely a small gain, since the 2-epoch cap was binding.
- H10.2: uncertain. Focal-type reweighting often trades calibration on easy tokens for gains on hard ones. Tree acceptance depends on the whole ranking, so the net effect could have either sign.

## Cost

Inference cost is zero, the same as T1. The training cost is identical, apart from computing the weights.

## Result (2026-10-24): boosting does not help

Full tables are in `results/e10_report.txt`; the figure is `results/fig_e10.png`.

| Arm | Macro tree τ | Est. speedup |
|---|---|---|
| B0 | 3.794 | 3.22 |
| T1-12k | 3.890 | 3.30 |
| **T1-long** | **3.904** | **3.31** |
| miss α=1 (selected on val) | 3.890 | 3.30 |
| focal γ=1 | 3.879 | 3.29 |

- **H10.1 FAIL.** Continued training adds +0.014 τ, which is real but below the +0.02 threshold.
- **H10.2 FAIL.**
  - The miss family scores −0.014 against T1-long.
  - The focal family scores −0.025.
- **H10.3 not supported.** Reweighting toward missed tokens hurts most at depth ≥ 3, and focal hurts the most.
- **Caveat.** The boosted arms early-stopped at step 910, while T1-long ran to step 1460, so part of the gap is less training. Even so, boosting at best only ties T1-12k.
