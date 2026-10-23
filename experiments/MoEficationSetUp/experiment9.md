# Experiment 9: does self-specialization grow with data scale?

Pre-registered 2026-10-24, before any E9 result.

## Why

E1–E8 (see `SYNTHESIS.md`) used at most 3000 broad training prompts. At that scale:

- Winner-take-all (MCL) heads complement each other only at depth (about 1 point of union coverage).
- That complementarity is worth at most about 0.02 τ.
- TTT gains +0.055 τ over EAGLE B0.

The one variable left that could change the conclusion is **data scale and heterogeneity**: specialization may need more varied data to exploit.

## Data

Extend ShareGPT training to **12,000 prompts**: the existing 3000 plus 9000 new prompts from the same filtered pool. The new prompts take pool indices 3300–12299, so they are disjoint from `sharegpt_train` (0–2999) and `sharegpt_val` (3000–3299).

Cache them with the same teacher and settings (`01_cache.py`, then final-layer views via `05_cache_views.py`).

Validation and evaluation are unchanged: the same `sharegpt_val` subset and the same 8 eval sets, scored with the E6 simulator.

## Arms

Recipes are the same as E7, unchanged, with early stopping on val τ:

| Arm | Data | Recipe |
|---|---|---|
| T1-3k | 3000 prompts | E7's T1 |
| T1-12k | 12,000 prompts | TTT, lr 1e-5, ≤ 2 epochs |
| T1s-12k | 12,000 prompts | as T1-12k, seed 1 |
| MCL2-12k | 12,000 prompts | separate-head MCL pair, ε = 0.1, from B0, lr 1e-5 |

Trees: depth-gated MIX(T1-12k, MCL-A-12k) and MIX(MCL-A-12k, MCL-B-12k), with g chosen on val.

## Hypotheses and rules

All comparisons are macro over the 8 sets, using a paired bootstrap with 95% CI.

| Hypothesis | Rule |
|---|---|
| **H9.1** TTT scales with data | T1-12k tree τ ≥ T1-3k + 0.03 |
| **H9.2** Specialization grows with data | The MCL-12k union gain at d = 3 is ≥ 2.0 points (2× the E7 value of 1.1), and its top-1 disagreement is ≥ the E7 value |
| **H9.3** Specialization pays at scale | The best depth-gated tree τ ≥ T1-12k + 0.05, with an estimated speedup at least that of T1-12k |

If H9.2 or H9.3 fails, the draft-diversity line is closed as a negative result, with the mechanism in `SYNTHESIS.md`.

**Stated prior:** H9.1 likely; H9.2 and H9.3 unlikely.
