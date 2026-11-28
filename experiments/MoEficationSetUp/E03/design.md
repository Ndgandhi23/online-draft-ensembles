# Experiment 3: diversity of information (teacher-layer views) vs diversity of parameters

Pre-registered 2026-10-20, before any E3 result.

## Why

E0 showed that drafts which differ only in their parameters miss the same tokens. Their union@2 gains at most 0.4 points, and a perfect per-position chooser gains only about 1–2. E1 showed that FFN capacity is not the bottleneck. The working explanation: misses are set by the input, because every draft reads the same teacher final-layer feature. If that holds, decorrelated errors need drafts that read *different information*. Here, each draft reads hidden states from a different teacher layer (a "view").

EAGLE-3 already fuses low, mid and high layers into **one** draft. The question here is whether views carry *complementary* errors, and whether an ensemble or mixture over views beats a single draft that fuses all of them.

## Data

- Cache: `cache/views/` (`code/05_cache_views.py`). Teacher layers 8, 16, 24 and final, for every token.
- Training mix: GSM8K train plus Spider train. The last 100 prompts of each domain are val.
- Test: gsm_test, Spider dev, MBPP (zero-shot).
- All arms, including the baseline, use the labels in `views/*_meta.pt`. The new cache's labels differ from the old `.pt` caches on about 0.2% of positions, so arms are compared only within E3.

## Arms

Each arm is a full EAGLE-1 head (fc, one decoder layer, FFN), warm-started from the public head, trained with:

- teacher forcing on sequences;
- the same loss (feature SmoothL1 to the final-layer h_{j+1} plus 0.1 × soft CE);
- EAGLE's input-feature noise;
- the same number of optimizer steps and the same hyperparameters for every arm.

| Arm | Input feature at j | Draft compute per step | Params |
|---|---|---|---|
| V_final | final layer (standard EAGLE) | 1× | 1× |
| V24, V16, V8 | teacher layer 24 / 16 / 8 | 1× | 1× each |
| V_fused | concat(8, 16, 24, final) → fc (EAGLE-3 style) | about 1× (wider fc only) | about 1.1× |
| B0 (reference) | final layer, public head, no training | 1× | 1× |

## Gate (E0 rule, applied to views)

Complementarity is present if some pair (V_final, V_L) reaches a filled union@2 at least 1 point above the better single model's top-2 on some test set. Filled union@2 means top1 ∪ top1, filled to 2 unique tokens. Significance comes from a paired bootstrap over prompts.

## Comparisons

All are reported at N = 1..8, with the primary readout at N = 2 and N = 4.

1. **V_fused vs V_final** (both at 1× compute): does more information in one draft help? This is the EAGLE-3 effect at our scale.
2. **Pooled views vs V_final** at equal N. The pooled set is round-robin over {V_final, V24, V16} (K = 3, 3× compute). V8 is added if it passes the gate.
3. **Pooled views vs V_fused, and vs 3 seeds of V_final pooled** (parameter-diversity control). This is the decisive test of the hypothesis "information diversity beats parameter diversity".

**Rule:** information-diversity is supported if comparison 3 (pooled views vs the 3-seed V_final ensemble) is at least +1 point at N = 2, with the CI excluding 0, on at least 2 of the 3 test sets. If V_fused beats the pooled views, the right design is fusion (one draft, more information), not an ensemble.

## Stated prior

- The single views V24 and V16 will be weaker than V_final.
- Complementarity will be larger than E0's but modest, about +0.5 to 1.5 points.
- V_fused will be the best overall at 1× compute.

## Limits

- Coverage is one step. Multi-step drafting with non-final views would need the draft to predict view-L features; this is deferred.
- The teacher is 4-bit.

## Result (2026-10-20)

**Gate absent; rule not supported.** Full tables are in `results/e3_report.md`; figures are `results/fig_e3.png` and `results/fig_e3_delta.png`.

- **Pooled views vs pooled seeds, at N=2:** GSM −1.37, Spider −1.01, MBPP −3.81 points. All CIs are below 0.
- **V_fused vs V_final:** about equal (+0.04 at N=2).
- **Pooled seeds vs V_final:** about 0. Parameter diversity again adds nothing.
- **Error decorrelation vs member quality.** Views do decorrelate errors more than seeds do:
  - rescue rate 14–23% vs 10%;
  - oracle selector +1.2–2.1 vs +0.9 points (GSM).

  But each view is much weaker on its own (GSM top-1: V24 78.1, V16 60.1, V8 37.9, V_final 83.3). So, by the ensemble decomposition, the pool loses.
- **Caveat:** the budget was small (185 steps). Under-trained views and the zero-initialised fused slots may account for part of this.
- **Side result:** fine-tuning the full head on in-domain data is the largest effect seen so far.
  - V_final top-1: GSM 83.3 and Spider 87.7.
  - B0 top-1: GSM 79.3 and Spider 81.9.
  - On unseen MBPP, V_final is slightly below B0 (81.5 vs 82.6).
