# Post-midpoint results

Experiments run after the midpoint check-in (`../milestone-2-midpoint/`), continuing its numbering (01–10 are in `../milestone-2-midpoint/init-results/`). Each has the question, setup, results, lessons and caveats.

The question: why is draft multiplicity real but unusable? Equally good draft heads that differ only in training seed pick different top tokens (in online training the seed's only effect is data order, so "order heads" below are seed heads), but a draft tree with lossless verification only gains where exactly one head covers the target's token.

| # | Experiment | Queue item | Outcome |
|---|---|---|---|
| 11 | "Neither covers" | 9 | Shared misses: positions every head, including the start checkpoint, already missed |
| 12 | "Both cover" | 8 | Near-ties: 75–90% are the two heads ranking the same two tokens in opposite order |
| 13 | Real tree decoding across orders | 7 | Order doesn't change mean speed (gaps < 0.03 tokens/step) but shifts single prompts by ~0.1; first-position coverage explains little of which head wins a prompt |
| 14 | Typical acceptance (lossy) across data orders | 10 | Outputs now differ across orders on 83–95% of prompts, but mean speed and quality stay the same (gaps ≤ 0.06 tokens/step, ≤ 0.008 log-prob/token) |
| 15 | Typical acceptance across thresholds, with GSM8K / HumanEval / MBPP+ accuracy | 12 | Which seed head decodes decides right vs wrong on 6–20% of problems (greedy: under 1%), less often than or about as often as resampling the target (13–24%) and mostly on the same problems; no head more accurate on average |
| 16 | Lossless sampling control; accuracy-adjusted agreement (CAPA); selector realizable fraction | — | Under lossless sampling, swapping heads is about as random as resampling (0.86–1.18) with accuracy unchanged; under typical acceptance 0.43–0.72 (ε 0.25) to 0.80–1.08 (ε 0.01); greedy ~0. A selector captures 6% of per-prompt speed headroom |

## Setup shared by all of them

- Vicuna-7B-v1.3 target, EAGLE-1 heads, the 3 order-only heads (same lr, different shuffle) from the online `set` runs: weak `gsm_shift` head on GSM8K / Spider (`set`), official head on 4 domains (`set_g_mixed4`), official head on code / MATH / En→De / En→Zh (`set_g_hard`).
- Only the final heads (round 99) were saved, so everything here is at the end of the stream.
- Code in `../experiments/online-set/code/`, results in `../experiments/online-set/results/`.
- GPU jobs run on Amarel through SLURM (`run_decode_order.slurm`), never on the login node.
