# 16. Lossless sampling control and accuracy-adjusted agreement (2026-11-28)

**Question.** In 15, which seed head decodes changes right vs wrong on 6–20% of problems under typical acceptance. Is that the lossy rule, or would any sampling at T = 0.7 do the same? And do the conclusions survive a metric that adjusts for accuracy? Raw flip rates don't, and Vicuna-7B gets only 10–18% right.

**Setup.**
- Lossless control: EAGLE-1 tree rejection sampling at T = 0.7 (`decode_tasks.py --verify sample`, with the bonus-token temperature fixed). Each head's output distribution is then exactly the target's. 3 sampling seeds, shared by all heads, so at a given seed only the head differs. Runs `set` and `set_g_mixed4` on GSM8K test (500), `set_g_hard` on HumanEval (164) and MBPP+ (378). No probe sets.
- Agreement: discrete CAPA (Goel et al. 2025, 2502.04313), i.e. error consistency, κ = (observed − chance agreement) / (1 − chance agreement). κ = 0 means no more alike than independent models with the same accuracy. For GSM8K there's also an answer κ, which counts two different wrong numbers as disagreement. κ is the mean over the 3 pairs in a group.
- Disagreement vs resampling = (1 − κ of a group) / (1 − κ of Vicuna alone across 3 sampling seeds). 1 means as random as resampling the target; below 1 means less.
- Realizable fraction (lossless greedy speed): split-half selector gain / second-half oracle gain, from `selector_check.py`.
- All CPU read-outs from saved scores (`capa.py`, `sample_eval.py`, `selector_check.py`); results in `../experiments/typical-acceptance/results/`.

**Results.**

| Verification | Seed heads: disagreement vs resampling |
|---|---|
| Greedy | 0.00–0.03 |
| Typical, ε 0.25 | 0.43–0.72 |
| Typical, ε 0.01 | 0.80–1.08 |
| Lossless sampling | 0.86–1.18 |

- **The control checks out.** Under lossless sampling every head matches Vicuna alone in accuracy (GSM8K 9.9% vs 10.1%; MBPP+ 14.5% vs 14.1%; HumanEval 10.9% vs 12.4%, within CI). One head across sampling seeds agrees exactly as much as Vicuna alone across seeds (κ 0.24 vs 0.24 GSM8K, 0.36 vs 0.39 MBPP+).
- **Under lossless sampling the head acts as a new sample.** At the same sampling seed, h1–h3 write identical text on 0–2% of prompts. Their disagreement is 0.86–1.18 of resampling, so swapping heads is about the same as redrawing.
- **Typical acceptance sits between greedy and sampling.** At ε 0.25 swapping heads is about half as random as resampling. At ε 0.01 it is 0.80–1.08, and the CI includes 1 on HumanEval and MBPP+.
- **Start head vs seed heads:** slightly more disagreement than among seed heads (e.g. GSM8K test ε 0.03: 0.94–0.98 vs 0.78–0.81), with no accuracy edge.
- **Answer κ is lower than correctness κ** on GSM8K (e.g. 0.23 vs 0.38 at ε 0.01): heads that are both wrong often give different wrong numbers.
- **Selector (lossless greedy speed):** a selector that watches the first half captures 6% [0, 11] of the oracle's per-prompt headroom overall. Official heads: −9% to 12%, all CIs include 0. Weak `gsm_shift` head: 18–19% (CIs exclude 0), which is +0.014–0.016 tokens/step on 2.3.

**Lessons.**
- Under sampling, which head drafts reshuffles the output the way a new random seed does, and the output distribution doesn't change. So 15's flips aren't specific to the lossy rule; they're what any stochastic decoding does when the draft changes.
- The looser the verification, the closer swapping heads gets to resampling the target. In no regime is it more than resampling, and in no regime is one head better.
- Under greedy the heads give the same answers, and the per-prompt speed differences can't be picked in advance (6% realizable).

**Caveats.** Same as 15: Vicuna-7B is weak (10–18%), 3 seed heads per run, final heads only, EAGLE-1 only, one temperature. CAPA here is the discrete version (we kept final answers, not probabilities). The answer κ takes chance agreement on a wrong number as 0, so it is an upper bound. Sampling seeds are shared across heads, which slightly favours agreement between heads at the same seed.

**Prior work.** CAPA is from Goel et al. (2502.04313); our flip rate is Marx et al.'s (2020) ambiguity on correctness. See 15 for lossy-verification papers.
