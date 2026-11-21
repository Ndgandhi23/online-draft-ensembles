# 15. Typical acceptance across thresholds, with task accuracy (2026-11-20)

**Question** (queue item 12). In 14, one typical-acceptance threshold made the order heads write different text but kept mean speed and log-prob equal. Across thresholds, does data order change whether an answer is right? And is that more than any perturbation would do?

**Setup.** Same as 14 (Vicuna-7B-v1.3, EAGLE-1, 26-node tree, T = 0.7, extra token greedy, so decoding is deterministic), at greedy and ε = 0.25, 0.09, 0.03, 0.01 (α = √ε, inside Medusa's 0.01–0.25 sweep). Heads: start, h1, h2, h3. Tasks:
- GSM8K: probe (200 weak-head run, 100 4-domain run) and 500 test problems; last number vs gold.
- HumanEval (164) and MBPP+ (378) with the hard run's code-trained heads; pass@1 by EvalPlus tests.

Checks: the heads never saw GSM8K test. HumanEval has no overlap with CodeAlpaca, and MBPP+ has 3 overlapping problems (dropping them changes nothing). Our scoring path passes the benchmarks' reference solutions (163/164, 378/378).

Flip rate = share of problems where h1–h3 aren't all right or all wrong. **Seed baseline:** Vicuna alone, sampling at T = 0.7 with 3 seeds, same problems. It shows how often answers flip from chance alone.

**Results.**

| Task | Flip rate across orders, greedy | Across orders, typical (ε 0.25 → 0.01) | Across seeds |
|---|---|---|---|
| GSM8K test (2 runs) | 0.6–0.8% | 12–17% | 21% |
| GSM8K probe (2 runs) | 0.5–1% | 11–19% | 24% |
| HumanEval | 0% | 6–10% | 13% |
| MBPP+ (base tests) | 0.5% | 11–20% | 22% |

- **Flips grow as verification loosens** (MBPP+ 11% → 20%, weak-head GSM8K test 12% → 16%) but stay at or below the seed rate. The loosest MBPP+ point (19.6% [15.6, 23.8]) overlaps the seed rate (22.1% [18.0, 26.5]).
- **No head is better on average.** Only 2 of 24 order-head gaps (largest pair, typical settings) have a CI excluding 0; about 1.2 are expected by chance. Their signs differ, and the leading head changes from threshold to threshold.
- **Accuracy falls as verification loosens, about equally for every head.** Greedy → ε = 0.01: GSM8K test 12% → 8–12%; GSM8K probe 17% → 9–12%; MBPP+ 18% → 12–14%; HumanEval 9.8% → 7–9%. Vicuna-7B is weak throughout: GSM8K ~12%, HumanEval ~10%, MBPP+ ~18% under greedy.
- **Start head vs trained heads:** within ±2–4 points of the order heads' mean on every task, with no consistent sign. On MBPP+ at ε ≤ 0.03 the start head is 2–4 points lower.
- **Speed:** typical acceptance adds +0.2 to +0.8 tokens/step over greedy, about equally for every head. Order changes mean accepted length by under 0.1. Per-prompt sd across orders grows from 0.06–0.11 (greedy) to 0.21–0.29 (ε = 0.01). The share of prompts where h1–h3 write different text goes from 6–26% (greedy) to 89–100%.

**Follow-ups (CPU, from the saved scores).**
- **Orders and seeds flip largely the same problems.** Under typical acceptance, a problem that flips across seeds flips across orders 32% of the time, against 10% when the seeds agree (pooled). All 24 typical rows point the same way, and 23 have one-sided Fisher p < 0.05. 39–69% of order flips land on seed-flip problems (18% for HumanEval at ε 0.25), against the 13–27% you'd get if the two were unrelated. So order flips concentrate on problems the target is already unsure about. Not entirely, though: about half of order flips happen on problems where the 3 seeds agree.
- **Order still flips less than seeds after adjusting for accuracy.** Counting only problems solved at least once by any head, setting or seed (44–240 per set), orders flip 22–43% under typical acceptance against 41–61% for seeds. Orders are lower in every row. The CI excludes 0 in 15 of 24 typical rows; most of the 9 that overlap are HumanEval (all 4 settings) and MBPP+ at ε ≤ 0.03, the smallest pools or loosest settings. Under greedy it is 0–2% against 41–61%.
- So the "weaker seed" reading holds after the two checks. Caveat: the "solved once" pool gets 20 tries from the heads (4 heads × 5 settings) but only 3 from the seeds, so it leans toward problems the heads solve. That biases the comparison toward finding more order flips, not fewer.

**Lessons.**
- Under lossy verification the multiplicity becomes consequential for single answers: which data order the draft saw decides right vs wrong on roughly 1 problem in 8 (6–20% by task and threshold), against under 1% with greedy.
- It behaves like sampling noise, not like a better or worse head: no order head is more accurate on average, and order flips answers somewhat less often than resampling the target does. Data order acts like a weaker random seed on the output.
- The cost of loosening verification (lower accuracy) is shared by every head, so choosing among order heads can't recover it.
- With lossless verification order doesn't matter (11–13); with lossy verification it matters per answer, but no more than chance (here). So in both regimes the multiplicity is unusable: there's nothing systematic for an ensemble or a selector to exploit.

**Caveats.** Vicuna-7B gets only 10–18% right, so flips are bounded by how few answers are right. 3 orders per run, final heads only; EAGLE-1 only. One temperature (0.7). The seed baseline samples the target freely; typical acceptance is deterministic given the head, so "like a seed" compares two kinds of variation, not one mechanism. GSM8K scoring is the last number in the text; reference solutions confirm the code scoring, but GSM8K extraction was only checked by hand on examples.

**Prior work.** Medusa (2401.10774) checks quality only with MT-Bench scores. Revisiting Lossy Verification (2607.26627) measures accuracy under lossy rules for one draft per target and never compares drafts. Item 13 (AutoJudge, Judge Decoding, DIVERSED, SpecCascade) is still to check.

**Source.** `experiments/typical-acceptance/` (`EXPERIMENT.md`, `code/decode_tasks.py`, `sample_seeds.py`, `score_tasks.py`, `sweep_eval.py`, `build_prompts.py`); tables in `results/sweep.md`, `results/sweep_no_overlap.md` and `results/flip_overlap.md` (`code/flip_overlap.py`); raw per-token rows in `results/raw/`. Amarel jobs 64094487–521 (sweep), 64096048–51 (seeds), 64097862 and 64098072 (scoring); 34 GPU-h.
