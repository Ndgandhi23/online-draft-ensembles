# 15. Typical acceptance across thresholds, with task accuracy (2026-11-20)

**Question** (queue item 12). In 14, one typical-acceptance threshold made equally good heads write different text but kept mean speed and log-prob equal. Across thresholds, does which head you happened to train change whether an answer is right? And is that more than any perturbation would do?

**Setup.** Same as 14 (Vicuna-7B-v1.3, EAGLE-1, 26-node tree, T = 0.7, extra token greedy, so decoding is deterministic), at greedy and ε = 0.25, 0.09, 0.03, 0.01 (α = √ε, inside Medusa's 0.01–0.25 sweep). Heads: start, h1, h2, h3. h1–h3 differ only in training seed: online training starts from the same checkpoint with no dropout or hidden-state noise, so the seed's only effect is the shuffle (data order). Below, "seed heads" means h1–h3, and "sampling seeds" means the target's own randomness. Tasks:
- GSM8K: probe (200 weak-head run, 100 4-domain run) and 500 test problems; last number vs gold.
- HumanEval (164) and MBPP+ (378) with the hard run's code-trained heads; pass@1 by EvalPlus tests.

Checks: the heads never saw GSM8K test. HumanEval has no overlap with CodeAlpaca, and MBPP+ has 3 overlapping problems (dropping them changes nothing). Our scoring path passes the benchmarks' reference solutions (163/164, 378/378).

Flip rate = share of problems where h1–h3 aren't all right or all wrong. **Sampling-seed baseline:** Vicuna alone, sampling at T = 0.7 with 3 sampling seeds, same problems. It shows how often answers flip from chance alone.

**Results.**

| Task | Flip rate across seed heads, greedy | Across seed heads, typical (ε 0.25 → 0.01) | Across sampling seeds |
|---|---|---|---|
| GSM8K test (2 runs) | 0.6–0.8% | 12–17% | 21% |
| GSM8K probe (2 runs) | 0.5–1% | 11–19% | 24% |
| HumanEval | 0% | 6–10% | 13% |
| MBPP+ (base tests) | 0.5% | 11–20% | 22% |

- **Flips grow as verification loosens** (MBPP+ 11% → 20%, weak-head GSM8K test 12% → 16%) but stay at or below the sampling-seed rate. The loosest MBPP+ point (19.6% [15.6, 23.8]) overlaps the sampling-seed rate (22.1% [18.0, 26.5]).
- **No head is better on average.** Only 2 of 24 head gaps (largest pair, typical settings) have a CI excluding 0; about 1.2 are expected by chance. Their signs differ, and the leading head changes from threshold to threshold.
- **Accuracy falls as verification loosens, about equally for every head.** Greedy → ε = 0.01: GSM8K test 12% → 8–12%; GSM8K probe 17% → 9–12%; MBPP+ 18% → 12–14%; HumanEval 9.8% → 7–9%. Vicuna-7B is weak throughout: GSM8K ~12%, HumanEval ~10%, MBPP+ ~18% under greedy.
- **Start head vs trained heads:** within ±2–4 points of the seed heads' mean on every task, with no consistent sign. On MBPP+ at ε ≤ 0.03 the start head is 2–4 points lower.
- **Speed:** typical acceptance adds +0.2 to +0.8 tokens/step over greedy, about equally for every head. The training seed changes mean accepted length by under 0.1. Per-prompt sd across seed heads grows from 0.06–0.11 (greedy) to 0.21–0.29 (ε = 0.01). The share of prompts where h1–h3 write different text goes from 6–26% (greedy) to 89–100%.

**Follow-ups (CPU, from the saved scores).**
- **Seed heads and sampling seeds flip largely the same problems.** Under typical acceptance, a problem that flips across sampling seeds flips across seed heads 32% of the time, against 10% when the sampling seeds agree (pooled). All 24 typical rows point the same way, and 23 have one-sided Fisher p < 0.05. 39–69% of head flips land on sampling-flip problems (18% for HumanEval at ε 0.25), against the 13–27% you'd get if the two were unrelated. So head flips concentrate on problems the target is already unsure about. Not entirely, though: about half of head flips happen on problems where the 3 sampling seeds agree.
- **Seed heads still flip less than sampling seeds after adjusting for accuracy.** Counting only problems solved at least once by any head, setting or seed (44–240 per set), seed heads flip 22–43% under typical acceptance against 41–61% for sampling seeds. Heads are lower in every row. The CI excludes 0 in 15 of 24 typical rows; most of the 9 that overlap are HumanEval (all 4 settings) and MBPP+ at ε ≤ 0.03, the smallest pools or loosest settings. Under greedy it is 0–2% against 41–61%.
- So the "weaker seed" reading holds after the two checks, at least at moderate thresholds. With accuracy-adjusted agreement (CAPA, see 16), heads are about half as random as resampling at ε 0.25 and 0.80–1.08 at ε 0.01, where the CI includes 1 on code. Caveat: the "solved once" pool gets 20 tries from the heads (4 heads × 5 settings) but only 3 from the sampling seeds, so it leans toward problems the heads solve. That biases the comparison toward finding more head flips, not fewer.

**Lessons.**
- Under lossy verification the multiplicity becomes consequential for single answers: which of several equally good drafts you trained decides right vs wrong on roughly 1 problem in 8 (6–20% by task and threshold), against under 1% with greedy.
- It behaves like sampling noise, not like a better or worse head: no seed head is more accurate on average, and swapping heads flips answers less than or about as often as resampling the target does (less at moderate ε, about the same at ε 0.01; 16). The draft's training seed acts like a sampling seed on the output, a weaker one at moderate thresholds.
- The cost of loosening verification (lower accuracy) is shared by every head, so choosing among seed heads can't recover it.
- With lossless verification the training seed doesn't change answers (11–13); with lossy verification it does per answer, but no more than chance (here). So in both regimes the multiplicity is unusable: there's nothing systematic for an ensemble or a selector to exploit.

**Caveats.** Vicuna-7B gets only 10–18% right, so flips are bounded by how few answers are right. 3 seed heads per run, final heads only; the seed only varies data order (heads trained from scratch with different seeds may differ more); EAGLE-1 only. One temperature (0.7). The sampling-seed baseline samples the target freely; typical acceptance is deterministic given the head, so "like a seed" compares two kinds of variation, not one mechanism. GSM8K scoring is the last number in the text; reference solutions confirm the code scoring, but GSM8K extraction was only checked by hand on examples.

**Prior work.** Medusa (2401.10774) checks quality only with MT-Bench scores. Revisiting Lossy Verification (2607.26627) measures accuracy under lossy rules for one draft per target and never compares drafts. Item 13 (read 2026-11-28): AutoJudge (2504.20039), Judge Decoding (2501.19309), DIVERSED (2604.07622) and SpecCascade (2405.19261) each use one draft per target pair and report only aggregate accuracy. None compares equally good drafts under a lossy rule, counts per-problem flips, or compares against resampling the target. DIVERSED's Table 3 swaps in a fine-tuned draft, but only under lossless SD. Mentored Decoding (2609.30474, theory) argues the drafter's identity can change output quality under lossy rules and proposes picking a drafter from a pool by a boosting criterion; it has no experiment on seed drafts. So the gap holds as far as these papers go.

**Source.** `experiments/typical-acceptance/` (`EXPERIMENT.md`, `code/decode_tasks.py`, `sample_seeds.py`, `score_tasks.py`, `sweep_eval.py`, `build_prompts.py`); tables in `results/sweep.md`, `results/sweep_no_overlap.md` and `results/flip_overlap.md` (`code/flip_overlap.py`); raw per-token rows in `results/raw/`. Amarel jobs 64094487–521 (sweep), 64096048–51 (seeds), 64097862 and 64098072 (scoring); 34 GPU-h.
