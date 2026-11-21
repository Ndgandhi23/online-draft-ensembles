# Typical acceptance across data orders: threshold sweep with task accuracy

Status: done 2026-11-20, results in `post-midpoint/15-typical-sweep.md` and `results/sweep.md`. Follows `post-midpoint/14-typical-acceptance.md` (one threshold, no accuracy).

## The experiment, simply

We have 3 draft heads that differ only in the order they saw the training data. With normal (greedy) verification, the target model checks every guess, so the output is always the target's own text, whichever head drafted it. The heads can only change speed, and they don't.

Typical acceptance is looser: the target keeps a drafted token if it finds the token "likely enough", even when it isn't the target's top pick. So the head's own guesses end up in the output. We already ran it once at the Medusa code's default threshold:
- The 3 heads wrote different text on 83–95% of prompts.
- Average speed and log-prob were the same across heads.

This experiment turns that one point into a curve. We run several thresholds from strict to loose. At each one we measure how much the output depends on data order, and whether the answers are still correct.

## Why we're doing it

- The final's third part is "does looser verification make the multiplicity visible?" One threshold can't answer that, because a looser one might separate the heads more.
- Lesia asked for task accuracy. We use GSM8K for math and HumanEval and MBPP+ for code. Right now the "quality doesn't change" claim rests only on log-prob, which is weak (it rewards bland text).

## Setup

- **Same as 14**: Vicuna-7B-v1.3, EAGLE-1, 26-node tree, temperature 0.7. Heads: start, h1, h2, h3 and h1 again (the determinism check). The extra token after each accepted run stays greedy, so decoding is deterministic.
- **Thresholds.** A token is kept if p(token) > min(ε, α · exp(−entropy)) with α = √ε, as in Medusa (Section 2.3.1, 3.3.2; the rule is from Hewitt et al. 2022). The paper names no default; ε = 0.09, α = 0.3 is the Medusa code's default. Medusa's own sweep is ε = 0.01 to 0.25 (Figure 5), so all our points sit inside it. First token after each run is greedy, as in Medusa.

  | Setting | ε | α | Status |
  |---|---|---|---|
  | Greedy (lossless) | — | — | done (13) on probe prompts |
  | Strict | 0.25 | 0.5 | new (top of Medusa's range) |
  | Default | 0.09 | 0.3 | done (14) on probe prompts |
  | Loose | 0.03 | 0.17 | new |
  | Very loose | 0.01 | 0.1 | new (bottom of Medusa's range) |

- **Prompts.** The same 400 held-out probe prompts per run as 13–14 (GSM8K: 200 in the weak-head run, 100 in the 4-domain run), plus new task prompts: 500 GSM8K test prompts for the weak-head and 4-domain runs, and HumanEval (164) and MBPP+ (378) for the hard run.
- **Accuracy.** GSM8K: probe prompts are matched to their gold answer by question text. We take the last number in the output and count it correct if it equals the gold number. HumanEval and MBPP+: pass@1, by running the benchmark's tests on the completion (EvalPlus). Vicuna is a chat model, so the code prompt goes in the chat template ("Complete the following Python function: …"), and the code block is pulled out of the reply before testing. We use EvalPlus's own chat prompt and extraction so the numbers are comparable.

## What we measure, per threshold

1. **Speed**: accepted length per head; mean gap between order heads (paired bootstrap CI); per-prompt sd across orders.
2. **Output**: share of prompts where the 3 order heads write different text, and where they first split.
3. **Accuracy**: GSM8K accuracy and HumanEval / MBPP+ pass@1 per head; gap between order heads (paired bootstrap CI); share of prompts where the heads disagree on correctness (one right, another wrong).
4. **Yardsticks**:
   - **Seed flip rate (added 2026-11-20).** Under typical acceptance, one differing token sends the rest of the answer elsewhere, so any small perturbation may flip answers, not just data order. Yardstick: Vicuna-7B alone sampling at T = 0.7 (no draft, no top-p/top-k) with 3 seeds on the same GSM8K (200 probe + 500 test) and code (164 + 378) prompts; how often answers flip between seeds. Order flips more than seeds: order itself matters. About the same: order acts like a random seed. Fewer: lossy decoding mostly keeps the target's answer. `code/sample_seeds.py`, `run_seeds.slurm`, about 3–4 GPU-h.
   - **Greedy flip rate.** Under greedy, order heads already write different text on 27–32% of prompts (fp16 ties, see 13), so answers can flip even under lossless verification. The flip rate under typical acceptance only means something compared with this one.
   - Greedy accuracy: the target's own answer.
   - Start vs trained heads: how much online training moves accuracy, against how much order moves it, on every prompt set.

## What we save

Save enough per decode to answer later questions without rerunning the GPU. One jsonl row per prompt × head × setting, as now (`decode_order.py`), plus:

- **Per token, aligned with the output:** token id; target log-prob (T = 1); target entropy; whether it was the target's greedy pick; whether it came from the draft (accepted) or was the extra token after a run; the step it was emitted in.
- **Per step:** accepted length; the accepted path's index in the tree; the best path's per-depth target probability and threshold (so we can tell which acceptances were lossy and how close they were).
- **Per prompt:** decoded text; for GSM8K the extracted answer, gold answer and correct flag; for HumanEval and MBPP+ the completion, test pass/fail and the error message.
- **Per job:** setting (T, ε, α), git commit, GPU name, torch/transformers versions, head checkpoint paths and hashes, prompt file and hash.

Size check: about 49k decodes (probe: 1,200 prompts × 5 heads × 3 new settings; tasks: 1,542 prompts × 4 heads × 5 settings) × ~200 tokens, a few fields per token, so roughly 1 GB of jsonl in total. Fine on scratch, copied back locally. Raw rows go in `results/raw/`; summary tables are built from them on CPU.

## What would count as a result

- **Multiplicity becomes consequential:** at some threshold, order heads differ in accuracy or speed by more than the CI, or they often disagree on correctness for the same prompt.
- **Still harmless:** outputs split, but accuracy and speed stay equal across orders at every threshold. Accuracy falls with looser thresholds equally for all heads.

## Cost

- Probe prompts, 3 new thresholds × 3 runs: about 7 GPU-h (14 took 30–50 min per run).
- New task prompts (500 GSM8K for 2 runs; 164 HumanEval and 378 MBPP+ for the hard run), start + h1–h3, at all 5 settings: about 19–21 GPU-h.
- Total about 26–28 GPU-h, ~22 jobs, A100/L40S only, through SLURM with `--requeue`.

Decoding code exists (`../online-set/code/decode_order.py --verify typical --eps --alpha`). New code: the extra saved fields, prompt files for the new tasks, GSM8K answer matching, and running the HumanEval / MBPP+ tests inside the SLURM job (EvalPlus).

## Implementation (2026-11-20)

- `code/build_prompts.py` (CPU job): writes `gsm8k_test500.jsonl` (seed 0, with gold), `gsm8k_probe_gold.json`, and `humaneval.jsonl` / `mbppplus.jsonl` with EvalPlus's chat prompt and forced response start (`Below is a Python script … ```python`). Output in `/scratch/ndg53/onlinespec-rashomon/typical/prompts/`.
- **Overlap checks** (`checks.json`):
  - Every GSM8K row in the warm-up (800), the online stream (4,000), the switch stream (2,000) and the probes (300) is from GSM8K train; none from test. All 300 probe GSM8K prompts got their gold answer. None of the 500 test prompts is in the stream.
  - CodeAlpaca vs HumanEval: no 13-word overlap. CodeAlpaca vs MBPP+: 3 of 378 problems overlap. Report MBPP+ with and without those 3.
- `code/decode_tasks.py` (GPU job, `run_tasks.slurm`): a copy of `decode_order.py` with greedy and typical posteriors that record per-token and per-step detail (see What we save). It trims tokens after EOS, which upstream `ea_forward` keeps in the sequence. `decode_order.py` is unchanged, so 13–14 stay reproducible.
- `code/score_tasks.py` (CPU job, `run_score.slurm`): scoring runs separately from decoding, in its own env (`~/envs/evalplus`, evalplus 0.3.1), so generated code never runs in the GPU job and the `eagle` env is untouched. GSM8K: last number vs gold. Code: text up to the closing ``` through EvalPlus base and plus tests.
- Outputs: `/scratch/ndg53/onlinespec-rashomon/typical/raw/<run>_<set>_<setting>.jsonl` (+ `.meta.json`, `.scores.jsonl`).

## Open questions

1. **Few GSM8K prompts. Decided: add 500 GSM8K test prompts** to the weak-head and 4-domain runs, decoded with start and h1–h3, at every setting (greedy, default and the 3 new thresholds). About +10 GPU-h. What matters for the accuracy gap between two heads is how many prompts they disagree on (one right, one wrong). Assuming about 1 in 5, the gap's CI is about ±6–8 points on the probe alone and ±3 points with the 500 added. The headline measure is the flip rate (the share of prompts where heads disagree on correctness), which is fine even at 200 prompts (±5 points). Check first that the training stream used the GSM8K train split, so the test prompts are unseen.
2. **Which tasks. Decided: GSM8K, HumanEval (164) and MBPP+ (378); no MATH.** GSM8K and HumanEval are the standard quality checks in lossy-verification papers (Lookahead Reasoning 2506.19830, AutoJudge 2504.20039, DIVERSED 2604.07622); MBPP+ is what Revisiting Lossy Verification uses for code. None of them uses MATH. Both code sets are scored by running their unit tests (pass@1), so there's no answer-matching problem. They run on the hard run's heads, which trained on code, with the tests executed inside the SLURM job. Vicuna-7B's real accuracy is unconfirmed (one unsourced aggregator: GSM8K 13%); we get it from the greedy runs. If it's that low, fewer answers can flip, which the 500 extra GSM8K prompts help with. MT-Bench (Medusa's own quality check) is skipped: it needs a GPT-4 judge and has only 80 questions.
3. **Which runs. Decided: all 3.** Weak head: GSM8K (200 probe + 500 test) plus speed and text. 4-domain official head: GSM8K (100 + 500) plus speed and text. Hard-domain official head (trained on code): HumanEval (164) and MBPP+ (378), plus speed and text on its probe. Two heads of different quality on GSM8K show whether the result depends on the head's quality; the weak head disagrees with itself about 3× as often, so order is most likely to matter there. Total about 26–28 GPU-h, ~22 jobs.
4. **Threshold grid. Decided: 4 lossy points (0.25, 0.09, 0.03, 0.01) plus greedy, T fixed at 0.7.** All inside Medusa's sweep (0.01–0.25). Keep the loosest: if accuracy falls there, whether it falls equally for every order head is the question. Medusa measured quality only on MT-Bench writing and roleplay (judge score), with no task accuracy and no comparison across draft heads, so task accuracy per head is the part it doesn't cover.
5. **EAGLE heads vs real Medusa heads. Decided: EAGLE heads.** The rule only uses the target's probabilities, so it applies to any drafter; Wang et al. 2026 apply it to EAGLE-3 too. Justify it in one line in the write-up; mention it to Lesia if it comes up.

6. **Start head on the new task prompts. Decided: yes.** The new prompts are decoded with start, h1, h2 and h3, so "training moves accuracy by X, order by Y" is measured on the same prompts, for code as well as GSM8K. About +5 GPU-h. Also check that the code heads' training data (CodeAlpaca) doesn't overlap HumanEval / MBPP+.

## Prior work

- **Medusa (2401.10774)** introduced typical acceptance. It measures quality only with MT-Bench writing/roleplay scores, sweeps ε = 0.01–0.25 on Vicuna-7B, and compares no draft heads.
- **Revisiting Lossy Verification (Wang et al., arXiv 2607.26627, Jul 2026)** is the closest. It studies typical acceptance, SpecCascade, interpolation, lenience and judge rules, on Qwen2.5-72B/0.5B, Llama-3.1-8B/3.2-1B and EAGLE-3 (Llama-3.1-8B, Qwen3-8B), scored on MATH, MBPP+, INCLUDE and BFCL.
  - Typical acceptance on Llama EAGLE-3 is below the lossless baseline on all four tasks (MATH 73.2 → 69.8, Table 3). On Qwen3 EAGLE-3 it isn't (Table 10).
  - Lossy outputs "mirror the draft model rather than the target distribution" (Sec. 5.1). Theorem 1: under EAGLE-3, a better draft doesn't drive the distortion to zero.
  - It fixes one draft per target and never compares drafts. It has no per-prompt output differences or answer flips across drafts and no determinism analysis (three hand-picked examples in App. G.6).
  - It argues "easy tasks such as GSM8K mask the distortions" (Sec. 3.2). For Vicuna-7B, GSM8K isn't easy (accuracy maybe 13–30%), but this needs a line in the write-up.
- **Our gap:** the same target, the same verification rule and equally good drafts that differ only in training data order. Does which draft you got change the answer? Neither paper measures this. The search isn't exhaustive yet: also check AutoJudge, Judge Decoding, DIVERSED and SpecCascade for any comparison across drafts.
