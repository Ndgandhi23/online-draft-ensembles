# 13. Real tree decoding across data orders (2026-11-07)

**Question** (queue item 7). The midpoint results are single-position coverage on replayed text, plus a teacher-forced speed proxy. With real EAGLE tree decoding, does data order change how fast a prompt decodes?

**Setup.** Vicuna-7B-v1.3, EAGLE-1 with its 26-node tree (`mc_sim_7b_63`), greedy, up to 512 new tokens, one A100 per run. The 400 probe prompts of each `set` run (as in 11). On every prompt, in turn: the start checkpoint, h1, h2, h3 (order-only), and h1 again to measure timing noise. Accepted length = tokens per target forward pass.

**Results.**

| Run | Accepted length, start / h1 / h2 / h3 | Per-prompt sd across orders | Same head twice | Sd across prompts | Orders differ > 0.25 on a prompt |
|---|---|---|---|---|---|
| Weak head, GSM8K / Spider | 1.56 / 2.55 / 2.56 / 2.57 | 0.06 / 0.15 | 0.000 | 0.28 / 0.59 | 10% / 43% |
| Official head, 4 domains | 3.22 / 3.43 / 3.43 / 3.44 | 0.08–0.17 | 0.000 | 0.30–0.57 | 15–51% |
| Official head, code / MATH / En→De / En→Zh | 2.90 / 2.99 / 3.00 / 3.01 | 0.06–0.10 | 0.000 | 0.30–0.37 | 8–23% |

- **Mean gaps between order heads** (paired bootstrap over prompts, all domains): at most 0.024 tokens/step. 8 of 9 pair intervals cover 0. The one that doesn't (weak head, h1 − h3, −0.024 [−0.048, −0.003]) is 1% of the mean, and with 9 comparisons one is expected.
- **Tokens/s** follows accepted length (e.g. 95 / 96 / 96 on the 4-domain run, vs 90 for the start head).
- **Same text:** greedy verification is lossless, but on 15–50% of prompts (by domain) the three heads' outputs differ slightly, from fp16 ties in tree attention. On prompts with identical text, the per-prompt sd is nearly the same (0.06–0.17).
- **Mechanism check:** a prompt's speed gap between two heads barely tracks where only one of them covers the target on the replayed probe text: r = 0.11–0.26 over all prompts (0.02–0.36 by domain).

**Lessons.**
- On average, data order doesn't change speed. Online training moves mean accepted length by +0.1 to +1.0 (by run); order moves it by under 0.03.
- Per prompt, it does: order shifts a prompt's accepted length by about 0.1 tokens/step (sd). That isn't timing noise: the same head decoded twice gives exactly the same result. The shifts cancel across prompts, matching the coverage result, where positions that could change acceptance split evenly between heads.
- This confirms the teacher-forced proxy from 10 (orders vary a quarter to a third as much as prompts) with real decoding.
- Single-position coverage explains little of which head is faster on a given prompt. Likely reasons, untested: acceptance 2–5 tokens deep depends on the head drafting from its own guesses, which replayed coverage doesn't measure; and the decoded text can differ from the probe text.

**Caveats.** Final heads only, so we can't test whether a prompt's fast head stays fast in later rounds. One decode per head (the repeat shows decoding is deterministic, so more repeats wouldn't add anything). Greedy only. EAGLE-1, not EAGLE-3.

**Source.** `experiments/online-set/code/decode_order.py`, `run_decode_order.slurm`, `decode_order_eval.py`, `decode_vs_cover.py`; `results/decode_order.md`, `results/decode_vs_cover.md`, raw per-prompt rows in `results/decode_order/<run>.jsonl`. Amarel jobs 63671559–61.
