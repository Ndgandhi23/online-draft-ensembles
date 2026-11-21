# 14. Typical acceptance across data orders (2026-11-07)

**Question** (queue item 10). Greedy verification is lossless, so a head can only change speed, not the output. Under a lossy rule, the token a head drafts can end up in the output. Does data order then change the output, the speed, or the quality?

**Setup.** Same as 13 (Vicuna-7B-v1.3, EAGLE-1, 26-node tree, 400 probe prompts per run, start head then h1, h2, h3, then h1 again), but verification is Medusa's typical acceptance (arXiv 2401.10774) with its defaults: a drafted token is kept if the target gives it probability above min(0.09, 0.3 · exp(−entropy)) at temperature 0.7. The extra token after each accepted run stays greedy, so decoding is deterministic and the head is the only thing that differs. Quality = the target's mean log-prob per output token (T = 1). There's no answer checking: the probe has no reference answers.

**Results.**

| Run | Accepted length, start / h1 / h2 / h3 (greedy, order heads) | Per-prompt sd across orders, typical (greedy) | Text differs across orders, typical (greedy) | Log-prob per token, h1 / h2 / h3 |
|---|---|---|---|---|
| Weak head, GSM8K / Spider | 1.67 / 2.78 / 2.78 / 2.78 (2.56) | 0.13 / 0.27 (0.06 / 0.15) | 95% (32%) | −0.250 / −0.253 / −0.250 |
| Official head, 4 domains | 3.57 / 3.74 / 3.77 / 3.78 (3.43) | 0.12–0.32 (0.08–0.17) | 83% (27%) | −0.240 / −0.237 / −0.240 |
| Official head, code / MATH / En→De / En→Zh | 3.18 / 3.27 / 3.33 / 3.30 (3.00) | 0.08–0.32 (0.06–0.10) | 88% (32%) | −0.236 / −0.228 / −0.231 |

- **Same head twice:** identical output and speed (difference 0.000), so all differences between heads come from the heads.
- **Outputs split early:** when two order heads' outputs differ, the median first differing token is 9–28 tokens in (by domain). En→De and WMT split least (50–66% of prompts).
- **Mean gaps between order heads:** at most 0.06 tokens/step over all domains (2% of the mean). 2 of 9 pair intervals exclude 0 (1 of 9 under greedy). By domain, 4 of 30 exclude 0, all under 0.11.
- **Mean quality gaps:** at most 0.008 log-prob per token. 1 of 9 intervals excludes 0 over all domains, 3 of 30 by domain.
- **Is a prompt's faster head the same under both rules?** Only weakly: the per-prompt gap between two heads under greedy and under typical correlates at r = 0.28 / 0.37 / 0.08 (by run).

**Lessons.**
- Under a lossy rule, the multiplicity becomes visible in the output: the three order heads write different text on 83–95% of prompts, usually within the first 30 tokens.
- It still isn't visible on average. Mean speed and mean quality are the same across orders, to within 0.06 tokens/step and 0.008 log-prob per token. The heads write different but equally likely text at the same speed.
- Per prompt, order matters about twice as much as under greedy (sd 0.08–0.32 vs 0.06–0.17), but which head wins a prompt mostly doesn't carry over from greedy, so there's no stable per-prompt head to pick.
- Typical acceptance itself is +0.2 to +0.3 tokens/step over greedy for the trained heads, much larger than any order effect.

**Caveats.** One setting (Medusa defaults); a looser threshold would accept more and could separate the heads more. Log-prob under the target is a weak quality measure (it favours bland text); no task accuracy. Final heads only. Two runs were preempted and resumed on a different GPU, so tokens/s isn't comparable within those runs and isn't reported; accepted length and text aren't affected.

**Source.** `experiments/online-set/code/decode_order.py --verify typical`, `run_decode_order.slurm` (`VERIFY=typical`), `code/typical_eval.py`; `results/typical.md`, raw rows (with output token ids) in `results/decode_order/<run>_typical.jsonl`. Amarel jobs 63675853, 63676772, 63676773 (63675854–55 preempted, resumed).
