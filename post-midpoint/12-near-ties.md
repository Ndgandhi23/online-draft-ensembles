# 12. "Both cover": near-ties (2026-11-07)

**Question** (queue item 8). When two order-only heads pick different top tokens but both heads' top-3 contain the target's token, are the heads just torn between the same two tokens?

**Setup.** The saved probe outputs keep only top-3 ids and the probability on $y^*$, so the probe was rescored on a GPU with each head's top-3 probabilities (`probe_probs.py`, run at the start of each item 7 decode job). Final heads of the 3 `set` runs (as in 11). Margin = a head's $p(\text{top-1}) - p(\text{top-2})$. Swap = the other head's top-1 is this head's top-2.

**Results** (both-cover positions vs all positions, ranges over domains):

| Run | Median margin, both cover | Median margin, all | Margin < 0.1, both cover | Margin < 0.1, all | Swap |
|---|---|---|---|---|---|
| Weak head, GSM8K / Spider | 0.10 / 0.28 | 0.46 / 0.76 | 0.50 / 0.25 | 0.21 / 0.13 | 0.76 / 0.79 |
| Official head, 4 domains | 0.07–0.15 | 0.81–0.97 | 0.38–0.58 | 0.05–0.11 | 0.84–0.88 |
| Official head, code / MATH | 0.12 / 0.11 | 0.96 / 0.95 | 0.45 / 0.46 | 0.06 / 0.06 | 0.90 / 0.88 |
| Official head, En→De / En→Zh | 0.04 / 0.03 | 0.12 / 0.13 | 0.79 / 0.87 | 0.46 / 0.45 | 0.75 / 0.77 |

- At the other disagreements (neither or only one covers), margins are smaller still (median 0.03–0.06 on the 4-domain run).

**Lessons.**
- "Both cover" disagreements are mostly near-ties: in 75–90% of them the two heads rank the same two tokens in opposite order, and each head is far less sure than usual. A tree drafts both tokens, so it accepts either.
- So verification hides this part of the multiplicity by construction: data order flips the order of two near-equal candidates, and lossless tree verification doesn't care about order within the top-3.
- On German and Chinese the head is unsure everywhere (median margin 0.12 overall), so the contrast is weaker there.

**Caveats.** Final heads only. Rescoring reproduces the saved run's top-1 picks at 99.8% of positions (heads were saved in bf16), and the target's greedy token at 99.9% (fp16 differences across GPUs). Coverage on replayed text, not decoding.

**Source.** `experiments/online-set/code/probe_probs.py`, `code/near_ties.py`, `results/near_ties.md`; probabilities in `results/decode_order/<run>_probs.npz`.
