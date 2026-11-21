# 11. "Neither covers": shared misses (2026-11-07)

**Question** (queue item 9). When two order-only heads pick different top tokens and neither head's top-3 contains the target's token, is that just a token every head finds hard?

**Setup.** The 3 order-only heads (same lr, different shuffle) from the `set` runs: weak `gsm_shift` head on GSM8K / Spider (`set`), official head on 4 domains (`set_g_mixed4`) and on code / MATH / En→De / En→Zh (`set_g_hard`). Saved probe outputs, rounds 90–99. For each pair of heads, the positions where their top-1 picks differ, split by top-3 coverage of the target's token $y^*$. The start checkpoint is the head before any online training (all 3 heads are identical there).

**Results.**

| Probe positions | Each head's probability on $y^*$ | Third head also misses (top-3) | Start head already missed (top-3) |
|---|---|---|---|
| Neither covers | 0.01–0.04 | 93–97% | 82–99% |
| All positions | 0.26–0.80 | 4–46% | 4–85% |

- $y^*$ at these positions is rarer than average (in the probe's 100 most common target tokens 5–50% of the time, vs 18–71% overall).
- Byte tokens are not overrepresented (En→Zh 0.49 vs 0.48 overall; near 0 elsewhere).

**Lessons.**
- "Neither covers" is a shared miss, the double fault (Giacinto & Roli 2001): positions that were hard before online training and stay hard for every order. The heads disagree only on which wrong token to guess.
- Another head trained the same way can't recover these. Only a draft that reads different information could (lookup, a stronger head).
- The hard tokens are rarer words, not the common function words. `diag_hard.md`'s "most-missed tokens are the most common" counts misses, not miss rates.

**Caveats.** Low probability on $y^*$ is partly by construction ($y^*$ is outside both heads' top-3), so the third-head and start-head rates carry the claim. Final rounds only; single-position coverage on replayed text.

**Source.** `experiments/online-set/code/neither_cover.py`, `results/neither_cover.md`.
