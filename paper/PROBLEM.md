# The problem: is it confirmed?

Claim for the paper: **online draft ensembles homogenize (collapse to one draft, or become the same draft), and online updates cause churn and forgetting.** Below, each part of that claim with the evidence we have. Updated 2026-10-25 with the held-out `experiments/online-set` results, the 4-domain mixed stream and the lookup experiments.

## Status

| Part of the claim | Status | Evidence | Source |
|---|---|---|---|
| **Polarization**: the ensemble serves one head | **Confirmed, also with fixed code (slower)** | Ens-EAGLE, paper settings (B.10): one head leads 99 of 100 rounds; Hedge weight 0.999 by round 2. Upstream settings: >99% of the weight on one head in 95 of 100 rounds, and that head was the best head in only 42 of 99. | `notes/WHAT-WE-LEARNED.md`; `experiments/homogenization/summary.md` (1 − max Hedge w = 0 from round 10) |
| Collapse throws away useful heads | **Partly** | Perfect routing beats the served head by 4–9% top-1 (B.10). Heads disagree on 65–95% of positions (upstream). Offline, a 3-head set with distinct slots beats its best head's top-3 by 0.7–1.7 pts (one seed). | `notes/WHAT-WE-LEARNED.md`; `experiments/joint-coverage/results/rescore_test.jsonl` |
| **Churn**: updates break positions that were right | **Exists, but a set doesn't reduce it** | On the held-out probe a head loses 1.6–2.4% of positions per update. The set loses the same (1.8%) as one of its heads with 3 slots; the earlier "10× less" compared 5 guesses with 1. | `experiments/online-set/README.md` |
| **Conformity**: the heads become the same | **Not a problem here** | Merge-and-recopy (`merge`) makes the heads identical, yet covers as much as the unmerged set (0.747 vs 0.746 after the switch). | `experiments/online-set/README.md` |
| Specialists help on mixed traffic | **No** | 4 domains (GSM8K, Spider, CNN/DM, WMT), official head, gentle recipe: label-routed specialists, a 3-head set and a 4-layer head all within 0.1 pts top-3 of one head. | `experiments/online-set/README.md` (mixed stream) |
| A second draft source that reads different inputs (lookup) | **Helps at inference only** | Head top-2 + lookup beats head top-3 by 7–10 pts; training the head to complement lookup adds nothing. | `experiments/lookup-overlap/EXPERIMENT.md` |
| **Inertia / forgetting** at a domain shift | **Small, and the same for set and single head** | After the switch, GSM8K probe coverage falls from 0.795 to 0.746 for both the set and one head. Only a head trained 3× harder per round forgets more (0.674). | `experiments/online-set/README.md` |

## What a reviewer will push on

- Both collapse runs used upstream's released training code, where the learning-rate warm-up restarts every round, so a reviewer can blame the collapse on that. The clean evidence is a collapse with our fixed training code plus Hedge, which is queued: the `hedge` arm in `experiments/online-set`.
- The gain from not collapsing is small offline (≤ 1.7 pts coverage).

## Verdict so far

On the switch stream, only collapse (with released code) survives. Churn and forgetting exist but a set doesn't reduce them, and merging does no harm. With fixed code, Hedge still collapses to one head, but only by rounds 55–99 instead of round 2, and serving it costs 1.5 pts coverage vs. an unweighted merge.

**Caveat on all switch-stream results:** they start from our weak `gsm_shift` head with the v2 recipe (lr 3e-5, 5 epochs/round). On the official ShareGPT head that recipe makes the head worse on every domain, while lr 3e-6 / 1 epoch helps (+0.8 to +3.2 pts top-3). The switch-stream arms should be rerun with the official head and the gentle recipe before they go in a paper.

## How we tested it

The `experiments/online-set` run: same stream, same training code, a fixed held-out probe scored every round. Four arms (`set`, `merge`, `single3x`, `hedge`) are the problem test, with no new method involved:

| Open question | Answered by |
|---|---|
| Out-of-sample churn | Negative flips on the probe, `single3x` vs `set` |
| Conformity | `merge` (merge-and-recopy) vs `set` |
| Forgetting | GSM8K probe coverage after round 50 |
| Inertia | Rounds for Spider probe coverage to recover |
| Collapse with fixed code | `hedge` arm: 1 − max Hedge weight, rounds led by each head |

The fifth arm, `routed`, is our proposed fix (`experiments/online-set/METHOD.md`). It's only worth writing up if the four arms above show the problem.
