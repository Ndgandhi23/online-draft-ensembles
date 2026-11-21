# Online set vs. merge vs. single head

Does serving an unmerged set of online draft heads keep coverage up, churn down and forgetting low after a domain shift, compared with merging the heads (the interaction that homogenizes Ens-EAGLE-style ensembles) or with one head given the same training compute? Follows `../homogenization/` (metrics from Ganesh et al. 2026, arXiv 2610.09824).

## Setup

| | |
|---|---|
| Target / heads | Vicuna-7B-v1.3; EAGLE-1 heads from the fixed `gsm_shift` warm-up |
| Stream | run_switch_v2A_fix's target text: 100 rounds × 40 prompts, GSM8K rounds 0–49, Spider 50–99 |
| Recipe | v2: lr 3e-5, 5 epochs/round, batch 4, fresh AdamW per round with 10% ramp, EAGLE loss, no noise |
| Arms | `set` (3 heads, never interact), `merge` (3 heads averaged and recopied every round), `single3x` (1 head, 15 epochs/round = equal compute), `routed` (verification-routed training, see `METHOD.md`), `hedge` (Ens-EAGLE with our fixed training code: 3 heads at lr, 2lr, 4lr, served as their Hedge-weighted average, ε = 10). `single` = the set's head 1 (same seed, deterministic) |
| Scoring | Each round's chunk before training (prequential); a fixed probe (200 GSM8K + 200 Spider prompts outside the stream) after training, per position |
| Slots | 3 everywhere: set = distinct picks across heads; merge, single, single3x = one head's top-3 |

## Results: switch stream (2026-10-25)

Held-out probe, rounds 75–99 (after the switch to Spider), 3 slots each, one seed. Full tables in `results/summary.md`.

| Arm | GSM8K cover3 | Spider cover3 | Neg flips GSM8K / Spider |
|---|---|---|---|
| `set` | 0.746 | 0.746 | 1.8% / 2.0% |
| `single` (set's head 1, own top-3) | 0.744 | 0.742 | 1.8% / 2.0% |
| `merge` | 0.747 | 0.747 | 1.6% / 1.8% |
| `single3x` | 0.674 | 0.747 | 2.3% / 2.0% |
| `routed` | 0.749 | 0.732 | 1.9% / 2.4% |

- The set barely beats one of its own heads (+0.2–0.4 pts) and churns the same on held-out text. The earlier "10× less churn" (`../homogenization/`) compared 5 guesses with 1; it does not hold.
- Merging costs nothing here: no homogenization harm on this stream.
- `single3x` forgets GSM8K (−7 pts) because 3× the epochs per round, not because it has one head; a single head at 1× forgets no more than the set.
- `routed` makes heads more different (q(y*) variance 0.016 vs 0.003) without better coverage; head 2 just gets worse on Spider.
- `hedge` (fixed code, lr ×1/2/4, Hedge ε = 10) still collapses, but slowly: 1 − max weight 0.45 in rounds 0–9, 0.27 in 10–49, 0 by 75–99. Its served head covers 0.730 / 0.732 after the switch, 1.5 pts below `set` and `merge`.

## Mixed stream, 4 domains: does specialization pay at all? (2026-10-25)

Gate for label-free specialization (`paper/QUEUE.md` items 3–4): if domain-labeled specialists don't beat one head on mixed traffic, heads that specialize on their own can't either.

| | |
|---|---|
| Stream | 100 rounds × 40 prompts, 10 per domain, shuffled: GSM8K, Spider (from the switch stream), CNN/DM summarization, WMT14 De→En (`gen_domain.py`: Vicuna-7B greedy, Spec-Bench-style prompts; domain choice in `prior-art/datasets-sweep.md`) |
| Probe | 100 prompts per domain, never in the stream (CNN/DM and WMT from the test splits) |
| Start | Official EAGLE head (`yuhuili/EAGLE-Vicuna-7B-v1.3`, ShareGPT-trained) for every head |
| Arms | `labeled`: one head per domain + one head on all rows (= single, same seed); served by label. `set`: 3 heads, distinct slots. `single --head-layers 2/4`: one deeper head (4 layers ≈ the 4 specialists' parameters; extra layers start as identity) |
| Score | Probe top-3 per domain (`code/gate_eval.py`) |

**Recipe first: our v2 recipe makes the official head worse.** Probe top-3, rounds 75–99 (`results/recipe_mixed4.md`):

| Recipe (single head) | GSM8K | Spider | CNN/DM | WMT |
|---|---|---|---|---|
| No training | 0.942 | 0.917 | 0.889 | 0.858 |
| lr 3e-5, 5 epochs (v2) | 0.936 | 0.908 | 0.864 | 0.809 |
| lr 3e-5, 1 epoch | 0.919 | 0.910 | 0.861 | 0.813 |
| lr 1e-5, 1 epoch | 0.944 | 0.938 | 0.893 | 0.856 |
| lr 3e-6, 1 epoch | 0.950 | 0.949 | 0.900 | 0.869 |
| lr 1e-6, 1 epoch | 0.949 | 0.947 | 0.900 | 0.869 |

- The v2 recipe was tuned on our weak `gsm_shift` warm-up head (0.83 GSM8K top-3 vs the official head's 0.94). On a strong head it overwrites more than it learns; learning rate matters most.
- At lr 3e-6 or 1e-6, 1 epoch, online training helps on every domain (+0.8 to +3.2 pts); the two are the same, so it has plateaued.

**Gate, with the gentle recipe (lr 3e-6, 1 epoch): fails.** Rounds 75–99, top-3, difference from one head (`results/labeled_g_mixed4/gate.md`):

| | GSM8K | Spider | CNN/DM | WMT |
|---|---|---|---|---|
| One head | 0.950 | 0.949 | 0.900 | 0.869 |
| Specialist by label | +0.1 | −0.1 | +0.1 | +0.1 |
| Set (3 heads) | +0.1 | 0.0 | +0.1 | 0.0 |
| 4-layer head | 0.0 | 0.0 | 0.0 | 0.0 |

- Neither labels nor 4× capacity helps: one head isn't short of capacity across these domains, so there is nothing for specialists to split. Label-free specialization (`routed`) is dropped.
- With the v2 recipe (`results/labeled_mixed4/gate.md`) specialists looked worse (Spider −4.2, WMT −4.8 pts) because each trains on only 10 prompts a round and overfits; that result was the recipe, not specialization.
- Unlike MetaSD (2604.05417, offline, +16–28% speedup from specialists), here specialists gain nothing. Possible reasons: MetaSD's general drafter may not be capacity-matched, and their heads aren't started from a strong ShareGPT head.
- Caveats: one seed; single-position coverage, not accepted length; replay of logged text, not live tree decoding.

The earlier 2-domain mixed stream (`make_mixed.py` without `--extra`) was written but not run.

## Recurring workloads: could a pool of snapshots win back forgetting? (2026-10-25)

TIDE (2602.05145) names forgetting over repeated switches "an open question" and proposes a checkpoint pool; OSD and OnlineSPEC (C.2) also propose draft pools. Stream (`make_recurring.py`): 20 rounds each of GSM8K, Spider, CNN/DM, WMT, then GSM8K again; one head from the official checkpoint; 4-domain probe. Read-out (`recurring_eval.py`): current head vs the best snapshot so far for each domain, picked on the probe (an upper bound on a pool with a perfect router). Full tables: `results/recurring.md`.

| Recipe | Mean pool − current: GSM8K / Spider / CNN/DM / WMT | GSM8K on return (rounds 80–99): current vs pool |
|---|---|---|
| lr 3e-6, 1 epoch | +0.1 / +0.4 / +0.2 / +0.2 pts | 0.951 vs 0.952 |
| lr 1e-5, 1 epoch | +0.4 / +0.4 / +0.5 / +0.6 | 0.947 vs 0.949 |
| lr 3e-5, 5 epochs (v2) | +1.1 / +2.8 / +4.7 / +6.7 | 0.943 vs 0.946 |

- With a gentle recipe, one head barely forgets, so a pool has nothing to win back.
- With the v2 recipe it forgets a lot (WMT 0.858 → 0.687 during the Spider block), but the best "snapshot" is mostly the untrained head, and the gentle head beats the v2 pool on every domain. The pool only repairs a bad recipe.
- Caveats: one seed; coverage, not accepted length; 20-round blocks.

## Hard domains: code, MATH, En→De, En→Zh (2026-10-26)

Same gate, recipe and recurring tests on domains far from ShareGPT (`gen_domain.py`; `results/labeled_g_hard/gate.md`, `results/recipe_hard.md`, `results/recurring_hard.md`). Official head, one seed, probe top-3, rounds 75–99.

- **Code and MATH are not hard for this head** (untrained top-3 0.958 / 0.940). Everything there matches the near-ShareGPT result: specialists, set and 4-layer head within 0.1 pts.
- **Non-English output is hard** (untrained top-3 0.48 En→De, 0.52 En→Zh), and online training gains a lot: gentle +5.9 / +7.0 pts, aggressive (lr 3e-5, 5 epochs) +8.1 / +11.3, while aggressive costs 2.3 / 0.6 on code / MATH.
- **Specialists help a little there:** +1.1 / +1.4 over one head, +0.4 / +0.8 over the 4-layer head, growing over rounds. First non-zero specialization signal; small, one seed.
- **Snapshot pool:** gentle recipe ≤ 0.5 pts. Aggressive recipe forgets a lot (code 0.958 → 0.880), and the oracle pool wins it back, but a label-free router (pick by the first 32 positions) recovers only part, and the gentle head matches it except En→Zh (+1.2).

**A set of heads that differ in learning rate, served as a set (not averaged):** aggressive head's top-2 + the gentle head's best other token, 3 slots, all probe positions:

| | code | MATH | En→De | En→Zh |
|---|---|---|---|---|
| Gentle head | 0.960 | 0.948 | 0.541 | 0.590 |
| Aggressive head | 0.937 | 0.942 | 0.563 | 0.633 |
| Set: aggressive top-2 + gentle 3rd | 0.957 | 0.952 | 0.577 | 0.650 |
| Set of 3 gentle heads (seeds) | 0.960 | 0.949 | 0.548 | 0.596 |

- +3.6 / +6.0 pts over the gentle head and +1.4 / +1.7 over the aggressive head on the non-English domains, about even on code and MATH. Learning-rate diversity does what seed diversity doesn't (+0.7 / +0.6).
- On the near-ShareGPT stream the same set *loses* (Spider −0.6, WMT −1.3 vs the gentle head): it only pays where some traffic needs large updates.
- Ens-EAGLE already uses heads at different learning rates but serves their Hedge-weighted average, which collapses to one head. Serving them unmerged is open per `prior-art/`.
- Caveats: one seed; coverage, not accepted length; the aggressive head costs 5× the gentle head's training; the slot order is fixed by hand (no router yet); Vicuna-7B's non-English output is low quality.

### Follow-up (2026-10-26): the learning-rate set is just more training

3 seeds (spread ≤ 0.4 pts) and single-head baselines, hard stream, rounds 75–99 (`results/lrset_hard.md`, `results/lrset_near.md`):

| | code | MATH | En→De | En→Zh |
|---|---|---|---|---|
| Gentle head (lr 3e-6, 1 epoch) | 0.960 | 0.948 | 0.540 | 0.592 |
| Set: aggressive top-2 + gentle 3rd | 0.957 | 0.952 | 0.579 | 0.649 |
| One head, lr 3e-6, 6 epochs (the set's epochs) | 0.959 | 0.953 | 0.584 | 0.650 |
| One head, lr 1e-5, 3 epochs | 0.955 | 0.950 | 0.578 | 0.647 |

- One head with the set's training compute matches or beats the set on every domain. The set's gain was compute, not diversity. Dead.
- The fix for weak domains is more updates at a small learning rate: that learns German and Chinese without forgetting code and MATH.

**Hard-domain diagnosis** (`results/diag_hard.md`): on German and Chinese the head's probability on the target's token is 0.16–0.30 (code 0.72–0.92), and its most-missed tokens are the most common ones (`von`, `die`, `的`, `在`): it hasn't learned the target's processing of these languages. Lookup can't help (no candidate at 66–76% of positions). 47.5% of Chinese target tokens are UTF-8 byte tokens; fast updates help continuation bytes (0.64 → 0.74) and hurt lead bytes (0.69 → 0.63).

**Ceiling:** 3 passes over all 2,000 non-English stream prompts (150 rounds): one head reaches 0.60 / 0.68 (lr 1e-5) and plateaus (+0.4 / +2.1 pts over the last pass); a 4-layer head the same (0.61 / 0.68); lr 3e-5 × 3 epochs the same on these domains but code falls to 0.86. With this much data, one head tops out far below English (0.95); capacity isn't the limit.

## Files

- `code/make_probe.py`: builds the probe (Spider responses generated greedily by the target).
- `code/make_mixed.py`: builds the mixed stream from the switch stream's chunks (2 domains, or 4 with `--extra`, plus the 4-domain probe).
- `code/gen_domain.py`: target responses for CNN/DM and WMT14 De→En.
- `code/gate_eval.py`: specialists vs one head vs set vs deeper heads, per domain.
- `code/recipe_eval.py`: single-head runs vs the untrained head, per domain.
- `code/make_recurring.py`, `code/recurring_eval.py`: recurring-workload stream; current head vs best past snapshot.
- `code/online_set.py`: one arm per job.
- `code/run_online_set.slurm`: launcher (sync `online_set.py`, `make_probe.py` into `implementation/rashomon/`, the slurm file into `infra/`).
- `code/analyze_online.py`: coverage, churn (negative flips), forgetting, conformity / polarization / inertia on the probe. `python code/analyze_online.py results --pull`.
- `jobs.txt`: job IDs.

## Status

- 2026-10-22: probe job → 2-round smoke test → full arms chained with `afterok`. Added the `routed` arm (own smoke test, then full run). Added the `hedge` arm to test whether Ens-EAGLE still collapses without the released code's warm-up restart.
- 2026-10-25: set, merge, single3x, routed, hedge done. Complement arm (`../lookup-overlap/`) done. 4-domain mixed-stream gate run twice (v2 recipe, then lr 3e-6 / 1 epoch); fails. Recipe sweep on the official head.

## Prior-art status

| Piece | Status |
|---|---|
| Serving online drafts unmerged in one tree | Open per `prior-art/` |
| Homogenization metrics on drafts | Open |
| Churn reduction with Rashomon sets | Explored for static models |
| Weight-averaging ensembles (merge arm) | Explored (model soups, Ens-EAGLE) |
| Domain-specialist drafts with labels (labeled arm) | Explored (TAPS, OSD, TaskSpec, MetaSD) |
| Online fine-tuning recipe hurting a strong pretrained head | Not checked yet |
| Drafts that specialize online from verification, no labels | Open per `prior-art/` |

## Hedge under different data orders (2026-10-27)

Question from Lesia: with a different data order, does Ens-EAGLE's Hedge lock onto a different head, or the same head with different numbers? `code/hedge_order_eval.py`; results in `results/hedge_order.md` (switch stream, `gsm_shift` warm-up, v2 recipe, 5 orders) and `results/hedge_order_official.md` (official head, lr 3e-6 / 1 epoch, 3 orders).

- **Same head every time.** All 5 orders end with all the weight on the lr ×2 head (locked from rounds 57–63). On the official head all 3 orders put 0.98–0.99 on the lr ×2 head. Which head wins is set by learning rate, not order.
- **That head is not the best one.** On the held-out probe the lr ×1 head beats the served lr ×2 head in every order (GSM8K top-1 0.565–0.574 vs 0.535–0.550; Spider 0.609–0.617 vs 0.580–0.600). Hedge weights by training loss, which favors the faster learner.
- **Different predictions.** The served heads from different orders match on accuracy (top-1 within 1.5 pts GSM8K, 2 pts Spider) but pick different top tokens on 22–23% of probe positions (39–43% where one is wrong). On the official head: 6% / 11% (32% / 49% where one is wrong).
- Single head, different orders (the `set` run's 3 heads, same lr): top-1 within 1 pt, different top token on 11% (GSM8K, round 49) and 18% (Spider, round 99) of positions.
- **Heads that differ only in data order** (`--hedge-lr-mult 1`, 3 heads at lr 3e-5, 3 runs with different orders; `results/hedge_order_samelr.md`): Hedge never locks within 100 rounds; the top weight at round 99 is 0.64, 0.47 and 0.38. The leading head differs by run (head 0 in one, heads 0 and 2 trading in another, head 1 in the third). Individual heads are within about 1 pt top-1 of each other; the served Hedge average beats every individual head (GSM8K 0.582–0.585 vs 0.565–0.576). A replay of Hedge on the v2 five students' logged training losses (same lr) also mostly leads with one student and only reaches > 0.99 at round 94.

## Order-only multiplicity: which token vs which tokens covered (2026-10-28)

Lesia's question: is order-induced multiplicity large in which token each head predicts but small in which tokens any of them cover, so verification hides it? `code/order_coverage.py` on the `set` arms (3 heads, same lr, differ only in shuffle order), probe rounds 90–99; `results/order_coverage.md`.

| | weak head, GSM8K / Spider (`set`) | official head, 4 domains (`set_g_mixed4`) | official head, code / math / De / Zh (`set_g_hard`) |
|---|---|---|---|
| Top-1 disagreement (pairwise) | 0.157 / 0.183 | 0.048–0.063 | 0.045 / 0.048 / 0.194 / 0.177 |
| Top-3 cover disagreement (one covers the target, the other doesn't) | 0.047 / 0.036 | 0.013–0.018 | 0.009 / 0.013 / 0.052 / 0.059 |
| Of top-1 disagreements: both top-3s cover | 0.52 / 0.47 | 0.64–0.79 | 0.85 / 0.81 / 0.30 / 0.38 |
| Of top-1 disagreements: neither covers | 0.39 / 0.45 | 0.15–0.30 | 0.11 / 0.14 / 0.61 / 0.52 |
| Of top-1 disagreements: only one covers | 0.10 / 0.08 | 0.06–0.08 | 0.04 / 0.05 / 0.09 / 0.10 |

- Yes. Heads disagree on the top token 3–5× more often than on whether the target is covered. Over 90% of top-1 disagreements are positions where both heads' top-3 contain the target (a tree verifies either) or neither does (both fail). Only 4–10% can change what a top-3 tree accepts, and those split evenly between heads, so averages match.
- Per prompt, a teacher-forced accepted-length proxy (consecutive top-1 hits, depth ≤ 5) differs across orders by a mean sd of 0.07–0.21 tokens, against 0.31–0.78 across prompts; 55–82% of prompts differ by > 0.1 between the best and worst head. Not yet checked: whether the same head is faster on the same prompt across rounds (a real per-prompt effect) or it reshuffles (noise), and real decoding instead of the proxy.
- Persistence: the per-prompt gap between two heads at round 95 correlates 0.27–0.35 with the gap at round 99 (same sign on 58–63% of prompts). So a head's per-prompt advantage is partly stable over a few rounds but mostly reshuffles.
