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
- `hedge` pending (first run lost to a GPU ECC error).

## Mixed stream: do heads specialize without labels?

Same arms on a mixed stream (`make_mixed.py`): 100 rounds, each half GSM8K and half Spider (the same prompts as the switch stream, interleaved). Question: does `routed` training split the heads into a GSM8K head and a Spider head on its own, from verification alone, and does that beat `set` and `single3x`?

| Arm | Run |
|---|---|
| `routed` | `--pick-order confidence`: the most confident head takes its slot first (random tie-break), so identical starting heads are symmetric |
| `set`, `single3x` | as above |
| `labeled` | TAPS-style reference with domain labels: head 1 GSM8K only, head 2 Spider only, head 3 all |

Read-out: per-head top-1 on each probe domain (`analyze_online.py --suffix _mixed`); specialization = heads best on different domains. All mixed arms start from the official EAGLE head (`yuhuili/EAGLE-Vicuna-7B-v1.3`, ShareGPT-trained), neutral between GSM8K and Spider (`WARMUP=sharegpt`). Caveats: one seed; replay, not live tree decoding.

## Files

- `code/make_probe.py`: builds the probe (Spider responses generated greedily by the target).
- `code/make_mixed.py`: builds the mixed stream from the switch stream's chunks.
- `code/online_set.py`: one arm per job.
- `code/run_online_set.slurm`: launcher (sync `online_set.py`, `make_probe.py` into `implementation/rashomon/`, the slurm file into `infra/`).
- `code/analyze_online.py`: coverage, churn (negative flips), forgetting, conformity / polarization / inertia on the probe. `python code/analyze_online.py results --pull`.
- `jobs.txt`: job IDs.

## Status

- 2026-10-22: probe job → 2-round smoke test → full arms chained with `afterok`. Added the `routed` arm (own smoke test, then full run). Added the `hedge` arm to test whether Ens-EAGLE still collapses without the released code's warm-up restart.
- 2026-10-25: set, merge, single3x, routed done (results above). Hedge resubmitted. Mixed-stream code written, not run.

## Prior-art status

| Piece | Status |
|---|---|
| Serving online drafts unmerged in one tree | Open per `prior-art/` |
| Homogenization metrics on drafts | Open |
| Churn reduction with Rashomon sets | Explored for static models |
| Weight-averaging ensembles (merge arm) | Explored (model soups, Ens-EAGLE) |
| Domain-specialist drafts with labels (labeled arm) | Explored (TAPS, OSD, TaskSpec) |
| Drafts that specialize online from verification, no labels | Open per `prior-art/` |
