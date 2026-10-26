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

## Files

- `code/make_probe.py`: builds the probe (Spider responses generated greedily by the target).
- `code/make_mixed.py`: builds the mixed stream from the switch stream's chunks (2 domains, or 4 with `--extra`, plus the 4-domain probe).
- `code/gen_domain.py`: target responses for CNN/DM and WMT14 De→En.
- `code/gate_eval.py`: specialists vs one head vs set vs deeper heads, per domain.
- `code/recipe_eval.py`: single-head runs vs the untrained head, per domain.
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
