# Homogenization and churn in online draft heads

Applies the homogenization metrics of Ganesh et al. 2026 ("Homogenization in Multi-Agent Systems", arXiv 2610.09824: conformity, polarization, inertia) plus churn (negative flips) to the online draft runs. `analyze.py` reads the per-position scalars already saved by earlier runs (no new GPU runs); output in `summary.md` and `rounds_*.csv`.

## First read (2026-10-22)

- **Separately trained heads keep the set's churn ~10× below each head's.** v2: a head loses 1.2–2.0% of positions it had right after each update; the set (some head right) loses only 0.1–0.25%.
- **Ens-EAGLE homogenizes in what it serves, not in its heads.** `pipeline_ens.py` trains heads independently, so their scores don't conform (variance flat). The Hedge weights polarize: 1 − max weight falls from 0.12 to 0.0001 by rounds 10–24 and stays at 0, so one head is served.
- **The released-code heads churn far more.** Ens-EAGLE upstream config: 3.5–5% negative flips per head and 5–8% for the set, vs 0.1–0.25% for the v2 set.

## Caveats

- Flips are scored on the round's own chunk, which the update just trained on: in-sample, a lower bound on churn.
- v2 and Ens-EAGLE differ in more than interaction: fixed vs released training code, one vs three learning rates, 5 vs 3 heads. The comparison is suggestive, not causal.
- Ganesh's conformity needs interaction between agents. Only `pipeline_hedge.py` (re-copies every head from the merged head each round) has that, and it hasn't been run.

## Next experiment

Same fixed code and learning rate, three arms on the GSM8K → Spider stream: (a) independent heads served as a set in one tree, (b) `pipeline_hedge`-style merge-and-recopy, (c) one head with 3× training. Add a fixed held-out probe set (GSM8K and Spider) scored every round, so churn and forgetting are measured out of sample.

## Prior-art status

| Piece | Status |
|---|---|
| Homogenization metrics on draft models | Open (Ganesh et al. study LLM agents) |
| Serving online drafts as an unmerged set | Open per `prior-art/` (combining online drafts by output is listed as a gap) |
| Reducing churn with Rashomon sets / set of good models | Explored for static models (Watson-Daniels et al.; Milani Fard et al. 2016); verify citations |
| Forgetting under online updates | Explored broadly (continual learning) |
