# Homogenization and churn in online draft heads

Metrics from Ganesh et al. 2026 (arXiv 2610.09824) plus churn; see `analyze.py` for definitions. Stream: GSM8K rounds 0–49, Spider from round 50.

## v2_independent

5 heads, one learning rate, no interaction (fixed code). 100 rounds with per-position data.

| rounds | mean score | conformity (var) | disagree | polarization | inertia | neg flip / head | neg flip / set | pos flip / head |
|---|---|---|---|---|---|---|---|---|
| 1–9 | 0.4999 | 0.0037 | 0.1461 | 0.1471 | 0.0363 | 0.0121 | 0.0025 | 0.3742 |
| 10–24 | 0.5815 | 0.0041 | 0.1261 | 0.1389 | 0.0130 | 0.0127 | 0.0015 | 0.3345 |
| 25–49 | 0.6311 | 0.0039 | 0.1111 | 0.1326 | 0.0250 | 0.0119 | 0.0012 | 0.3016 |
| 50–54 | 0.3763 | 0.0071 | 0.2342 | 0.1004 | 0.2342 | 0.0160 | 0.0008 | 0.5378 |
| 55–74 | 0.5513 | 0.0089 | 0.2121 | 0.1173 | 0.0858 | 0.0198 | 0.0012 | 0.3847 |
| 75–99 | 0.5776 | 0.0081 | 0.1832 | 0.1201 | 0.0773 | 0.0178 | 0.0013 | 0.3544 |

## ens_eagle_upstream

Ens-EAGLE, 3 learning rates 5e-4/1e-3/1e-1, Hedge-weighted merge (released code). 100 rounds with per-position data.

| rounds | mean score | conformity (var) | disagree | polarization | inertia | neg flip / head | neg flip / set | pos flip / head | 1 − max Hedge w |
|---|---|---|---|---|---|---|---|---|---|
| 1–9 | 0.1644 | 0.0247 | 0.7379 | 0.1393 | 0.0292 | 0.0355 | 0.0529 | 0.1140 | 0.1156 |
| 10–24 | 0.1495 | 0.0210 | 0.7455 | 0.1275 | 0.0274 | 0.0373 | 0.0479 | 0.0832 | 0.0001 |
| 25–49 | 0.2061 | 0.0261 | 0.7128 | 0.1601 | 0.0171 | 0.0409 | 0.0529 | 0.1110 | 0.0000 |
| 50–54 | 0.0848 | 0.0291 | 0.9311 | 0.0687 | 0.0764 | 0.0356 | 0.0775 | 0.1597 | 0.0000 |
| 55–74 | 0.1830 | 0.0347 | 0.8181 | 0.1261 | 0.0393 | 0.0444 | 0.0634 | 0.1359 | 0.0000 |
| 75–99 | 0.2347 | 0.0314 | 0.7408 | 0.1455 | 0.0546 | 0.0511 | 0.0552 | 0.1345 | 0.0000 |

## ens_eagle_b10

Ens-EAGLE, paper config B.10 (released code); only some rounds kept per-position data. 17 rounds with per-position data.

| rounds | mean score | conformity (var) | disagree | polarization | inertia | neg flip / head | neg flip / set | pos flip / head | 1 − max Hedge w |
|---|---|---|---|---|---|---|---|---|---|
| 75–99 | 0.2815 | 0.0113 | 0.4614 | 0.1535 | 0.0542 | 0.0121 | 0.0110 | 0.1271 | 0.0000 |

