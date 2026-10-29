# Ens-EAGLE vs single heads: served top-1 on each round before training on it

| run | code (0–19) | math (20–39) | ende (40–59) | enzh (60–79) | code (80–99) | all |
|---|---|---|---|---|---|---|
| hedge_ensfix_hard_recurring_s0 | 0.851 | 0.816 | 0.418 | 0.441 | 0.846 | 0.7900 |
| hedge_ensfix_hard_recurring_s1 | 0.851 | 0.816 | 0.417 | 0.443 | 0.845 | 0.7898 |
| hedge_ensfix_hard_recurring_s2 | 0.851 | 0.816 | 0.418 | 0.445 | 0.846 | 0.7903 |
| hedge_enspaper_hard_recurring | 0.851 | 0.815 | 0.415 | 0.432 | 0.838 | 0.7865 |
| single_lr3e-6_e1_hard_recurring | 0.852 | 0.814 | 0.400 | 0.397 | 0.850 | 0.7867 |
| single_lr9.5e-6_e1_hard_recurring | 0.841 | 0.802 | 0.410 | 0.428 | 0.838 | 0.7787 |
| single_lr3e-5_e1_hard_recurring | 0.802 | 0.760 | 0.381 | 0.415 | 0.798 | 0.7407 |
| single_lr3e-6_e3_hard_recurring | 0.854 | 0.819 | 0.431 | 0.455 | 0.851 | 0.7946 |
| single_lr1e-5_e3_hard_recurring | 0.846 | 0.814 | 0.439 | 0.480 | 0.842 | 0.7908 |
| set_g_hard_recurring | 0.852 | 0.814 | 0.401 | 0.398 | 0.850 | 0.7867 |

- hedge_ensfix_hard_recurring_s0 mean Hedge weight per block (heads in lr order): 0.61 / 0.29 / 0.10; 0.82 / 0.14 / 0.04; 0.61 / 0.35 / 0.05; 0.11 / 0.79 / 0.10; 0.31 / 0.64 / 0.06
- hedge_ensfix_hard_recurring_s1 mean Hedge weight per block (heads in lr order): 0.62 / 0.28 / 0.10; 0.82 / 0.14 / 0.04; 0.70 / 0.24 / 0.06; 0.20 / 0.66 / 0.14; 0.31 / 0.63 / 0.06
- hedge_ensfix_hard_recurring_s2 mean Hedge weight per block (heads in lr order): 0.61 / 0.29 / 0.10; 0.82 / 0.14 / 0.04; 0.63 / 0.32 / 0.06; 0.13 / 0.77 / 0.10; 0.31 / 0.63 / 0.06
- hedge_enspaper_hard_recurring mean Hedge weight per block (heads in lr order): 0.58 / 0.36 / 0.06; 0.84 / 0.16 / 0.00; 0.61 / 0.39 / 0.00; 0.04 / 0.96 / 0.00; 0.00 / 1.00 / 0.00
- set_g_hard_recurring: best head top-1 0.7885; head 1 top-3 0.9083; 3 heads, distinct slots 0.9093
