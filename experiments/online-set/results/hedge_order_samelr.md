# Hedge under different data orders (served head at round 99)

Heads 0/1/2 all at lr 3e-5 (--hedge-lr-mult 1); they differ only in data order. Lead = rounds in which the head has the largest Hedge weight.

| run | lead rounds 0–49 (h0/h1/h2) | lead rounds 50–99 (h0/h1/h2) | locked (>0.99) from | final weights | gsm8k top-1 / top-3 | spider top-1 / top-3 |
|---|---|---|---|---|---|---|
| hedge_samelr_s0 | 47/1/2 | 50/0/0 | never | 0.64/0.23/0.14 | 0.582 / 0.751 | 0.619 / 0.761 |
| hedge_samelr_s1 | 20/0/30 | 35/0/15 | never | 0.47/0.11/0.43 | 0.584 / 0.758 | 0.624 / 0.763 |
| hedge_samelr_s2 | 1/49/0 | 0/48/2 | never | 0.28/0.34/0.38 | 0.585 / 0.758 | 0.623 / 0.762 |

Served heads, pairwise top-1 disagreement on the probe (mean over pairs):

- gsm8k: 0.102 of positions; 0.226 where at least one served head is wrong
- spider: 0.100 of positions; 0.242 where at least one served head is wrong
