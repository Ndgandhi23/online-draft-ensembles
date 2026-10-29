# Hedge under different data orders (served head at round 99)

Heads 0/1/2 = lr ×1/×2/×4. Lead = rounds in which the head has the largest Hedge weight.

| run | lead rounds 0–49 (h0/h1/h2) | lead rounds 50–99 (h0/h1/h2) | locked (>0.99) from | final weights | gsm8k top-1 / top-3 | spider top-1 / top-3 |
|---|---|---|---|---|---|---|
| hedge_official_g_s0 | 17/33/0 | 0/50/0 | never | 0.01/0.99/0.00 | 0.845 / 0.955 | 0.841 / 0.948 |
| hedge_official_g_s1 | 8/42/0 | 0/50/0 | never | 0.02/0.98/0.00 | 0.845 / 0.955 | 0.843 / 0.951 |
| hedge_official_g_s2 | 24/26/0 | 0/50/0 | never | 0.02/0.98/0.00 | 0.846 / 0.956 | 0.840 / 0.946 |

Served heads, pairwise top-1 disagreement on the probe (mean over pairs):

- gsm8k: 0.061 of positions; 0.321 where at least one served head is wrong
- spider: 0.107 of positions; 0.486 where at least one served head is wrong
