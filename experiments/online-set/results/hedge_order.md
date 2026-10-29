# Hedge under different data orders (served head at round 99)

Heads 0/1/2 = lr ×1/×2/×4. Lead = rounds in which the head has the largest Hedge weight.

| run | lead rounds 0–49 (h0/h1/h2) | lead rounds 50–99 (h0/h1/h2) | locked (>0.99) from | final weights | gsm8k top-1 / top-3 | spider top-1 / top-3 |
|---|---|---|---|---|---|---|
| hedge | 0/13/37 | 0/50/0 | round 63 (head 1) | 0.00/1.00/0.00 | 0.538 / 0.713 | 0.587 / 0.739 |
| hedge_s1 | 0/23/27 | 0/50/0 | round 60 (head 1) | 0.00/1.00/0.00 | 0.548 / 0.720 | 0.588 / 0.750 |
| hedge_s2 | 0/31/19 | 0/50/0 | round 58 (head 1) | 0.00/1.00/0.00 | 0.535 / 0.720 | 0.600 / 0.743 |
| hedge_s3 | 0/13/37 | 0/50/0 | round 60 (head 1) | 0.00/1.00/0.00 | 0.538 / 0.715 | 0.586 / 0.750 |
| hedge_s4 | 0/30/20 | 0/50/0 | round 57 (head 1) | 0.00/1.00/0.00 | 0.550 / 0.722 | 0.580 / 0.740 |

Served heads, pairwise top-1 disagreement on the probe (mean over pairs):

- gsm8k: 0.223 of positions; 0.391 where at least one served head is wrong
- spider: 0.227 of positions; 0.431 where at least one served head is wrong
