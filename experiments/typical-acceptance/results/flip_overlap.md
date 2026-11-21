# Flip overlap and accuracy-adjusted flips

Follow-up to `sweep.md`. Orders = h1–h3 (same run, different data order); seeds = Vicuna-7B alone sampling at T = 0.7, 3 seeds, same problems. Metric: GSM8K correct, code EvalPlus base tests.

## 1. Do orders and seeds flip the same problems?

P(order flip | seeds flip) vs P(order flip | seeds agree). "Order flips also seed flips" is the share of order-flip problems that also flip across seeds; independence would put it at the seed flip rate. p = one-sided Fisher exact.

| Run | Prompts | Setting | n | Order flips | Seed flips | P(order flip \| seed flip) | P(order flip \| seeds agree) | Order flips also seed flips (indep.) | p |
|---|---|---|---|---|---|---|---|---|---|
| set | gsm8k_test500 | greedy | 500 | 4 | 104 | 3 | 0 | 75 (21) | 0.03 |
| set | gsm8k_test500 | eps0.25 | 500 | 62 | 104 | 26 | 9 | 44 (21) | 1.1e-05 |
| set | gsm8k_test500 | eps0.09 | 500 | 80 | 104 | 35 | 11 | 45 (21) | 6.2e-08 |
| set | gsm8k_test500 | eps0.03 | 500 | 77 | 104 | 32 | 11 | 43 (21) | 1.2e-06 |
| set | gsm8k_test500 | eps0.01 | 500 | 79 | 104 | 33 | 11 | 43 (21) | 6.9e-07 |
| set | probe | greedy | 200 | 1 | 48 | 2 | 0 | 100 (24) | 0.24 |
| set | probe | eps0.25 | 200 | 23 | 48 | 23 | 8 | 48 (24) | 0.007 |
| set | probe | eps0.09 | 200 | 30 | 48 | 31 | 10 | 50 (24) | 0.00068 |
| set | probe | eps0.03 | 200 | 37 | 48 | 38 | 12 | 49 (24) | 0.00024 |
| set | probe | eps0.01 | 200 | 33 | 48 | 44 | 8 | 64 (24) | 8.4e-08 |
| set_g_hard | humaneval | greedy | 164 | 0 | 21 | 0 | 0 | – (13) | nan |
| set_g_hard | humaneval | eps0.25 | 164 | 11 | 21 | 10 | 6 | 18 (13) | 0.42 |
| set_g_hard | humaneval | eps0.09 | 164 | 16 | 21 | 24 | 8 | 31 (13) | 0.036 |
| set_g_hard | humaneval | eps0.03 | 164 | 17 | 21 | 33 | 7 | 41 (13) | 0.0018 |
| set_g_hard | humaneval | eps0.01 | 164 | 15 | 21 | 38 | 5 | 53 (13) | 6.9e-05 |
| set_g_hard | mbppplus | greedy | 378 | 2 | 84 | 2 | 0 | 100 (22) | 0.049 |
| set_g_hard | mbppplus | eps0.25 | 378 | 43 | 84 | 21 | 9 | 42 (22) | 0.0017 |
| set_g_hard | mbppplus | eps0.09 | 378 | 61 | 84 | 29 | 13 | 39 (22) | 0.0007 |
| set_g_hard | mbppplus | eps0.03 | 378 | 70 | 84 | 36 | 14 | 43 (22) | 1.3e-05 |
| set_g_hard | mbppplus | eps0.01 | 378 | 74 | 84 | 37 | 15 | 42 (22) | 1.5e-05 |
| set_g_mixed4 | gsm8k_test500 | greedy | 500 | 3 | 104 | 1 | 1 | 33 (21) | 0.5 |
| set_g_mixed4 | gsm8k_test500 | eps0.25 | 500 | 62 | 104 | 34 | 7 | 56 (21) | 2.6e-11 |
| set_g_mixed4 | gsm8k_test500 | eps0.09 | 500 | 60 | 104 | 29 | 8 | 50 (21) | 5.8e-08 |
| set_g_mixed4 | gsm8k_test500 | eps0.03 | 500 | 84 | 104 | 37 | 12 | 45 (21) | 1.8e-08 |
| set_g_mixed4 | gsm8k_test500 | eps0.01 | 500 | 80 | 104 | 34 | 11 | 44 (21) | 2.6e-07 |
| set_g_mixed4 | probe | greedy | 100 | 1 | 27 | 4 | 0 | 100 (27) | 0.27 |
| set_g_mixed4 | probe | eps0.25 | 100 | 19 | 27 | 48 | 8 | 68 (27) | 2.8e-05 |
| set_g_mixed4 | probe | eps0.09 | 100 | 13 | 27 | 26 | 8 | 54 (27) | 0.027 |
| set_g_mixed4 | probe | eps0.03 | 100 | 13 | 27 | 33 | 5 | 69 (27) | 0.0008 |
| set_g_mixed4 | probe | eps0.01 | 100 | 17 | 27 | 37 | 10 | 59 (27) | 0.0024 |

## Pooled over runs and prompt sets

| Settings | Problem-settings | P(order flip \| seed flip) | P(order flip \| seeds agree) | Odds ratio | p |
|---|---|---|---|---|---|
| greedy | 1842 | 2 | 0 | 10.2 | 0.00033 |
| typical | 7368 | 32 | 10 | 4.3 | 2.7e-91 |

Pooled rows repeat problems across settings and runs, so the p-value is optimistic; per-row p-values above are the fair test.

## 2. Flip rate adjusted for accuracy

Within group: flips among problems at least one of the 3 gets right. Common: flips among problems solved at least once by any head, setting or seed (same denominator for orders and seeds); order − seed with paired 95% bootstrap CI.

| Run | Prompts | Setting | Within group: orders / seeds (%) | Common n | Common: orders / seeds (%) | Order − seed (pts) |
|---|---|---|---|---|---|---|
| set | gsm8k_test500 | greedy | 6 / 92 | 240 | 2 / 43 | -42 [-48, -36] |
| set | gsm8k_test500 | eps0.25 | 70 / 92 | 240 | 26 / 43 | -18 [-25, -9] |
| set | gsm8k_test500 | eps0.09 | 81 / 92 | 240 | 33 / 43 | -10 [-18, -2] |
| set | gsm8k_test500 | eps0.03 | 85 / 92 | 240 | 32 / 43 | -11 [-20, -2] |
| set | gsm8k_test500 | eps0.01 | 87 / 92 | 240 | 33 / 43 | -10 [-19, -2] |
| set | probe | greedy | 3 / 92 | 95 | 1 / 51 | -49 [-60, -39] |
| set | probe | eps0.25 | 56 / 92 | 95 | 24 / 51 | -26 [-39, -13] |
| set | probe | eps0.09 | 71 / 92 | 95 | 32 / 51 | -19 [-34, -5] |
| set | probe | eps0.03 | 82 / 92 | 95 | 39 / 51 | -12 [-26, +3] |
| set | probe | eps0.01 | 82 / 92 | 95 | 35 / 51 | -16 [-28, -3] |
| set_g_hard | humaneval | greedy | 0 / 66 | 51 | 0 / 41 | -41 [-55, -27] |
| set_g_hard | humaneval | eps0.25 | 42 / 66 | 51 | 22 / 41 | -20 [-37, +0] |
| set_g_hard | humaneval | eps0.09 | 62 / 66 | 51 | 31 / 41 | -10 [-29, +10] |
| set_g_hard | humaneval | eps0.03 | 68 / 66 | 51 | 33 / 41 | -8 [-25, +10] |
| set_g_hard | humaneval | eps0.01 | 71 / 66 | 51 | 29 / 41 | -12 [-29, +6] |
| set_g_hard | mbppplus | greedy | 3 / 84 | 179 | 1 / 47 | -46 [-53, -38] |
| set_g_hard | mbppplus | eps0.25 | 48 / 84 | 179 | 24 / 47 | -23 [-32, -13] |
| set_g_hard | mbppplus | eps0.09 | 61 / 84 | 179 | 34 / 47 | -13 [-23, -2] |
| set_g_hard | mbppplus | eps0.03 | 74 / 84 | 179 | 39 / 47 | -8 [-18, +3] |
| set_g_hard | mbppplus | eps0.01 | 81 / 84 | 179 | 41 / 47 | -6 [-16, +6] |
| set_g_mixed4 | gsm8k_test500 | greedy | 5 / 92 | 227 | 1 / 46 | -44 [-51, -38] |
| set_g_mixed4 | gsm8k_test500 | eps0.25 | 68 / 92 | 227 | 27 / 46 | -19 [-26, -10] |
| set_g_mixed4 | gsm8k_test500 | eps0.09 | 69 / 92 | 227 | 26 / 46 | -19 [-28, -11] |
| set_g_mixed4 | gsm8k_test500 | eps0.03 | 86 / 92 | 227 | 37 / 46 | -9 [-18, +0] |
| set_g_mixed4 | gsm8k_test500 | eps0.01 | 84 / 92 | 227 | 35 / 46 | -11 [-19, -1] |
| set_g_mixed4 | probe | greedy | 6 / 96 | 44 | 2 / 61 | -59 [-73, -45] |
| set_g_mixed4 | probe | eps0.25 | 79 / 96 | 44 | 43 / 61 | -18 [-36, +0] |
| set_g_mixed4 | probe | eps0.09 | 65 / 96 | 44 | 30 / 61 | -32 [-52, -11] |
| set_g_mixed4 | probe | eps0.03 | 81 / 96 | 44 | 30 / 61 | -32 [-50, -14] |
| set_g_mixed4 | probe | eps0.01 | 94 / 96 | 44 | 39 / 61 | -23 [-41, -2] |
