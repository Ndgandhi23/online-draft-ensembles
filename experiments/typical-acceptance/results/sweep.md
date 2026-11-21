# Typical-acceptance sweep across data orders

Vicuna-7B-v1.3, EAGLE-1, 26-node tree, T = 0.7, extra token greedy. `start` = before online training; h1–h3 differ only in data order. Flip rate = share of prompts where h1–h3 aren't all right or all wrong (95% bootstrap CI). Pairwise = mean over the 3 pairs of the share of prompts where two heads differ in correctness.

## Speed and text

| Run | Prompts | Setting | n | Acc. len start / h1 / h2 / h3 | Per-prompt sd across orders | Text differs (h1–h3) | Median first diff |
|---|---|---|---|---|---|---|---|
| set | gsm8k_test500 | greedy | 500 | 1.98 / 2.29 / 2.27 / 2.28 | 0.058 | 0.11 | 96 |
| set | gsm8k_test500 | eps0.25 | 500 | 2.09 / 2.39 / 2.37 / 2.38 | 0.105 | 0.81 | 28 |
| set | gsm8k_test500 | eps0.09 | 500 | 2.19 / 2.45 / 2.43 / 2.45 | 0.131 | 0.91 | 19 |
| set | gsm8k_test500 | eps0.03 | 500 | 2.28 / 2.53 / 2.52 / 2.54 | 0.146 | 0.94 | 15 |
| set | gsm8k_test500 | eps0.01 | 500 | 2.42 / 2.61 / 2.58 / 2.62 | 0.167 | 0.96 | 12 |
| set | probe | greedy | 400 | 1.56 / 2.55 / 2.56 / 2.57 | 0.106 | 0.07 | 73 |
| set | probe | eps0.25 | 400 | 1.62 / 2.66 / 2.67 / 2.70 | 0.157 | 0.66 | 17 |
| set | probe | eps0.09 | 400 | 1.67 / 2.78 / 2.78 / 2.77 | 0.202 | 0.82 | 13 |
| set | probe | eps0.03 | 400 | 1.74 / 2.84 / 2.88 / 2.87 | 0.236 | 0.89 | 10 |
| set | probe | eps0.01 | 400 | 1.82 / 2.96 / 3.00 / 2.98 | 0.287 | 0.94 | 8 |
| set_g_hard | humaneval | greedy | 164 | 4.16 / 4.15 / 4.14 / 4.12 | 0.082 | 0.26 | 235 |
| set_g_hard | humaneval | eps0.25 | 164 | 4.48 / 4.43 / 4.42 / 4.42 | 0.155 | 1.00 | 60 |
| set_g_hard | humaneval | eps0.09 | 164 | 4.62 / 4.59 / 4.56 / 4.58 | 0.172 | 1.00 | 46 |
| set_g_hard | humaneval | eps0.03 | 164 | 4.75 / 4.73 / 4.75 / 4.77 | 0.183 | 1.00 | 36 |
| set_g_hard | humaneval | eps0.01 | 164 | 4.92 / 4.87 / 4.89 / 4.89 | 0.205 | 0.99 | 31 |
| set_g_hard | mbppplus | greedy | 378 | 4.06 / 4.06 / 4.06 / 4.02 | 0.090 | 0.23 | 163 |
| set_g_hard | mbppplus | eps0.25 | 378 | 4.40 / 4.36 / 4.34 / 4.33 | 0.184 | 1.00 | 40 |
| set_g_hard | mbppplus | eps0.09 | 378 | 4.58 / 4.52 / 4.52 / 4.50 | 0.194 | 1.00 | 26 |
| set_g_hard | mbppplus | eps0.03 | 378 | 4.76 / 4.74 / 4.73 / 4.69 | 0.203 | 1.00 | 19 |
| set_g_hard | mbppplus | eps0.01 | 378 | 4.95 / 4.89 / 4.88 / 4.86 | 0.207 | 1.00 | 15 |
| set_g_hard | probe | greedy | 400 | 2.90 / 2.99 / 3.00 / 3.01 | 0.076 | 0.15 | 135 |
| set_g_hard | probe | eps0.25 | 400 | 3.07 / 3.18 / 3.19 / 3.18 | 0.165 | 0.74 | 29 |
| set_g_hard | probe | eps0.09 | 400 | 3.18 / 3.27 / 3.33 / 3.30 | 0.193 | 0.84 | 22 |
| set_g_hard | probe | eps0.03 | 400 | 3.35 / 3.41 / 3.45 / 3.45 | 0.200 | 0.89 | 16 |
| set_g_hard | probe | eps0.01 | 400 | 3.49 / 3.59 / 3.59 / 3.62 | 0.236 | 0.92 | 13 |
| set_g_mixed4 | gsm8k_test500 | greedy | 500 | 3.80 / 3.96 / 3.99 / 3.99 | 0.105 | 0.12 | 107 |
| set_g_mixed4 | gsm8k_test500 | eps0.25 | 500 | 4.01 / 4.16 / 4.22 / 4.21 | 0.201 | 0.87 | 23 |
| set_g_mixed4 | gsm8k_test500 | eps0.09 | 500 | 4.20 / 4.33 / 4.38 / 4.37 | 0.215 | 0.94 | 17 |
| set_g_mixed4 | gsm8k_test500 | eps0.03 | 500 | 4.37 / 4.51 / 4.54 / 4.53 | 0.218 | 0.97 | 14 |
| set_g_mixed4 | gsm8k_test500 | eps0.01 | 500 | 4.58 / 4.70 / 4.72 / 4.70 | 0.233 | 0.98 | 12 |
| set_g_mixed4 | probe | greedy | 400 | 3.22 / 3.42 / 3.43 / 3.44 | 0.114 | 0.06 | 79 |
| set_g_mixed4 | probe | eps0.25 | 400 | 3.40 / 3.61 / 3.63 / 3.64 | 0.168 | 0.66 | 24 |
| set_g_mixed4 | probe | eps0.09 | 400 | 3.56 / 3.74 / 3.77 / 3.78 | 0.194 | 0.77 | 16 |
| set_g_mixed4 | probe | eps0.03 | 400 | 3.71 / 3.89 / 3.90 / 3.90 | 0.209 | 0.86 | 13 |
| set_g_mixed4 | probe | eps0.01 | 400 | 3.85 / 4.04 / 4.07 / 4.04 | 0.233 | 0.89 | 11 |

## Task accuracy and flips

| Run | Prompts | Metric | Setting | n | Accuracy start / h1 / h2 / h3 (%) | Flip rate h1–h3 (%) | Pairwise flip (%) | Largest order gap (pts) | Start − order mean (pts) |
|---|---|---|---|---|---|---|---|---|---|
| set | gsm8k_test500 | correct | greedy | 500 | 11.8 / 11.8 / 12.6 / 12.4 | 0.8 [0.2, 1.6] | 0.5 | h1−h2 -0.8 [-1.6, -0.2] | -0.5 |
| set | gsm8k_test500 | correct | eps0.25 | 500 | 12.0 / 11.8 / 10.2 / 10.6 | 12.4 [9.8, 15.4] | 8.3 | h1−h2 +1.6 [-1.0, +4.0] | +1.1 |
| set | gsm8k_test500 | correct | eps0.09 | 500 | 12.2 / 12.0 / 9.8 / 11.6 | 16.0 [12.8, 19.2] | 10.7 | h1−h2 +2.2 [-0.4, +5.0] | +1.1 |
| set | gsm8k_test500 | correct | eps0.03 | 500 | 9.4 / 10.0 / 9.8 / 9.0 | 15.4 [12.4, 18.6] | 10.3 | h1−h3 +1.0 [-1.8, +4.0] | -0.2 |
| set | gsm8k_test500 | correct | eps0.01 | 500 | 9.4 / 7.8 / 11.8 / 8.2 | 15.8 [12.6, 19.0] | 10.5 | h1−h2 -4.0 [-6.6, -1.4] | +0.1 |
| set | probe | correct | greedy | 200 | 17.0 / 16.5 / 17.0 / 17.0 | 0.5 [0.0, 1.5] | 0.3 | h1−h2 -0.5 [-1.5, +0.0] | +0.2 |
| set | probe | correct | eps0.25 | 200 | 15.0 / 12.5 / 16.0 / 14.5 | 11.5 [7.5, 16.0] | 7.7 | h1−h2 -3.5 [-8.0, +1.0] | +0.7 |
| set | probe | correct | eps0.09 | 200 | 10.5 / 13.5 / 14.5 / 11.0 | 15.0 [10.5, 20.0] | 10.0 | h2−h3 +3.5 [-1.0, +8.0] | -2.5 |
| set | probe | correct | eps0.03 | 200 | 13.0 / 13.0 / 11.5 / 12.0 | 18.5 [13.5, 24.0] | 12.3 | h1−h2 +1.5 [-3.5, +6.5] | +0.8 |
| set | probe | correct | eps0.01 | 200 | 12.0 / 11.0 / 9.0 / 12.0 | 16.5 [11.5, 21.5] | 11.0 | h2−h3 -3.0 [-7.5, +1.5] | +1.3 |
| set_g_hard | humaneval | base_pass | greedy | 164 | 9.8 / 9.8 / 9.8 / 9.8 | 0.0 [0.0, 0.0] | 0.0 | h1−h2 +0.0 [+0.0, +0.0] | -0.0 |
| set_g_hard | humaneval | base_pass | eps0.25 | 164 | 11.0 / 12.2 / 10.4 / 12.2 | 6.7 [3.0, 11.0] | 4.5 | h1−h2 +1.8 [-0.6, +4.3] | -0.6 |
| set_g_hard | humaneval | base_pass | eps0.09 | 164 | 7.9 / 10.4 / 7.9 / 12.2 | 9.8 [5.5, 14.6] | 6.5 | h2−h3 -4.3 [-7.9, -0.6] | -2.2 |
| set_g_hard | humaneval | base_pass | eps0.03 | 164 | 9.1 / 8.5 / 10.4 / 9.8 | 10.4 [6.1, 15.2] | 6.9 | h1−h2 -1.8 [-6.1, +2.4] | -0.4 |
| set_g_hard | humaneval | base_pass | eps0.01 | 164 | 7.9 / 7.9 / 9.1 / 6.7 | 9.1 [4.9, 13.4] | 6.1 | h2−h3 +2.4 [-1.2, +6.1] | +0.0 |
| set_g_hard | humaneval | plus_pass | greedy | 164 | 8.5 / 8.5 / 8.5 / 8.5 | 0.0 [0.0, 0.0] | 0.0 | h1−h2 +0.0 [+0.0, +0.0] | +0.0 |
| set_g_hard | humaneval | plus_pass | eps0.25 | 164 | 9.8 / 10.4 / 8.5 / 9.8 | 6.1 [3.0, 9.8] | 4.1 | h1−h2 +1.8 [-0.6, +4.9] | +0.2 |
| set_g_hard | humaneval | plus_pass | eps0.09 | 164 | 5.5 / 9.1 / 7.3 / 11.0 | 10.4 [6.1, 15.2] | 6.9 | h2−h3 -3.7 [-7.9, +0.0] | -3.7 |
| set_g_hard | humaneval | plus_pass | eps0.03 | 164 | 7.3 / 7.3 / 7.9 / 9.1 | 7.9 [4.3, 12.2] | 5.3 | h1−h3 -1.8 [-5.5, +1.8] | -0.8 |
| set_g_hard | humaneval | plus_pass | eps0.01 | 164 | 7.3 / 6.1 / 6.7 / 4.9 | 6.1 [2.4, 9.8] | 4.1 | h2−h3 +1.8 [-0.6, +4.9] | +1.4 |
| set_g_hard | mbppplus | base_pass | greedy | 378 | 18.0 / 18.5 / 18.0 / 18.3 | 0.5 [0.0, 1.3] | 0.4 | h1−h2 +0.5 [+0.0, +1.3] | -0.3 |
| set_g_hard | mbppplus | base_pass | eps0.25 | 378 | 16.4 / 18.5 / 17.2 / 16.7 | 11.4 [8.2, 14.6] | 7.6 | h1−h3 +1.9 [-1.1, +4.5] | -1.1 |
| set_g_hard | mbppplus | base_pass | eps0.09 | 378 | 15.6 / 16.7 / 17.7 / 18.0 | 16.1 [12.4, 19.8] | 10.8 | h1−h3 -1.3 [-4.5, +2.1] | -1.9 |
| set_g_hard | mbppplus | base_pass | eps0.03 | 378 | 12.2 / 15.1 / 15.6 / 16.4 | 18.5 [14.6, 22.8] | 12.3 | h1−h3 -1.3 [-5.0, +2.6] | -3.5 |
| set_g_hard | mbppplus | base_pass | eps0.01 | 378 | 10.6 / 14.0 / 12.7 / 11.9 | 19.6 [15.6, 23.8] | 13.1 | h1−h3 +2.1 [-1.6, +5.8] | -2.3 |
| set_g_hard | mbppplus | plus_pass | greedy | 378 | 15.1 / 15.9 / 15.1 / 15.3 | 0.8 [0.0, 1.9] | 0.5 | h1−h2 +0.8 [+0.0, +1.6] | -0.4 |
| set_g_hard | mbppplus | plus_pass | eps0.25 | 378 | 13.5 / 14.6 / 14.3 / 13.0 | 7.9 [5.3, 10.8] | 5.3 | h1−h3 +1.6 [-0.8, +4.0] | -0.4 |
| set_g_hard | mbppplus | plus_pass | eps0.09 | 378 | 13.0 / 13.2 / 15.3 / 15.9 | 13.0 [9.8, 16.4] | 8.6 | h1−h3 -2.6 [-5.8, +0.5] | -1.9 |
| set_g_hard | mbppplus | plus_pass | eps0.03 | 378 | 10.3 / 13.5 / 13.0 / 13.5 | 15.3 [11.9, 19.0] | 10.2 | h1−h2 +0.5 [-2.4, +3.7] | -3.0 |
| set_g_hard | mbppplus | plus_pass | eps0.01 | 378 | 9.3 / 10.3 / 10.3 / 9.8 | 15.9 [12.2, 19.6] | 10.6 | h1−h3 +0.5 [-2.9, +4.0] | -0.9 |
| set_g_mixed4 | gsm8k_test500 | correct | greedy | 500 | 12.2 / 11.8 / 11.8 / 11.8 | 0.6 [0.0, 1.4] | 0.4 | h1−h2 +0.0 [-0.6, +0.6] | +0.4 |
| set_g_mixed4 | gsm8k_test500 | correct | eps0.25 | 500 | 10.8 / 10.4 / 12.0 / 12.4 | 12.4 [9.6, 15.2] | 8.3 | h1−h3 -2.0 [-4.4, +0.4] | -0.8 |
| set_g_mixed4 | gsm8k_test500 | correct | eps0.09 | 500 | 12.4 / 10.0 / 11.0 / 10.0 | 12.0 [9.2, 15.0] | 8.0 | h1−h2 -1.0 [-3.6, +1.6] | +2.1 |
| set_g_mixed4 | gsm8k_test500 | correct | eps0.03 | 500 | 10.2 / 11.0 / 10.6 / 8.4 | 16.8 [13.8, 20.2] | 11.2 | h1−h3 +2.6 [-0.4, +5.4] | +0.2 |
| set_g_mixed4 | gsm8k_test500 | correct | eps0.01 | 500 | 7.2 / 11.0 / 10.0 / 8.2 | 16.0 [12.8, 19.2] | 10.7 | h1−h3 +2.8 [-0.2, +5.6] | -2.5 |
| set_g_mixed4 | probe | correct | greedy | 100 | 17.0 / 18.0 / 17.0 / 18.0 | 1.0 [0.0, 3.0] | 0.7 | h1−h2 +1.0 [+0.0, +3.0] | -0.7 |
| set_g_mixed4 | probe | correct | eps0.25 | 100 | 10.0 / 12.0 / 18.0 / 11.0 | 19.0 [11.0, 27.0] | 12.7 | h2−h3 +7.0 [+0.0, +14.0] | -3.7 |
| set_g_mixed4 | probe | correct | eps0.09 | 100 | 12.0 / 11.0 / 15.0 / 12.0 | 13.0 [7.0, 20.0] | 8.7 | h1−h2 -4.0 [-10.0, +2.0] | -0.7 |
| set_g_mixed4 | probe | correct | eps0.03 | 100 | 12.0 / 10.0 / 10.0 / 8.0 | 13.0 [7.0, 20.0] | 8.7 | h1−h3 +2.0 [-4.0, +8.0] | +2.7 |
| set_g_mixed4 | probe | correct | eps0.01 | 100 | 11.0 / 9.0 / 10.0 / 9.0 | 17.0 [10.0, 24.0] | 11.3 | h1−h2 -1.0 [-7.0, +5.0] | +1.7 |

## Seed baseline: target alone, sampling at T = 0.7, 3 seeds

| Prompts | Metric | n | Accuracy seed 0 / 1 / 2 (%) | Flip rate across seeds (%) | Pairwise flip (%) |
|---|---|---|---|---|---|
| gsm8k_test500 | correct | 500 | 10.6 / 8.2 / 11.6 | 20.8 [17.4, 24.6] | 13.9 |
| humaneval | base_pass | 164 | 11.0 / 12.2 / 14.0 | 12.8 [7.9, 18.3] | 8.5 |
| humaneval | plus_pass | 164 | 9.1 / 10.4 / 12.2 | 9.8 [5.5, 14.6] | 6.5 |
| mbppplus | base_pass | 378 | 14.8 / 13.2 / 14.3 | 22.2 [18.0, 26.5] | 14.8 |
| mbppplus | plus_pass | 378 | 12.4 / 11.4 / 12.4 | 18.3 [14.3, 22.2] | 12.2 |
| probe_gsm8k | correct | 200 | 12.5 / 14.5 / 13.0 | 24.0 [18.0, 30.0] | 16.0 |

