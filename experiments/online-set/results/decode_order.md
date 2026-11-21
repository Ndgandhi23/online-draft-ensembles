# Real tree decoding across data orders (EAGLE-1, 26-node tree, greedy, final heads)

Accepted length = tokens per target forward pass. `start` = the checkpoint before online training; h1–h3 differ only in data order; `h1 again` = h1 decoded a second time (timing noise).

## set (400 prompts)

| Domain | Prompts | Acc. len start / h1 / h2 / h3 | Tok/s start / h1 / h2 / h3 | Per-prompt sd across orders | Same head twice (abs diff) | Sd across prompts | Orders differ > 0.1 / > 0.25 | Same text (h1–h3) | Sd across orders, same-text prompts |
|---|---|---|---|---|---|---|---|---|---|
| gsm8k | 200 | 1.99 / 2.32 / 2.30 / 2.32 | 59 / 69 / 69 / 69 | 0.062 | 0.000 | 0.277 | 0.46 / 0.10 | 0.68 | 0.057 |
| spider | 200 | 1.14 / 2.78 / 2.83 / 2.83 | 33 / 75 / 76 / 76 | 0.150 | 0.000 | 0.593 | 0.66 / 0.43 | 0.69 | 0.150 |
| all | 400 | 1.56 / 2.55 / 2.56 / 2.57 | 46 / 72 / 72 / 73 | 0.106 | 0.000 | 0.525 | 0.56 / 0.27 | 0.68 | 0.104 |

Mean accepted-length gap between order heads, paired bootstrap over prompts:

| Domain | Pair | Gap | 95% CI |
|---|---|---|---|
| gsm8k | h1 − h2 | +0.018 | [+0.003, +0.034] |
| gsm8k | h1 − h3 | -0.001 | [-0.017, +0.015] |
| gsm8k | h2 − h3 | -0.019 | [-0.034, -0.004] |
| spider | h1 − h2 | -0.045 | [-0.086, -0.002] |
| spider | h1 − h3 | -0.048 | [-0.091, -0.007] |
| spider | h2 − h3 | -0.002 | [-0.044, +0.039] |
| all | h1 − h2 | -0.014 | [-0.037, +0.009] |
| all | h1 − h3 | -0.024 | [-0.048, -0.003] |
| all | h2 − h3 | -0.011 | [-0.034, +0.012] |

## set_g_mixed4 (400 prompts)

| Domain | Prompts | Acc. len start / h1 / h2 / h3 | Tok/s start / h1 / h2 / h3 | Per-prompt sd across orders | Same head twice (abs diff) | Sd across prompts | Orders differ > 0.1 / > 0.25 | Same text (h1–h3) | Sd across orders, same-text prompts |
|---|---|---|---|---|---|---|---|---|---|
| cnndm | 100 | 3.26 / 3.42 / 3.42 / 3.42 | 92 / 96 / 96 / 96 | 0.080 | 0.000 | 0.301 | 0.67 / 0.15 | 0.75 | 0.075 |
| gsm8k | 100 | 3.77 / 3.90 / 3.94 / 3.94 | 111 / 115 / 116 / 116 | 0.099 | 0.000 | 0.410 | 0.72 / 0.22 | 0.63 | 0.087 |
| spider | 100 | 2.96 / 3.39 / 3.37 / 3.42 | 80 / 90 / 90 / 91 | 0.173 | 0.000 | 0.546 | 0.59 / 0.51 | 0.70 | 0.166 |
| wmt | 100 | 2.89 / 2.99 / 2.99 / 2.98 | 78 / 80 / 80 / 80 | 0.101 | 0.000 | 0.566 | 0.50 / 0.32 | 0.85 | 0.082 |
| all | 400 | 3.22 / 3.43 / 3.43 / 3.44 | 90 / 95 / 96 / 96 | 0.113 | 0.000 | 0.574 | 0.62 / 0.30 | 0.73 | 0.101 |

Mean accepted-length gap between order heads, paired bootstrap over prompts:

| Domain | Pair | Gap | 95% CI |
|---|---|---|---|
| cnndm | h1 − h2 | -0.003 | [-0.028, +0.023] |
| cnndm | h1 − h3 | +0.001 | [-0.026, +0.027] |
| cnndm | h2 − h3 | +0.003 | [-0.024, +0.031] |
| gsm8k | h1 − h2 | -0.038 | [-0.075, +0.002] |
| gsm8k | h1 − h3 | -0.032 | [-0.068, +0.004] |
| gsm8k | h2 − h3 | +0.006 | [-0.025, +0.038] |
| spider | h1 − h2 | +0.018 | [-0.056, +0.101] |
| spider | h1 − h3 | -0.023 | [-0.086, +0.046] |
| spider | h2 − h3 | -0.041 | [-0.115, +0.035] |
| wmt | h1 − h2 | +0.001 | [-0.046, +0.049] |
| wmt | h1 − h3 | +0.009 | [-0.037, +0.060] |
| wmt | h2 − h3 | +0.009 | [-0.029, +0.049] |
| all | h1 − h2 | -0.005 | [-0.031, +0.021] |
| all | h1 − h3 | -0.011 | [-0.035, +0.014] |
| all | h2 − h3 | -0.006 | [-0.030, +0.017] |

## set_g_hard (400 prompts)

| Domain | Prompts | Acc. len start / h1 / h2 / h3 | Tok/s start / h1 / h2 / h3 | Per-prompt sd across orders | Same head twice (abs diff) | Sd across prompts | Orders differ > 0.1 / > 0.25 | Same text (h1–h3) | Sd across orders, same-text prompts |
|---|---|---|---|---|---|---|---|---|---|
| code | 100 | 4.21 / 4.21 / 4.22 / 4.23 | 124 / 124 / 124 / 125 | 0.079 | 0.000 | 0.370 | 0.59 / 0.15 | 0.70 | 0.070 |
| ende | 100 | 1.66 / 1.79 / 1.83 / 1.81 | 48 / 52 / 53 / 52 | 0.062 | 0.000 | 0.299 | 0.51 / 0.10 | 0.81 | 0.060 |
| enzh | 100 | 1.79 / 1.96 / 1.98 / 1.95 | 53 / 58 / 59 / 58 | 0.063 | 0.000 | 0.351 | 0.43 / 0.08 | 0.73 | 0.056 |
| math | 100 | 3.92 / 4.02 / 3.98 / 4.03 | 116 / 119 / 118 / 120 | 0.100 | 0.000 | 0.352 | 0.67 / 0.23 | 0.50 | 0.098 |
| all | 400 | 2.90 / 2.99 / 3.00 / 3.01 | 85 / 88 / 88 / 89 | 0.076 | 0.000 | 1.171 | 0.55 / 0.14 | 0.69 | 0.069 |

Mean accepted-length gap between order heads, paired bootstrap over prompts:

| Domain | Pair | Gap | 95% CI |
|---|---|---|---|
| code | h1 − h2 | -0.015 | [-0.042, +0.011] |
| code | h1 − h3 | -0.023 | [-0.070, +0.013] |
| code | h2 − h3 | -0.008 | [-0.052, +0.026] |
| ende | h1 − h2 | -0.035 | [-0.060, -0.014] |
| ende | h1 − h3 | -0.018 | [-0.037, +0.001] |
| ende | h2 − h3 | +0.018 | [-0.006, +0.043] |
| enzh | h1 − h2 | -0.017 | [-0.039, +0.004] |
| enzh | h1 − h3 | +0.006 | [-0.016, +0.027] |
| enzh | h2 − h3 | +0.023 | [+0.002, +0.044] |
| math | h1 − h2 | +0.036 | [+0.001, +0.072] |
| math | h1 − h3 | -0.014 | [-0.052, +0.021] |
| math | h2 − h3 | -0.050 | [-0.086, -0.016] |
| all | h1 − h2 | -0.008 | [-0.022, +0.005] |
| all | h1 − h3 | -0.012 | [-0.028, +0.003] |
| all | h2 − h3 | -0.004 | [-0.020, +0.011] |

