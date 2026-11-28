# Lossless selector check

Greedy (lossless) rows of the sweep. Speed = tokens per target forward pass. Heads h1–h3. Oracle = fastest head per prompt minus the 3 heads' mean. Split-half = pick the fastest head on the first half of the tokens, score it on the second half (minus the 3 heads' second-half mean). r = correlation of per-prompt centred speeds between halves. Realizable fraction = split-half selector gain / second-half oracle gain (paired bootstrap): the share of the per-prompt headroom a real selector captures. Values in tokens/step, 95% bootstrap CI.

| Run | Prompts | n | Mean speed | Oracle gain (whole) | Oracle gain (2nd half) | Split-half selector gain | r between halves | Realizable fraction |
|---|---|---|---|---|---|---|---|---|
| set_g_hard | humaneval | 164 | 4.15 | +0.080 [+0.071, +0.089] | +0.103 [+0.090, +0.117] | +0.007 [-0.009, +0.024] | 0.10 | 7% [-10, 23] |
| set_g_hard | mbppplus | 378 | 4.06 | +0.085 [+0.078, +0.094] | +0.125 [+0.113, +0.140] | +0.016 [-0.001, +0.032] | 0.10 | 12% [-0, 25] |
| set_g_hard | probe | 257 | 3.54 | +0.076 [+0.066, +0.089] | +0.105 [+0.091, +0.120] | +0.012 [-0.004, +0.030] | 0.30 | 11% [-3, 26] |
| set_g_mixed4 | gsm8k_test500 | 413 | 4.03 | +0.086 [+0.080, +0.092] | +0.132 [+0.122, +0.142] | -0.012 [-0.025, +0.002] | -0.02 | -9% [-20, 1] |
| set_g_mixed4 | probe | 190 | 3.71 | +0.082 [+0.074, +0.091] | +0.125 [+0.111, +0.139] | -0.008 [-0.028, +0.014] | -0.05 | -6% [-23, 10] |
| set | gsm8k_test500 | 413 | 2.30 | +0.051 [+0.047, +0.056] | +0.076 [+0.067, +0.088] | +0.014 [+0.003, +0.027] | 0.11 | 18% [4, 32] |
| set | probe | 187 | 2.35 | +0.057 [+0.050, +0.064] | +0.083 [+0.072, +0.095] | +0.016 [+0.003, +0.029] | 0.19 | 19% [2, 34] |
| all | all | 2002 | 3.44 | +0.074 [+0.071, +0.077] | +0.108 [+0.103, +0.113] | +0.006 [+0.000, +0.012] | 0.08 | 6% [0, 11] |
