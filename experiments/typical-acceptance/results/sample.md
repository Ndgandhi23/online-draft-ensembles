# Lossless speculative sampling across seed heads

Vicuna-7B-v1.3, EAGLE-1 tree rejection sampling at T = 0.7 (bonus-token temperature fixed), 3 sampling seeds shared by all heads. Head flips = h1–h3 at the same seed not all right or all wrong (mean over seeds). Seed flips = one head across the 3 seeds (mean over h1–h3). Target alone = Vicuna sampling without a draft. GSM8K: correct; code: EvalPlus base tests. 95% bootstrap CIs over problems.

| Run | Prompts | n | Seeds | Accuracy start / h1 / h2 / h3 (%) | Target alone (%) | Head flips (%) | Seed flips, heads (%) | Seed flips, target alone (%) | Same text h1–h3 | Speed start / h1 / h2 / h3 |
|---|---|---|---|---|---|---|---|---|---|---|
| set | gsm8k_test500 | 500 | 3 | 11.7 / 9.8 / 9.1 / 10.8 | 10.1 | 18.0 [15.7, 20.3] | 20.3 [17.8, 23.1] | 20.8 [17.2, 24.4] | 0.02 | 1.83 / 2.16 / 2.15 / 2.16 |
| set_g_hard | humaneval | 164 | 3 | 11.0 / 10.0 / 11.4 / 11.4 | 12.4 | 13.4 [9.8, 17.5] | 14.2 [10.0, 18.7] | 12.8 [7.9, 18.3] | 0.00 | 3.99 / 3.97 / 3.94 / 3.94 |
| set_g_hard | mbppplus | 378 | 3 | 15.5 / 13.5 / 14.3 / 15.6 | 14.1 | 19.6 [16.6, 22.6] | 23.7 [20.0, 27.2] | 22.2 [18.3, 26.7] | 0.00 | 3.90 / 3.89 / 3.88 / 3.85 |
| set_g_mixed4 | gsm8k_test500 | 500 | 3 | 11.7 / 10.6 / 10.8 / 11.4 | 10.1 | 19.1 [16.7, 21.5] | 22.6 [19.7, 25.5] | 20.8 [17.2, 24.4] | 0.02 | 3.64 / 3.78 / 3.80 / 3.79 |
