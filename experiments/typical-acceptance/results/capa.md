# Chance-adjusted agreement (CAPA) across seed heads, settings and sampling seeds

Kappa = (observed agreement − chance agreement) / (1 − chance agreement); 0 = no more alike than independent models of the same accuracy, 1 = identical. Correctness kappa is error consistency (discrete CAPA). Answer kappa (GSM8K) counts two different wrong numbers as disagreement and takes chance agreement on a wrong number as 0. Mean over the 3 pairs in each group; 95% bootstrap CI over problems. Disagreement vs resampling = (1 − kappa) / (1 − kappa of the target alone across sampling seeds), correctness kappa: below 1 means the group changes answers less than resampling the target. See capa.py for definitions.

| Run | Prompts | n | Group | Accuracy (%) | Kappa, correctness | Kappa, answer (GSM8K) | Disagreement vs resampling |
|---|---|---|---|---|---|---|---|
| set | gsm8k_test500 | 500 | seed heads @ greedy | 12.3 | 0.98 [0.95, 0.99] | 0.95 [0.93, 0.97] | 0.03 [0.01, 0.07] |
| set | gsm8k_test500 | 500 | start vs seed heads @ greedy | 12.2 | 0.96 [0.92, 0.99] | 0.94 [0.92, 0.96] | 0.05 [0.01, 0.11] |
| set | gsm8k_test500 | 500 | seed heads @ eps0.25 | 10.9 | 0.57 [0.47, 0.66] | 0.46 [0.42, 0.50] | 0.56 [0.45, 0.69] |
| set | gsm8k_test500 | 500 | start vs seed heads @ eps0.25 | 11.1 | 0.45 [0.34, 0.54] | 0.33 [0.29, 0.37] | 0.72 [0.61, 0.87] |
| set | gsm8k_test500 | 500 | seed heads @ eps0.09 | 11.1 | 0.46 [0.36, 0.55] | 0.35 [0.31, 0.39] | 0.71 [0.59, 0.85] |
| set | gsm8k_test500 | 500 | start vs seed heads @ eps0.09 | 11.4 | 0.41 [0.31, 0.51] | 0.22 [0.19, 0.26] | 0.77 [0.64, 0.92] |
| set | gsm8k_test500 | 500 | seed heads @ eps0.03 | 9.6 | 0.41 [0.30, 0.50] | 0.28 [0.25, 0.32] | 0.78 [0.65, 0.94] |
| set | gsm8k_test500 | 500 | start vs seed heads @ eps0.03 | 9.6 | 0.28 [0.17, 0.39] | 0.17 [0.14, 0.20] | 0.94 [0.80, 1.12] |
| set | gsm8k_test500 | 500 | seed heads @ eps0.01 | 9.3 | 0.38 [0.27, 0.47] | 0.23 [0.20, 0.26] | 0.82 [0.68, 0.99] |
| set | gsm8k_test500 | 500 | start vs seed heads @ eps0.01 | 9.3 | 0.30 [0.18, 0.40] | 0.15 [0.12, 0.17] | 0.92 [0.77, 1.10] |
| set | gsm8k_test500 | 500 | seed heads @ lossless sample (same sampling seed) | 9.9 | 0.33 [0.25, 0.40] | 0.21 [0.19, 0.23] | 0.89 [0.78, 1.01] |
| set | gsm8k_test500 | 500 | sampling seeds, one head (lossless spec sampling) | 9.9 | 0.24 [0.16, 0.31] | 0.14 [0.12, 0.16] | 1.00 [0.89, 1.13] |
| set | gsm8k_test500 | 500 | sampling seeds, target alone | 10.1 | 0.24 [0.15, 0.34] | 0.14 [0.12, 0.16] | 1.00 [1.00, 1.00] |
| set | probe | 200 | seed heads @ greedy | 16.8 | 0.99 [0.96, 1.00] | 0.95 [0.93, 0.98] | 0.02 [0.00, 0.06] |
| set | probe | 200 | start vs seed heads @ greedy | 16.9 | 0.99 [0.98, 1.00] | 0.96 [0.93, 0.98] | 0.01 [0.00, 0.03] |
| set | probe | 200 | seed heads @ eps0.25 | 14.3 | 0.69 [0.55, 0.79] | 0.42 [0.36, 0.48] | 0.45 [0.29, 0.68] |
| set | probe | 200 | start vs seed heads @ eps0.25 | 14.5 | 0.50 [0.33, 0.63] | 0.33 [0.27, 0.39] | 0.73 [0.52, 1.02] |
| set | probe | 200 | seed heads @ eps0.09 | 13.0 | 0.56 [0.41, 0.69] | 0.30 [0.25, 0.36] | 0.64 [0.45, 0.87] |
| set | probe | 200 | start vs seed heads @ eps0.09 | 12.4 | 0.51 [0.34, 0.65] | 0.25 [0.20, 0.30] | 0.71 [0.50, 0.97] |
| set | probe | 200 | seed heads @ eps0.03 | 12.2 | 0.42 [0.27, 0.56] | 0.25 [0.21, 0.31] | 0.83 [0.60, 1.12] |
| set | probe | 200 | start vs seed heads @ eps0.03 | 12.4 | 0.27 [0.12, 0.40] | 0.15 [0.11, 0.19] | 1.06 [0.82, 1.37] |
| set | probe | 200 | seed heads @ eps0.01 | 10.7 | 0.43 [0.26, 0.57] | 0.23 [0.18, 0.27] | 0.83 [0.60, 1.12] |
| set | probe | 200 | start vs seed heads @ eps0.01 | 11.0 | 0.27 [0.10, 0.43] | 0.13 [0.09, 0.17] | 1.05 [0.78, 1.39] |
| set | probe | 200 | sampling seeds, target alone | 13.3 | 0.31 [0.19, 0.41] | 0.14 [0.11, 0.18] | 1.00 [1.00, 1.00] |
| set_g_hard | humaneval | 164 | seed heads @ greedy | 9.8 | 1.00 [1.00, 1.00] | – | 0.00 [0.00, 0.00] |
| set_g_hard | humaneval | 164 | start vs seed heads @ greedy | 9.8 | 1.00 [1.00, 1.00] | – | 0.00 [0.00, 0.00] |
| set_g_hard | humaneval | 164 | seed heads @ eps0.25 | 11.6 | 0.78 [0.63, 0.90] | – | 0.55 [0.24, 1.09] |
| set_g_hard | humaneval | 164 | start vs seed heads @ eps0.25 | 11.4 | 0.75 [0.59, 0.87] | – | 0.65 [0.33, 1.15] |
| set_g_hard | humaneval | 164 | seed heads @ eps0.09 | 10.2 | 0.65 [0.46, 0.78] | – | 0.90 [0.54, 1.52] |
| set_g_hard | humaneval | 164 | start vs seed heads @ eps0.09 | 9.6 | 0.52 [0.30, 0.70] | – | 1.21 [0.75, 1.97] |
| set_g_hard | humaneval | 164 | seed heads @ eps0.03 | 9.6 | 0.60 [0.41, 0.76] | – | 1.02 [0.63, 1.60] |
| set_g_hard | humaneval | 164 | start vs seed heads @ eps0.03 | 9.5 | 0.47 [0.25, 0.65] | – | 1.35 [0.90, 2.16] |
| set_g_hard | humaneval | 164 | seed heads @ eps0.01 | 7.9 | 0.58 [0.37, 0.74] | – | 1.08 [0.69, 1.69] |
| set_g_hard | humaneval | 164 | start vs seed heads @ eps0.01 | 7.9 | 0.56 [0.32, 0.73] | – | 1.13 [0.72, 1.76] |
| set_g_hard | humaneval | 164 | seed heads @ lossless sample (same sampling seed) | 10.9 | 0.54 [0.41, 0.65] | – | 1.18 [0.89, 1.74] |
| set_g_hard | humaneval | 164 | sampling seeds, one head (lossless spec sampling) | 10.9 | 0.52 [0.39, 0.63] | – | 1.24 [0.92, 1.84] |
| set_g_hard | humaneval | 164 | sampling seeds, target alone | 12.4 | 0.61 [0.44, 0.75] | – | 1.00 [1.00, 1.00] |
| set_g_hard | mbppplus | 378 | seed heads @ greedy | 18.3 | 0.99 [0.97, 1.00] | – | 0.02 [0.00, 0.05] |
| set_g_hard | mbppplus | 378 | start vs seed heads @ greedy | 18.2 | 0.99 [0.98, 1.00] | – | 0.01 [0.00, 0.04] |
| set_g_hard | mbppplus | 378 | seed heads @ eps0.25 | 17.5 | 0.74 [0.66, 0.81] | – | 0.43 [0.31, 0.56] |
| set_g_hard | mbppplus | 378 | start vs seed heads @ eps0.25 | 17.2 | 0.67 [0.58, 0.76] | – | 0.53 [0.39, 0.70] |
| set_g_hard | mbppplus | 378 | seed heads @ eps0.09 | 17.5 | 0.63 [0.54, 0.71] | – | 0.61 [0.46, 0.79] |
| set_g_hard | mbppplus | 378 | start vs seed heads @ eps0.09 | 17.0 | 0.57 [0.47, 0.66] | – | 0.71 [0.55, 0.87] |
| set_g_hard | mbppplus | 378 | seed heads @ eps0.03 | 15.7 | 0.53 [0.44, 0.62] | – | 0.76 [0.61, 0.95] |
| set_g_hard | mbppplus | 378 | start vs seed heads @ eps0.03 | 14.8 | 0.47 [0.36, 0.57] | – | 0.86 [0.68, 1.08] |
| set_g_hard | mbppplus | 378 | seed heads @ eps0.01 | 12.9 | 0.42 [0.31, 0.52] | – | 0.95 [0.75, 1.18] |
| set_g_hard | mbppplus | 378 | start vs seed heads @ eps0.01 | 12.3 | 0.33 [0.21, 0.44] | – | 1.09 [0.89, 1.34] |
| set_g_hard | mbppplus | 378 | seed heads @ lossless sample (same sampling seed) | 14.5 | 0.47 [0.39, 0.54] | – | 0.87 [0.73, 1.02] |
| set_g_hard | mbppplus | 378 | sampling seeds, one head (lossless spec sampling) | 14.5 | 0.36 [0.28, 0.44] | – | 1.05 [0.90, 1.22] |
| set_g_hard | mbppplus | 378 | sampling seeds, target alone | 14.1 | 0.39 [0.28, 0.48] | – | 1.00 [1.00, 1.00] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ greedy | 11.8 | 0.98 [0.96, 1.00] | 0.95 [0.94, 0.97] | 0.03 [0.00, 0.06] |
| set_g_mixed4 | gsm8k_test500 | 500 | start vs seed heads @ greedy | 11.9 | 0.97 [0.93, 0.99] | 0.95 [0.93, 0.96] | 0.04 [0.01, 0.09] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ eps0.25 | 11.6 | 0.60 [0.50, 0.68] | 0.39 [0.35, 0.43] | 0.53 [0.42, 0.66] |
| set_g_mixed4 | gsm8k_test500 | 500 | start vs seed heads @ eps0.25 | 11.4 | 0.51 [0.40, 0.61] | 0.33 [0.30, 0.37] | 0.65 [0.52, 0.79] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ eps0.09 | 10.3 | 0.57 [0.46, 0.66] | 0.31 [0.27, 0.34] | 0.57 [0.45, 0.70] |
| set_g_mixed4 | gsm8k_test500 | 500 | start vs seed heads @ eps0.09 | 10.9 | 0.42 [0.30, 0.51] | 0.25 [0.22, 0.29] | 0.77 [0.64, 0.92] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ eps0.03 | 10.0 | 0.38 [0.28, 0.48] | 0.24 [0.21, 0.27] | 0.81 [0.68, 0.96] |
| set_g_mixed4 | gsm8k_test500 | 500 | start vs seed heads @ eps0.03 | 10.1 | 0.26 [0.15, 0.35] | 0.19 [0.16, 0.21] | 0.98 [0.84, 1.15] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ eps0.01 | 9.7 | 0.39 [0.28, 0.49] | 0.20 [0.17, 0.22] | 0.80 [0.66, 0.96] |
| set_g_mixed4 | gsm8k_test500 | 500 | start vs seed heads @ eps0.01 | 9.1 | 0.25 [0.14, 0.35] | 0.16 [0.14, 0.19] | 0.99 [0.85, 1.13] |
| set_g_mixed4 | gsm8k_test500 | 500 | seed heads @ lossless sample (same sampling seed) | 10.9 | 0.34 [0.28, 0.41] | 0.20 [0.18, 0.22] | 0.86 [0.77, 0.98] |
| set_g_mixed4 | gsm8k_test500 | 500 | sampling seeds, one head (lossless spec sampling) | 10.9 | 0.22 [0.15, 0.30] | 0.14 [0.12, 0.15] | 1.02 [0.92, 1.15] |
| set_g_mixed4 | gsm8k_test500 | 500 | sampling seeds, target alone | 10.1 | 0.24 [0.15, 0.34] | 0.14 [0.11, 0.16] | 1.00 [1.00, 1.00] |
| set_g_mixed4 | probe | 100 | seed heads @ greedy | 17.7 | 0.98 [0.92, 1.00] | 0.93 [0.89, 0.97] | 0.03 [0.00, 0.10] |
| set_g_mixed4 | probe | 100 | start vs seed heads @ greedy | 17.5 | 0.98 [0.92, 1.00] | 0.91 [0.86, 0.96] | 0.03 [0.00, 0.10] |
| set_g_mixed4 | probe | 100 | seed heads @ eps0.25 | 13.7 | 0.47 [0.26, 0.65] | 0.32 [0.26, 0.40] | 0.72 [0.45, 1.08] |
| set_g_mixed4 | probe | 100 | start vs seed heads @ eps0.25 | 12.8 | 0.50 [0.29, 0.67] | 0.33 [0.26, 0.41] | 0.68 [0.42, 1.00] |
| set_g_mixed4 | probe | 100 | seed heads @ eps0.09 | 12.7 | 0.61 [0.41, 0.79] | 0.29 [0.22, 0.35] | 0.52 [0.28, 0.87] |
| set_g_mixed4 | probe | 100 | start vs seed heads @ eps0.09 | 12.5 | 0.63 [0.41, 0.79] | 0.26 [0.19, 0.33] | 0.51 [0.29, 0.79] |
| set_g_mixed4 | probe | 100 | seed heads @ eps0.03 | 9.3 | 0.49 [0.24, 0.69] | 0.25 [0.19, 0.32] | 0.70 [0.44, 1.02] |
| set_g_mixed4 | probe | 100 | start vs seed heads @ eps0.03 | 10.0 | 0.65 [0.46, 0.78] | 0.27 [0.20, 0.33] | 0.48 [0.29, 0.74] |
| set_g_mixed4 | probe | 100 | seed heads @ eps0.01 | 9.3 | 0.33 [0.16, 0.49] | 0.12 [0.08, 0.17] | 0.91 [0.67, 1.22] |
| set_g_mixed4 | probe | 100 | start vs seed heads @ eps0.01 | 9.8 | 0.18 [0.00, 0.34] | 0.13 [0.09, 0.19] | 1.12 [0.90, 1.37] |
| set_g_mixed4 | probe | 100 | sampling seeds, target alone | 14.3 | 0.26 [0.14, 0.39] | 0.17 [0.12, 0.22] | 1.00 [1.00, 1.00] |
