# Per-prompt speed gap between order heads vs where only one covers

Pearson r over prompts × head pairs between the accepted-length gap (real decoding) and the per-prompt edge in top-1 / top-3 coverage on the replayed probe text.

| Run | Domain | Prompts | r, top-1 edge | r, top-3 edge | r, top-1 edge (same-text prompts) |
|---|---|---|---|---|---|
| set | gsm8k | 200 | 0.24 | 0.16 | 0.22 |
| set | spider | 200 | 0.27 | 0.21 | 0.27 |
| set | all | 400 | 0.26 | 0.20 | 0.26 |
| set_g_mixed4 | gsm8k | 100 | 0.33 | 0.28 | 0.27 |
| set_g_mixed4 | spider | 100 | 0.07 | 0.09 | 0.11 |
| set_g_mixed4 | cnndm | 100 | 0.02 | 0.19 | 0.04 |
| set_g_mixed4 | wmt | 100 | 0.13 | 0.12 | 0.07 |
| set_g_mixed4 | all | 400 | 0.11 | 0.13 | 0.11 |
| set_g_hard | code | 100 | 0.06 | 0.07 | 0.22 |
| set_g_hard | math | 100 | 0.27 | 0.07 | 0.32 |
| set_g_hard | ende | 100 | 0.27 | 0.36 | 0.27 |
| set_g_hard | enzh | 100 | 0.11 | 0.27 | 0.18 |
| set_g_hard | all | 400 | 0.14 | 0.17 | 0.20 |
