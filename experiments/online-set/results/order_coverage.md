# Order-only heads: which token vs which tokens covered (probe, rounds 90–99)

## set (3 heads)

| | gsm8k | spider |
|---|---|---|
| top-1 acc (per head) | 0.569 / 0.560 / 0.572 | 0.617 / 0.604 / 0.612 |
| top-3 coverage (per head) | 0.741 / 0.738 / 0.746 | 0.751 / 0.742 / 0.752 |
| top-1 disagreement | 0.157 | 0.183 |
| top-3 cover disagreement | 0.047 | 0.036 |
|   of top-1 disagreements: both top-3 cover | 0.516 | 0.468 |
|   of top-1 disagreements: neither covers | 0.385 | 0.453 |
|   of top-1 disagreements: only one covers | 0.099 | 0.079 |
| union of 3 heads' top-1 (budget 3) | 0.620 | 0.671 |
| union of 3 heads' top-3 (budget up to 9) | 0.776 | 0.774 |
| accepted-length proxy (per head) | 1.427 / 1.387 / 1.445 | 1.523 / 1.486 / 1.532 |
| per-prompt proxy: sd across heads (mean over prompts) | 0.097 | 0.194 |
| per-prompt proxy: sd across prompts | 0.444 | 0.638 |
| per-prompt proxy: share of prompts where heads differ by > 0.1 | 0.695 | 0.815 |

## set_g_mixed4 (3 heads)

| | gsm8k | spider | cnndm | wmt |
|---|---|---|---|---|
| top-1 acc (per head) | 0.837 / 0.839 / 0.839 | 0.856 / 0.856 / 0.859 | 0.754 / 0.755 / 0.754 | 0.726 / 0.729 / 0.727 |
| top-3 coverage (per head) | 0.950 / 0.950 / 0.951 | 0.949 / 0.947 / 0.948 | 0.900 / 0.900 / 0.901 | 0.868 / 0.868 / 0.868 |
| top-1 disagreement | 0.048 | 0.054 | 0.059 | 0.063 |
| top-3 cover disagreement | 0.013 | 0.013 | 0.018 | 0.018 |
|   of top-1 disagreements: both top-3 cover | 0.787 | 0.737 | 0.711 | 0.637 |
|   of top-1 disagreements: neither covers | 0.154 | 0.189 | 0.232 | 0.303 |
|   of top-1 disagreements: only one covers | 0.058 | 0.075 | 0.057 | 0.059 |
| union of 3 heads' top-1 (budget 3) | 0.864 | 0.884 | 0.782 | 0.754 |
| union of 3 heads' top-3 (budget up to 9) | 0.960 | 0.957 | 0.913 | 0.881 |
| accepted-length proxy (per head) | 2.896 / 2.909 / 2.904 | 2.314 / 2.303 / 2.344 | 2.313 / 2.318 / 2.312 | 1.989 / 2.002 / 1.989 |
| per-prompt proxy: sd across heads (mean over prompts) | 0.110 | 0.209 | 0.090 | 0.150 |
| per-prompt proxy: sd across prompts | 0.580 | 0.775 | 0.431 | 0.663 |
| per-prompt proxy: share of prompts where heads differ by > 0.1 | 0.761 | 0.800 | 0.731 | 0.649 |

## set_g_hard (3 heads)

| | code | math | ende | enzh |
|---|---|---|---|---|
| top-1 acc (per head) | 0.846 / 0.846 / 0.847 | 0.823 / 0.823 / 0.823 | 0.400 / 0.401 / 0.405 | 0.432 / 0.432 / 0.433 |
| top-3 coverage (per head) | 0.959 / 0.960 / 0.960 | 0.949 / 0.949 / 0.950 | 0.541 / 0.545 / 0.546 | 0.595 / 0.596 / 0.596 |
| top-1 disagreement | 0.045 | 0.048 | 0.194 | 0.177 |
| top-3 cover disagreement | 0.009 | 0.013 | 0.052 | 0.059 |
|   of top-1 disagreements: both top-3 cover | 0.845 | 0.806 | 0.301 | 0.377 |
|   of top-1 disagreements: neither covers | 0.112 | 0.143 | 0.611 | 0.521 |
|   of top-1 disagreements: only one covers | 0.043 | 0.051 | 0.088 | 0.102 |
| union of 3 heads' top-1 (budget 3) | 0.871 | 0.849 | 0.443 | 0.479 |
| union of 3 heads' top-3 (budget up to 9) | 0.966 | 0.959 | 0.583 | 0.640 |
| accepted-length proxy (per head) | 3.193 / 3.187 / 3.201 | 2.970 / 2.964 / 2.974 | 0.788 / 0.795 / 0.818 | 0.844 / 0.847 / 0.856 |
| per-prompt proxy: sd across heads (mean over prompts) | 0.093 | 0.079 | 0.084 | 0.074 |
| per-prompt proxy: sd across prompts | 0.512 | 0.397 | 0.402 | 0.311 |
| per-prompt proxy: share of prompts where heads differ by > 0.1 | 0.678 | 0.612 | 0.550 | 0.569 |

