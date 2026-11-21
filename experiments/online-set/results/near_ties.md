# Near-ties at top-1 disagreements between order-only heads (probe, final heads)

Margin = a head's p(top-1) − p(top-2). Swap = the other head's top-1 is this head's top-2. Near-tie = margin < 0.1. Means over head pairs and both heads of each pair.

## set

| Domain | Group | Share of positions | Mean margin | Median margin | Near-tie (< 0.1) | Swap |
|---|---|---|---|---|---|---|
| gsm8k | both cover | 0.085 | 0.168 | 0.100 | 0.502 | 0.755 |
| gsm8k | neither covers | 0.059 | 0.099 | 0.048 | 0.694 | 0.625 |
| gsm8k | only one covers | 0.016 | 0.106 | 0.057 | 0.667 | 0.473 |
| gsm8k | All | 1.000 | 0.500 | 0.458 | 0.214 | — |
| spider | both cover | 0.093 | 0.344 | 0.281 | 0.252 | 0.792 |
| spider | neither covers | 0.073 | 0.167 | 0.085 | 0.551 | 0.509 |
| spider | only one covers | 0.017 | 0.180 | 0.102 | 0.524 | 0.306 |
| spider | All | 1.000 | 0.629 | 0.759 | 0.129 | — |

## set_g_mixed4

| Domain | Group | Share of positions | Mean margin | Median margin | Near-tie (< 0.1) | Swap |
|---|---|---|---|---|---|---|
| gsm8k | both cover | 0.041 | 0.182 | 0.122 | 0.429 | 0.868 |
| gsm8k | neither covers | 0.008 | 0.092 | 0.056 | 0.681 | 0.731 |
| gsm8k | only one covers | 0.003 | 0.105 | 0.061 | 0.659 | 0.629 |
| gsm8k | All | 1.000 | 0.782 | 0.966 | 0.054 | — |
| spider | both cover | 0.039 | 0.205 | 0.145 | 0.376 | 0.840 |
| spider | neither covers | 0.009 | 0.092 | 0.060 | 0.701 | 0.668 |
| spider | only one covers | 0.003 | 0.078 | 0.047 | 0.737 | 0.516 |
| spider | All | 1.000 | 0.795 | 0.973 | 0.054 | — |
| cnndm | both cover | 0.038 | 0.122 | 0.073 | 0.579 | 0.880 |
| cnndm | neither covers | 0.013 | 0.066 | 0.042 | 0.781 | 0.762 |
| cnndm | only one covers | 0.003 | 0.071 | 0.032 | 0.764 | 0.580 |
| cnndm | All | 1.000 | 0.690 | 0.870 | 0.092 | — |
| wmt | both cover | 0.040 | 0.127 | 0.080 | 0.566 | 0.872 |
| wmt | neither covers | 0.017 | 0.059 | 0.032 | 0.791 | 0.751 |
| wmt | only one covers | 0.003 | 0.061 | 0.029 | 0.770 | 0.659 |
| wmt | All | 1.000 | 0.660 | 0.814 | 0.108 | — |

## set_g_hard

| Domain | Group | Share of positions | Mean margin | Median margin | Near-tie (< 0.1) | Swap |
|---|---|---|---|---|---|---|
| code | both cover | 0.039 | 0.181 | 0.117 | 0.447 | 0.899 |
| code | neither covers | 0.005 | 0.089 | 0.048 | 0.722 | 0.782 |
| code | only one covers | 0.002 | 0.122 | 0.068 | 0.646 | 0.545 |
| code | All | 1.000 | 0.769 | 0.959 | 0.057 | — |
| math | both cover | 0.039 | 0.170 | 0.114 | 0.460 | 0.879 |
| math | neither covers | 0.007 | 0.089 | 0.051 | 0.721 | 0.785 |
| math | only one covers | 0.002 | 0.116 | 0.070 | 0.603 | 0.639 |
| math | All | 1.000 | 0.759 | 0.948 | 0.061 | — |
| ende | both cover | 0.056 | 0.069 | 0.037 | 0.791 | 0.751 |
| ende | neither covers | 0.111 | 0.032 | 0.016 | 0.932 | 0.577 |
| ende | only one covers | 0.018 | 0.038 | 0.021 | 0.920 | 0.440 |
| ende | All | 1.000 | 0.302 | 0.124 | 0.456 | — |
| enzh | both cover | 0.062 | 0.050 | 0.030 | 0.868 | 0.767 |
| enzh | neither covers | 0.083 | 0.028 | 0.018 | 0.962 | 0.668 |
| enzh | only one covers | 0.019 | 0.031 | 0.018 | 0.945 | 0.447 |
| enzh | All | 1.000 | 0.274 | 0.125 | 0.449 | — |

