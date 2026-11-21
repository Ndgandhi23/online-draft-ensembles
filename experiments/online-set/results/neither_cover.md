# Neither-cover positions: hard for every head? (probe, rounds 90–99)

Positions where two order-only heads pick different top-1 tokens, split by whether each head's top-3 covers the target's token y*. Means over head pairs and rounds. `All` = every probe position.

## set

| Domain | Group | Share of positions | q(y*), mean of 3 heads | q(y*), lowest head | 3rd head also misses (top-3) | start head missed (top-3) | y* in 100 most common | y* is a byte token |
|---|---|---|---|---|---|---|---|---|
| gsm8k | both cover | 0.081 | 0.280 | 0.178 | 0.050 | 0.361 | 0.775 | 0.120 |
| gsm8k | neither covers | 0.060 | 0.017 | 0.012 | 0.950 | 0.822 | 0.388 | 0.029 |
| gsm8k | only one covers | 0.016 | 0.105 | 0.052 | 0.411 | 0.529 | 0.706 | 0.132 |
| gsm8k | All | 1.000 | 0.458 | 0.418 | 0.258 | 0.400 | 0.710 | 0.048 |
| spider | both cover | 0.086 | 0.407 | 0.200 | 0.044 | 0.859 | 0.711 | 0.117 |
| spider | neither covers | 0.083 | 0.010 | 0.006 | 0.969 | 0.991 | 0.265 | 0.001 |
| spider | only one covers | 0.014 | 0.146 | 0.039 | 0.394 | 0.960 | 0.414 | 0.009 |
| spider | All | 1.000 | 0.555 | 0.498 | 0.252 | 0.854 | 0.649 | 0.049 |

## set_g_mixed4

| Domain | Group | Share of positions | q(y*), mean of 3 heads | q(y*), lowest head | 3rd head also misses (top-3) | start head missed (top-3) | y* in 100 most common | y* is a byte token |
|---|---|---|---|---|---|---|---|---|
| gsm8k | both cover | 0.038 | 0.370 | 0.260 | 0.020 | 0.063 | 0.688 | 0.033 |
| gsm8k | neither covers | 0.007 | 0.040 | 0.031 | 0.931 | 0.857 | 0.477 | 0.008 |
| gsm8k | only one covers | 0.003 | 0.135 | 0.081 | 0.403 | 0.409 | 0.683 | 0.018 |
| gsm8k | All | 1.000 | 0.782 | 0.757 | 0.050 | 0.058 | 0.712 | 0.048 |
| spider | both cover | 0.040 | 0.364 | 0.220 | 0.026 | 0.178 | 0.590 | 0.083 |
| spider | neither covers | 0.010 | 0.020 | 0.014 | 0.950 | 0.950 | 0.128 | 0.000 |
| spider | only one covers | 0.004 | 0.132 | 0.059 | 0.343 | 0.500 | 0.373 | 0.051 |
| spider | All | 1.000 | 0.801 | 0.773 | 0.052 | 0.083 | 0.703 | 0.070 |
| cnndm | both cover | 0.042 | 0.324 | 0.247 | 0.020 | 0.073 | 0.492 | 0.000 |
| cnndm | neither covers | 0.014 | 0.027 | 0.021 | 0.956 | 0.921 | 0.184 | 0.000 |
| cnndm | only one covers | 0.003 | 0.115 | 0.075 | 0.422 | 0.485 | 0.440 | 0.000 |
| cnndm | All | 1.000 | 0.679 | 0.656 | 0.100 | 0.111 | 0.402 | 0.000 |
| wmt | both cover | 0.040 | 0.306 | 0.231 | 0.024 | 0.065 | 0.441 | 0.000 |
| wmt | neither covers | 0.019 | 0.021 | 0.017 | 0.972 | 0.926 | 0.161 | 0.000 |
| wmt | only one covers | 0.004 | 0.093 | 0.060 | 0.438 | 0.457 | 0.289 | 0.000 |
| wmt | All | 1.000 | 0.639 | 0.616 | 0.132 | 0.142 | 0.422 | 0.000 |

## set_g_hard

| Domain | Group | Share of positions | q(y*), mean of 3 heads | q(y*), lowest head | 3rd head also misses (top-3) | start head missed (top-3) | y* in 100 most common | y* is a byte token |
|---|---|---|---|---|---|---|---|---|
| code | both cover | 0.038 | 0.380 | 0.276 | 0.014 | 0.032 | 0.503 | 0.043 |
| code | neither covers | 0.005 | 0.039 | 0.031 | 0.939 | 0.891 | 0.249 | 0.005 |
| code | only one covers | 0.002 | 0.135 | 0.082 | 0.402 | 0.381 | 0.362 | 0.017 |
| code | All | 1.000 | 0.783 | 0.760 | 0.040 | 0.042 | 0.535 | 0.075 |
| math | both cover | 0.039 | 0.361 | 0.262 | 0.017 | 0.073 | 0.666 | 0.023 |
| math | neither covers | 0.007 | 0.039 | 0.031 | 0.937 | 0.891 | 0.501 | 0.014 |
| math | only one covers | 0.002 | 0.125 | 0.078 | 0.390 | 0.522 | 0.613 | 0.018 |
| math | All | 1.000 | 0.759 | 0.734 | 0.051 | 0.060 | 0.711 | 0.051 |
| ende | both cover | 0.058 | 0.153 | 0.107 | 0.075 | 0.312 | 0.090 | 0.000 |
| ende | neither covers | 0.119 | 0.009 | 0.007 | 0.969 | 0.967 | 0.046 | 0.000 |
| ende | only one covers | 0.017 | 0.055 | 0.031 | 0.469 | 0.677 | 0.084 | 0.000 |
| ende | All | 1.000 | 0.261 | 0.239 | 0.456 | 0.518 | 0.177 | 0.000 |
| enzh | both cover | 0.066 | 0.162 | 0.124 | 0.070 | 0.326 | 0.397 | 0.610 |
| enzh | neither covers | 0.092 | 0.021 | 0.017 | 0.959 | 0.913 | 0.171 | 0.486 |
| enzh | only one covers | 0.018 | 0.076 | 0.052 | 0.449 | 0.612 | 0.299 | 0.670 |
| enzh | All | 1.000 | 0.266 | 0.243 | 0.404 | 0.480 | 0.330 | 0.475 |

