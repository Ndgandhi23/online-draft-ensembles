# Hard-domain diagnosis (round 99; gentle = labeled_g_hard:-1, aggressive = single_v2_hard)

## code (22088 positions; top-3 untrained 0.958, gentle 0.959, aggressive 0.938)

### by target token type

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| byte: lead | 0.075 | 0.996 | 0.997 | 0.998 | 0.916 | 0.395 |
| digit/punct | 0.291 | 0.976 | 0.977 | 0.965 | 0.844 | 0.319 |
| word piece | 0.155 | 0.956 | 0.952 | 0.923 | 0.789 | 0.340 |
| word start | 0.479 | 0.942 | 0.945 | 0.917 | 0.724 | 0.281 |

### by position in the response

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| 0–7 | 0.036 | 0.963 | 0.970 | 0.959 | 0.756 | 0.297 |
| 8–31 | 0.106 | 0.971 | 0.974 | 0.948 | 0.811 | 0.301 |
| 32–127 | 0.387 | 0.954 | 0.956 | 0.934 | 0.783 | 0.249 |
| 128+ | 0.472 | 0.958 | 0.958 | 0.937 | 0.779 | 0.363 |

### by copyability and context

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| lookup's guess is right | 0.310 | 0.993 | 0.993 | 0.983 | 0.919 | 1.000 |
| lookup guesses, wrong | 0.395 | 0.939 | 0.941 | 0.916 | 0.707 | 0.000 |
| lookup has nothing | 0.295 | 0.947 | 0.948 | 0.920 | 0.744 | 0.000 |
| last context token is a byte | 0.075 | 0.970 | 0.967 | 0.962 | 0.798 | 0.276 |
| last context token is not a byte | 0.925 | 0.957 | 0.959 | 0.936 | 0.782 | 0.312 |

Most frequent targets the gentle head misses: `▁` (18), `▁the` (9), `▁in` (9), `.` (9), `,` (9), `▁of` (8), `▁more` (8), `▁for` (8), `▁`` (8), `▁as` (7), `3` (7), `▁create` (6)

## math (30884 positions; top-3 untrained 0.940, gentle 0.950, aggressive 0.942)

### by target token type

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| byte: lead | 0.051 | 0.986 | 0.986 | 0.983 | 0.874 | 0.464 |
| digit/punct | 0.461 | 0.940 | 0.951 | 0.949 | 0.770 | 0.575 |
| word piece | 0.140 | 0.951 | 0.956 | 0.936 | 0.802 | 0.574 |
| word start | 0.347 | 0.929 | 0.940 | 0.930 | 0.716 | 0.422 |

### by position in the response

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| 0–7 | 0.026 | 0.940 | 0.961 | 0.961 | 0.760 | 0.409 |
| 8–31 | 0.077 | 0.921 | 0.939 | 0.927 | 0.711 | 0.369 |
| 32–127 | 0.290 | 0.928 | 0.937 | 0.931 | 0.726 | 0.411 |
| 128+ | 0.607 | 0.948 | 0.957 | 0.949 | 0.784 | 0.589 |

### by copyability and context

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| lookup's guess is right | 0.516 | 0.982 | 0.987 | 0.981 | 0.889 | 1.000 |
| lookup guesses, wrong | 0.342 | 0.891 | 0.905 | 0.895 | 0.608 | 0.000 |
| lookup has nothing | 0.143 | 0.905 | 0.923 | 0.918 | 0.668 | 0.000 |
| last context token is a byte | 0.051 | 0.940 | 0.952 | 0.932 | 0.718 | 0.400 |
| last context token is not a byte | 0.949 | 0.940 | 0.950 | 0.943 | 0.763 | 0.522 |

Most frequent targets the gentle head misses: `2` (45), `▁=` (40), `▁$` (39), `4` (36), `5` (29), `0` (28), `6` (27), `3` (27), `▁\` (23), `\` (23), `$` (23), `<0x0A>` (22)

## ende (3966 positions; top-3 untrained 0.482, gentle 0.537, aggressive 0.560)

### by target token type

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| digit/punct | 0.108 | 0.810 | 0.871 | 0.892 | 0.596 | 0.239 |
| non-ASCII piece | 0.054 | 0.435 | 0.463 | 0.546 | 0.129 | 0.000 |
| word piece | 0.413 | 0.494 | 0.548 | 0.587 | 0.297 | 0.078 |
| word start | 0.425 | 0.392 | 0.452 | 0.450 | 0.157 | 0.042 |

### by position in the response

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| 0–7 | 0.202 | 0.430 | 0.519 | 0.547 | 0.210 | 0.064 |
| 8–31 | 0.495 | 0.469 | 0.522 | 0.559 | 0.255 | 0.067 |
| 32–127 | 0.303 | 0.537 | 0.575 | 0.569 | 0.304 | 0.098 |

### by copyability and context

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| lookup's guess is right | 0.076 | 0.910 | 0.920 | 0.847 | 0.732 | 1.000 |
| lookup guesses, wrong | 0.160 | 0.574 | 0.637 | 0.626 | 0.347 | 0.000 |
| lookup has nothing | 0.764 | 0.420 | 0.479 | 0.517 | 0.196 | 0.000 |
| last context token is not a byte | 1.000 | 0.482 | 0.537 | 0.560 | 0.261 | 0.076 |

Most frequent targets the gentle head misses: `▁von` (16), `▁die` (16), `▁in` (14), `▁das` (14), `ah` (14), `▁den` (13), `rer` (13), `.` (13), `▁zu` (12), `,` (12), `▁auf` (11), `z` (11)

## enzh (7364 positions; top-3 untrained 0.520, gentle 0.598, aggressive 0.644)

### by target token type

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| byte: continuation | 0.316 | 0.516 | 0.636 | 0.736 | 0.291 | 0.205 |
| byte: lead | 0.159 | 0.629 | 0.689 | 0.629 | 0.181 | 0.145 |
| digit/punct | 0.073 | 0.747 | 0.801 | 0.799 | 0.517 | 0.173 |
| non-ASCII piece | 0.403 | 0.399 | 0.465 | 0.531 | 0.180 | 0.062 |
| word piece | 0.044 | 0.869 | 0.866 | 0.829 | 0.767 | 0.162 |
| word start | 0.005 | 0.692 | 0.641 | 0.590 | 0.280 | 0.359 |

### by position in the response

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| 0–7 | 0.109 | 0.492 | 0.606 | 0.651 | 0.247 | 0.062 |
| 8–31 | 0.321 | 0.465 | 0.549 | 0.615 | 0.207 | 0.035 |
| 32–127 | 0.540 | 0.540 | 0.609 | 0.652 | 0.284 | 0.178 |
| 128+ | 0.030 | 0.845 | 0.877 | 0.805 | 0.641 | 0.682 |

### by copyability and context

| group | share | untrained top-3 | gentle top-3 | aggressive top-3 | gentle q(y) | lookup copyable |
|---|---|---|---|---|---|---|
| lookup's guess is right | 0.135 | 0.837 | 0.850 | 0.799 | 0.548 | 1.000 |
| lookup guesses, wrong | 0.204 | 0.489 | 0.570 | 0.620 | 0.221 | 0.000 |
| lookup has nothing | 0.662 | 0.465 | 0.555 | 0.620 | 0.222 | 0.000 |
| last context token is a byte | 0.475 | 0.490 | 0.585 | 0.674 | 0.250 | 0.187 |
| last context token is not a byte | 0.525 | 0.546 | 0.609 | 0.617 | 0.280 | 0.087 |

Most frequent targets the gentle head misses: `<0xE5>` (78), `<0xE8>` (77), `<0xE6>` (63), `<0xE9>` (62), `<0xE4>` (45), `<0xE7>` (38), `<0x9B>` (34), `的` (31), `在` (30), `务` (30), `<0xB0>` (28), `<0xBC>` (26)

