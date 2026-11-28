# E4a combiner report
Candidate pool per position: union of top-64, reduced to top-24 by mean prob for scoring (train and test). Costs K=3x draft compute.

## Set: views  (V_final_s0, V24_s0, V16_s0)
train rows 697896, positives 28914, val pool(top-24) coverage {'val_gsm': 0.9919761414471349, 'val_spider': 0.9965324086423046}
standardized coefficients: logp_0=+6.07, logp_1=+1.28, logp_2=+0.18, rank_0=-0.02, rank_1=+0.61, rank_2=+0.28, ent64_0=-0.68, ent64_1=-0.23, ent64_2=+0.01, logp_x_ent_0=-1.34, logp_x_ent_1=-0.40, logp_x_ent_2=-0.07, log_max_p=-0.16, log_mean_p=+2.05

coverage@N (%)
```
set      method           @1     @2     @4
gsm_test V_final       83.34  92.17  96.57
gsm_test roundrobin    83.34  90.90  95.82
gsm_test B3            82.11  90.97  95.58
gsm_test combiner      83.62  92.42  96.68
gsm_test oracle        88.74  94.82  97.67
gsm_test V_fused       83.51  92.22  96.58
spider   V_final       87.71  95.05  97.91
spider   roundrobin    87.71  94.03  97.22
spider   B3            86.52  94.12  97.13
spider   combiner      87.86  95.07  97.84
spider   oracle        91.96  96.52  98.39
spider   V_fused       87.82  95.07  97.94
mbpp     V_final       81.48  91.25  96.03
mbpp     roundrobin    81.48  87.45  93.79
mbpp     B3            75.54  87.42  93.77
mbpp     combiner      80.67  90.95  95.64
mbpp     oracle        85.29  93.19  96.79
mbpp     V_fused       81.52  91.17  95.99
```

gap recovered @2 = (combiner - V_final)/(oracle - V_final)
```
gsm_test     9.4%   (V_final 92.17, comb 92.42, oracle 94.82)
spider       1.3%   (V_final 95.05, comb 95.07, oracle 96.52)
mbpp       -15.6%   (V_final 91.25, comb 90.95, oracle 93.19)
```

paired bootstrap over prompts, pts [95% CI]
```
gsm_test  comb-Vfinal@2      +0.25 [+0.11,+0.40]
gsm_test  comb-B3@2          +1.45 [+1.26,+1.63]
gsm_test  comb-Vfinal@4      +0.11 [+0.03,+0.20]
gsm_test  comb-B3@4          +1.09 [+0.95,+1.25]
spider    comb-Vfinal@2      +0.02 [-0.09,+0.13]
spider    comb-B3@2          +0.95 [+0.80,+1.09]
spider    comb-Vfinal@4      -0.06 [-0.13,+0.01]
spider    comb-B3@4          +0.72 [+0.61,+0.82]
mbpp      comb-Vfinal@2      -0.30 [-0.42,-0.19]
mbpp      comb-B3@2          +3.53 [+3.35,+3.71]
mbpp      comb-Vfinal@4      -0.39 [-0.48,-0.30]
mbpp      comb-B3@4          +1.88 [+1.73,+2.02]
```

Verdict (views): 0/3 test sets recover >=30% at N=2 -> **FAIL**

## Set: seeds  (V_final_s0, V_final_s1, V_final_s2)
train rows 697896, positives 28996, val pool(top-24) coverage {'val_gsm': 0.9961655897180999, 'val_spider': 0.998066150973593}
standardized coefficients: logp_0=+1.81, logp_1=+1.99, logp_2=+1.91, rank_0=-0.32, rank_1=-0.26, rank_2=-0.16, ent64_0=-0.33, ent64_1=-0.31, ent64_2=-0.35, logp_x_ent_0=-0.61, logp_x_ent_1=-0.45, logp_x_ent_2=-0.67, log_max_p=+0.71, log_mean_p=+1.82

coverage@N (%)
```
set      method           @1     @2     @4
gsm_test V_final       83.34  92.17  96.57
gsm_test roundrobin    83.34  92.26  96.73
gsm_test B3            83.62  92.37  96.71
gsm_test combiner      83.66  92.40  96.71
gsm_test oracle        85.86  93.54  97.29
spider   V_final       87.71  95.05  97.91
spider   roundrobin    87.71  95.04  97.95
spider   B3            87.98  95.08  97.91
spider   combiner      87.96  95.09  97.92
spider   oracle        90.20  95.90  98.21
mbpp     V_final       81.48  91.25  96.03
mbpp     roundrobin    81.48  91.26  96.10
mbpp     B3            81.74  91.37  96.09
mbpp     combiner      81.71  91.37  96.09
mbpp     oracle        83.64  92.36  96.54
```

gap recovered @2 = (combiner - V_final)/(oracle - V_final)
```
gsm_test    16.9%   (V_final 92.17, comb 92.40, oracle 93.54)
spider       4.6%   (V_final 95.05, comb 95.09, oracle 95.90)
mbpp        10.6%   (V_final 91.25, comb 91.37, oracle 92.36)
```

paired bootstrap over prompts, pts [95% CI]
```
gsm_test  comb-Vfinal@2      +0.23 [+0.13,+0.34]
gsm_test  comb-B3@2          +0.03 [-0.01,+0.07]
gsm_test  comb-Vfinal@4      +0.14 [+0.07,+0.22]
gsm_test  comb-B3@4          -0.00 [-0.04,+0.03]
spider    comb-Vfinal@2      +0.04 [-0.05,+0.12]
spider    comb-B3@2          +0.01 [-0.02,+0.04]
spider    comb-Vfinal@4      +0.01 [-0.04,+0.07]
spider    comb-B3@4          +0.01 [-0.02,+0.03]
mbpp      comb-Vfinal@2      +0.12 [+0.05,+0.18]
mbpp      comb-B3@2          -0.00 [-0.03,+0.02]
mbpp      comb-Vfinal@4      +0.06 [+0.01,+0.10]
mbpp      comb-B3@4          +0.00 [-0.02,+0.02]
```

Verdict (seeds): 0/3 test sets recover >=30% at N=2 -> **FAIL**
