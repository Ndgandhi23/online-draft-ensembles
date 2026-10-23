
## Stream A  (segments: 1:gsm -> 2:spider -> 3:mbpp -> 4:gsm -> 5:spider -> 6:mbpp)

Chosen configs: OSD-1: lr=0.0001, steps=2, margin=0.0; OSD-1+R: lr=0.0001, steps=1, margin=0.0; OSD-full: lr=1e-05, steps=1, margin=0.0; MIX-K: lr=0.0001, steps=2, margin=0.0; ORACLE-D: lr=0.0001, steps=1, margin=0.0

### Prequential coverage (%)

| arm | @1 | @2 | @4 | 1:gsm | 2:spider | 3:mbpp | 4:gsm | 5:spider | 6:mbpp | first-visit @1 | return @1 | return-first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 81.43 | 90.82 | 95.54 | 79.37 | 82.03 | 82.64 | 79.24 | 81.67 | 82.55 | 81.55 | 81.30 | -0.25 |
| OSD-1 | 82.59 | 91.72 | 96.24 | 79.53 | 83.69 | 83.60 | 79.79 | 83.89 | 83.79 | 82.53 | 82.65 | +0.12 |
| OSD-1+R | 82.33 | 91.58 | 96.10 | 79.61 | 83.25 | 83.43 | 79.60 | 83.51 | 83.39 | 82.34 | 82.32 | -0.02 |
| OSD-full | 82.39 | 91.70 | 96.26 | 79.04 | 83.71 | 83.28 | 79.46 | 84.22 | 83.39 | 82.28 | 82.50 | +0.22 |
| MIX-K | 82.59 | 91.74 | 96.22 | 79.57 | 83.75 | 83.63 | 79.61 | 83.92 | 83.78 | 82.57 | 82.61 | +0.03 |
| ORACLE-D | 82.56 | 91.72 | 96.20 | 79.59 | 83.61 | 83.64 | 79.72 | 83.92 | 83.66 | 82.53 | 82.59 | +0.06 |

Forgetting vs B0 on return segments, per domain (return seg @1 minus B0 on same seg, points); and return minus first visit of same domain:

| arm | gsm (seg 4) vs B0 | spider (seg 5) vs B0 | mbpp (seg 6) vs B0 | gsm return-first | spider return-first | mbpp return-first |
|---|---|---|---|---|---|---|
| B0 | +0.00 | +0.00 | +0.00 | -0.13 | -0.37 | -0.09 |
| OSD-1 | +0.55 | +2.22 | +1.24 | +0.27 | +0.20 | +0.19 |
| OSD-1+R | +0.36 | +1.84 | +0.84 | -0.01 | +0.25 | -0.04 |
| OSD-full | +0.22 | +2.55 | +0.83 | +0.42 | +0.51 | +0.11 |
| MIX-K | +0.37 | +2.25 | +1.23 | +0.04 | +0.17 | +0.16 |
| ORACLE-D | +0.48 | +2.26 | +1.11 | +0.13 | +0.32 | +0.02 |

### Recovery (prompts after switch until rolling@1 (20) >= 95% of segment-final level; seg 1 = from stream start)

| arm | 1:gsm | 2:spider | 3:mbpp | 4:gsm | 5:spider | 6:mbpp |
|---|---|---|---|---|---|---|
| B0 | 3 | 1 | 2 | 2 | 2 | 1 |
| OSD-1 | 3 | 1 | 2 | 2 | 2 | 1 |
| OSD-1+R | 3 | 1 | 2 | 2 | 3 | 1 |
| OSD-full | 3 | 1 | 2 | 2 | 1 | 1 |
| MIX-K | 3 | 1 | 2 | 2 | 3 | 1 |
| ORACLE-D | 3 | 1 | 2 | 2 | 2 | 1 |

### Hypotheses (paired bootstrap over prompts, 2000 resamples, 95% CI, coverage@1 points)

- H1 OSD-1 - B0 over stream: +1.16 [+1.05, +1.27]; rule >= +1.5 (and CI excludes 0): **FAIL** (CI lower bound >= 1.5: False)
- H2 MIX-K - OSD-1+R, return segments: +0.29 [+0.15, +0.42]; first-visit: +0.23 [+0.12, +0.34]; rule return >= +1 (CI excludes 0) and first-visit >= -0.5 (point): **FAIL** (first-visit CI lower >= -0.5: True)
- H3 domain-adapter MI: 0.443 bits (max 1.58); rule >= 0.5: **FAIL**; adapters spawned 4
- H4 MIX-K - ORACLE-D over stream: +0.03 [-0.05, +0.10]; rule within 0.5 (point |d|<=0.5): **PASS** (MIX-K above ORACLE counts as within)
  (aside: MIX-K - OSD-1 over stream: +0.00; OSD-1+R - OSD-1: -0.26)

Contingency (rows true domain, cols adapter id 1.. as routed per prompt):

| domain | ad1 | ad2 | ad3 | ad4 |
|---|---|---|---|---|
| gsm | 8 | 183 | 105 | 4 |
| spider | 0 | 0 | 300 | 0 |
| mbpp | 0 | 0 | 300 | 0 |

Adapter id by segment (counts per id, segments in order):
  seg 1:gsm: ad1=8, ad2=35, ad3=105, ad4=2
  seg 2:spider: ad3=150
  seg 3:mbpp: ad3=150
  seg 4:gsm: ad2=148, ad4=2
  seg 5:spider: ad3=150
  seg 6:mbpp: ad3=150

### Cost

Dense FFN fwd = 270.5 MFLOP/token; LoRA(r=16 on gate/up/down) = 0.725 M params, 1.45 MFLOP/token unmerged = 0.54% of dense FFN (0% if merged into the weights at serving). Mean positions/prompt 155.
Online backward FLOPs per verified token = steps x batch-multiplier x 2 x forward of trained parts (spec approximation; excludes dgrad through frozen base and the lm_head CE).

| arm | extra params | added serving FLOPs/token vs dense FFN (unmerged / merged) | online bwd MFLOP per verified token | notes |
|---|---|---|---|---|
| B0 | 0.00 M | 0.00% / 0% | 0.0 |  |
| OSD-1 | 0.72 M | 0.54% / 0% | 5.8 |  |
| OSD-1+R | 0.72 M | 0.54% / 0% | 5.8 | batch = prompt + equal replay |
| OSD-full | 0.00 M | 0.00% / 0% | 541.1 | full FFN updated (135M params trained) |
| MIX-K | 2.90 M | 0.54% / 0% | 5.8 | plus routing: 40 FFN fwd per prompt on first 8 positions = 25.8% of dense FFN per token (merged weights) |
| ORACLE-D | 2.17 M | 0.54% / 0% | 2.9 |  |

Wall time per arm (s): B0 3, OSD-1 16, OSD-1+R 14, OSD-full 29, MIX-K 32, ORACLE-D 11

## Stream B  (segments: 1:spider -> 2:mbpp -> 3:gsm -> 4:spider -> 5:mbpp -> 6:gsm)

Chosen configs: OSD-1: lr=0.0001, steps=2, margin=0.0; OSD-1+R: lr=0.0001, steps=1, margin=0.0; OSD-full: lr=1e-05, steps=1, margin=0.0; MIX-K: lr=0.0001, steps=2, margin=0.0; ORACLE-D: lr=0.0001, steps=1, margin=0.0

### Prequential coverage (%)

| arm | @1 | @2 | @4 | 1:spider | 2:mbpp | 3:gsm | 4:spider | 5:mbpp | 6:gsm | first-visit @1 | return @1 | return-first |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 81.43 | 90.82 | 95.54 | 82.03 | 82.64 | 79.37 | 81.67 | 82.55 | 79.24 | 81.55 | 81.30 | -0.25 |
| OSD-1 | 82.63 | 91.76 | 96.24 | 83.87 | 83.68 | 79.53 | 83.83 | 83.78 | 79.85 | 82.62 | 82.64 | +0.02 |
| OSD-1+R | 82.46 | 91.52 | 96.13 | 83.71 | 83.47 | 79.39 | 84.00 | 83.39 | 79.62 | 82.45 | 82.48 | +0.03 |
| OSD-full | 82.45 | 91.72 | 96.26 | 83.76 | 83.28 | 79.21 | 84.28 | 83.47 | 79.51 | 82.34 | 82.57 | +0.23 |
| MIX-K | 82.64 | 91.77 | 96.27 | 83.92 | 83.71 | 79.49 | 83.84 | 83.74 | 79.89 | 82.64 | 82.65 | +0.01 |
| ORACLE-D | 82.57 | 91.70 | 96.20 | 83.67 | 83.62 | 79.51 | 83.92 | 83.72 | 79.74 | 82.53 | 82.62 | +0.09 |

Forgetting vs B0 on return segments, per domain (return seg @1 minus B0 on same seg, points); and return minus first visit of same domain:

| arm | spider (seg 4) vs B0 | mbpp (seg 5) vs B0 | gsm (seg 6) vs B0 | spider return-first | mbpp return-first | gsm return-first |
|---|---|---|---|---|---|---|
| B0 | +0.00 | +0.00 | +0.00 | -0.37 | -0.09 | -0.13 |
| OSD-1 | +2.16 | +1.23 | +0.61 | -0.04 | +0.09 | +0.32 |
| OSD-1+R | +2.33 | +0.84 | +0.38 | +0.29 | -0.08 | +0.23 |
| OSD-full | +2.61 | +0.92 | +0.27 | +0.52 | +0.19 | +0.30 |
| MIX-K | +2.18 | +1.19 | +0.65 | -0.07 | +0.04 | +0.40 |
| ORACLE-D | +2.25 | +1.17 | +0.50 | +0.25 | +0.10 | +0.23 |

### Recovery (prompts after switch until rolling@1 (20) >= 95% of segment-final level; seg 1 = from stream start)

| arm | 1:spider | 2:mbpp | 3:gsm | 4:spider | 5:mbpp | 6:gsm |
|---|---|---|---|---|---|---|
| B0 | 1 | 2 | 3 | 2 | 1 | 2 |
| OSD-1 | 1 | 2 | 3 | 5 | 1 | 2 |
| OSD-1+R | 1 | 2 | 3 | 3 | 1 | 2 |
| OSD-full | 1 | 3 | 3 | 1 | 1 | 5 |
| MIX-K | 1 | 2 | 3 | 2 | 1 | 2 |
| ORACLE-D | 1 | 2 | 3 | 2 | 1 | 2 |

### Hypotheses (paired bootstrap over prompts, 2000 resamples, 95% CI, coverage@1 points)

- H1 OSD-1 - B0 over stream: +1.21 [+1.09, +1.32]; rule >= +1.5 (and CI excludes 0): **FAIL** (CI lower bound >= 1.5: False)
- H2 MIX-K - OSD-1+R, return segments: +0.17 [+0.03, +0.32]; first-visit: +0.19 [+0.08, +0.29]; rule return >= +1 (CI excludes 0) and first-visit >= -0.5 (point): **FAIL** (first-visit CI lower >= -0.5: True)
- H3 domain-adapter MI: 1.116 bits (max 1.58); rule >= 0.5: **PASS**; adapters spawned 4
- H4 MIX-K - ORACLE-D over stream: +0.07 [-0.00, +0.14]; rule within 0.5 (point |d|<=0.5): **PASS** (MIX-K above ORACLE counts as within)
  (aside: MIX-K - OSD-1 over stream: +0.01; OSD-1+R - OSD-1: -0.17)

Contingency (rows true domain, cols adapter id 1.. as routed per prompt):

| domain | ad1 | ad2 | ad3 | ad4 |
|---|---|---|---|---|
| gsm | 0 | 3 | 1 | 296 |
| spider | 150 | 0 | 150 | 0 |
| mbpp | 300 | 0 | 0 | 0 |

Adapter id by segment (counts per id, segments in order):
  seg 1:spider: ad1=150
  seg 2:mbpp: ad1=150
  seg 3:gsm: ad2=3, ad3=1, ad4=146
  seg 4:spider: ad3=150
  seg 5:mbpp: ad1=150
  seg 6:gsm: ad4=150

Wall time per arm (s): B0 3, OSD-1 16, OSD-1+R 14, OSD-full 29, MIX-K 30, ORACLE-D 11