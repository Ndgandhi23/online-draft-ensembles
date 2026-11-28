# Sequence replay stage 1: no consistent freshness gain

One seed (31), 30 requests per stream, eight cached exact chain starts per
request. All adapted arms use T1k12 rank-8 LoRA, horizon-3 uniform TTT,
persistent AdamW lr 1e-4, and 60 optimizer steps. Each intact context is padded
to 255 positions: exactly 15,300 padded training positions and 45,900 recursive
positions per adapted arm and stream. Frozen is score-only. This is an artificial
fixed-work development diagnostic, not a throughput experiment.

| Arm | Blocked math/code/return tau | Alternating tau |
|---|---:|---:|
| Frozen | 3.220833 | 3.408333 |
| Current only | 3.216667 | 3.379167 |
| Uniform replay | 3.233333 | 3.366667 |
| Age replay (scale 8) | 3.241667 | 3.354167 |

Age minus uniform is +0.008333 blocked and -0.0125 alternating. On returning
math alone, age scores 2.9125 versus uniform 2.9375 and frozen/current 2.9625.
Age versus uniform wins/ties/loses on 3/25/2 blocked requests and 1/28/1
alternating requests. The direction fails consistency; the parent decision is
to drop expansion of this setting to 120 requests × three seeds.

Per-request starts and prefix acceptance counts are in `pilot_s31/*_*.json`;
`summary.json` contains aggregate scores and synchronized update-region times.
All start positions are identical across arms and positive. Initial adapted
scores exactly match frozen. Source/metadata hashes and IDs were frozen in
`manifest_s31.json`; final LoRA/Adam states are saved separately. Three unit tests
pass, including causal admission and padding output/loss/gradient invariance on a
causal surrogate. `padding_head_verification.json` records the additional actual
head check when present.

A posthoc exact prompt-token SHA256 audit found zero within-stream duplicate
prompts and zero exact train/dev prompt overlaps. The two streams share 25
prompts, so they are schedules over overlapping records, not independent data
replications. Semantic/near duplicates and source-conversation overlap were not
audited. Response token totals differ despite the matched padded work; this is
sequence replay, not matched loss-token sampling. Tiny n, one seed and repeated
development observations preclude confirmatory claims. No sealed evaluation,
full-tree tau, live generation, serving latency or speedup was measured.
