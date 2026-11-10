# Adaptation locality, stage 1

Locked before run, 2026-11-10. Hypothesis: scarce online feedback adapts more
stably or cheaply when LoRA is restricted to part of the draft. The preceding
recency study failed consistency and will not be expanded.

Use T1k12, horizon-3 uniform recursive-feature TTT, rank-8 LoRA, two full-current
sequence optimizer steps after each scored request, no replay/noise. AdamW
betas .9/.95, zero weight decay, clip .5. Persistent optimizer state is held
constant across locality arms, by parent decision; no optimizer-reset factor.
Sweep lr 1e-4 and 3e-4 for all8 (fc,q,k,v,o,gate,up,down), fc-only,
FFN-only (gate/up/down), and attention-only (q/k/v/o), plus frozen score-only.
Inactive adapters are removed, so their zero matmuls do not inflate training cost.
The base stays frozen; selected adapters start at exactly the same zero-update
checkpoint. Different subsets have different trainable counts: no parameter
matching claim. Any winning subset needs a parameter-matched rank extension.

Seed31, 60 requests each math/code/return (20/20/20) and alternating math/code,
exact cached train11 sequences up to256 tokens. Freeze manifest IDs, source/meta
and exact prompt-token hashes, commands, seed, fixed dev IDs. Exact train/dev
prompt hashes are disjoint and within-stream duplicate prompts excluded;
semantic/conversation duplicates are not audited. Two streams overlap records
and are schedule contrasts, not independent samples.

Score each request BEFORE both updates using exact cached E6 greedy chain depth6,
at up to16 deterministic evenly spaced starts with per-start acceptance arrays.
Starts must be positive/identical across arms; initial metrics match frozen.
Secondary top1 and four-math/four-code final dev diagnostics are exploratory.
No sealed evaluation, full tree tau, live generation or serving speed claim.

Decision target from parent: >=.03 prequential tau over all8 at the same lr in
both streams, or equal tau with lower measured update cost. Report all groups
and lrs; no choosing a group separately for each stream. Training-region times
are synchronized, exclude batching/scoring/loading, include forward/backward/
clipping/Adam. Report total and median after first10 updates (warmup), parameters,
real context/response tokens and update counts. All arms see the same unpadded
contexts, request IDs, two steps and lr. Step costs differ by group as intended.
Stage1 ceiling20min, not target. Parent chooses continuation; no automatic scale.

Command:
```
CUDA_VISIBLE_DEVICES=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/locality_study.py --manifest experiments/online-training/locality_study/manifest_s31.json --output experiments/online-training/locality_study/pilot_s31
```
