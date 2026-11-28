# Fixed padded-work sequence replay pilot

Locked before GPU execution, 2026-11-10. Hypothesis: freshness weighting helps
adaptation under shifts only when replay context compute is controlled. Stage 1
is exploratory: one seed, 30 requests, two streams. Parent decides whether a
120-request, three-seed follow-up is warranted; no automatic scaling.

Use T1k12 frozen trunk with rank-8 LoRA, persistent AdamW lr 1e-4, betas .9/.95,
zero decay, clip .5. Uniform recursive-feature TTT horizon 3, no input noise.
Every adapted arm performs exactly two optimizer steps per served request. Each
step forwards one intact cached sequence with up to 256 original tokens, padded
on the future/right to exactly 255 input positions; all model and LM projections
therefore have the same padded dimensions. Valid and response masks exclude
padding. This artificial-work envelope isolates replay policy and is not a
wall-time efficiency proposal. Full original causal contexts are preserved.

Arms: frozen, current-only (repeat current twice), uniform replay (one current,
one past), age replay (one current, one age-weighted past). First request falls
back to current twice. Replay REPLACES a current exposure. Past choice is an
equal mixture of recent FIFO (16 sequences) and uniform Algorithm-R reservoir
(64 sequences); age policy exponentially weights age with scale 8 requests in
both pools. Sequence draws use replacement across requests; log selected IDs,
ages and per-request distinct exposures. Response counts and valid lengths can
differ, but padded projections, unroll depth and optimizer-step counts match.

Stream schedules: math/code/returning math (10/10/10 disjoint records), and
alternating math/code (15 each); cached exact train11 pools, length <=256.
Manifest freezes IDs, seed, parameters, source SHA256 and metadata SHA256 before
execution. Four math + four code dev records provide final exploratory diagnostic
scores. No sealed test split, downloads, live teacher inference or remote jobs.

Each request is scored BEFORE either update, then current/past training occurs,
then current record is admitted to replay. Primary outcome is cached exact
greedy chain tau at depth 6 from the existing E6 simulator, averaged over up to
eight deterministic evenly spaced verifiable starts per request. All arms use
identical starts. Log every start and accepted-prefix count. Secondary outcome
is top-1 agreement at those starts. These are bounded cached chain diagnostics,
not a full tree tau or live throughput measurement. Report per-request and mean
paired differences versus frozen/current/uniform, especially returning math;
30 requests and eight starts are noisy and support no confirmatory claim.

Log padded and real context tokens, response tokens, horizon-multiplied padded
tokens, approximate dense-matmul FLOPs, finite losses/gradient norms, synchronized
update-region time. Save final LoRA and persistent optimizer state. Test causal
admission and sequence capacity, plus right-padding output/loss/gradient
invariance on a causal surrogate. Verify frozen and adapted initial simulator
scores match exactly, and every request has positive nstarts.

Stage-1 command (outside sandbox, idle GPU 1):

```
CUDA_VISIBLE_DEVICES=1 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/replay_study.py --manifest experiments/online-training/replay_study/manifest_s31.json --output experiments/online-training/replay_study/pilot_s31
```
