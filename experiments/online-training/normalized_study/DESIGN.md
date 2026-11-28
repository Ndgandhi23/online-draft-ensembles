# Normalized learning-rate budget mechanism screen

Parent-approved, locked before run,2026-11-10. The preceding fixed-rate dose
curve found high-rate four-step regression. Question: is this primarily large
cumulative optimization movement, or repeated-data effects? No controller or
trust-region method is claimed or implemented.

Copy exact seed0 sixty-request math/code/return and math/SQL/return manifests
from budget_study/manifest_s0.json, including original<=512contexts,sharedmathIDs,
fixed32chain starts,prompt/meta hashes anddev records. Freeze newsourcehashes and
parent-manifest hash. Rerun all controls because source changes; no raw values
are silently reused as same-run controls.

T1k12 all8 rank8 LoRA,horizon3,current-only B1,persistentAdamW betas.9/.95,wd0,
clip.5. Nominal cumulative learning-rate budgets eta3e-4 and6e-4 per request;
k=1,2,4 updates with per-step lr=eta/k. Frozen score-only once per schedule.
All scored BEFORE updates,full contexts preserved,no noise,replay orreset.
This matches nominal learning-rate sums,not actual movement,compute or physical
energy. Repeated Adam steps also change momentum timescales in request units.

Record actual per-step A/B parameterdelta L2,per-request displacement,global
from-initial displacement,and cumulative path(sum of stepL2). These are norms
in fixed rank8 LoRA coordinates,NOT model-invariant movement measures. Additional
no-grad pre/post passes compute teacher-fit KL(Pteacher||Qdraft) at each recursive
depth on the current request's response,plus final-depth output drift
KL(Qbefore||Qafter). Fresh teacher-anchor recursive features are regenerated.
Store diagnostics separately; pre/post diagnostic anddelta-logging walltime are
charged separately from normal update/preparation cost. Current training-request
KL can improve while future prequential quality worsens; no mechanistic claim
follows from training loss alone. Parent requires matched-arm drift/quality
association before considering a trust-region follow-up.

Strictdeterminism is unchanged: CUBLAS_WORKSPACE_CONFIG=:4096:8 set beforeTorch,
deterministic algorithmsTrue,TF32off,cuDNNbenchmarkFalse/deterministicTrue. Exact
duplicated two-request/two-step baseline check must pass before the main sweep.
Log per-request chainprefix arrays,32fixedstarts,losses,finitegrads,core training,
cachedteacherlookup/H2D prep,anddiagnostic costs. Cached teacherfeatures replace
live teacherfeature inference; no servinglatency,throughput orpayback claim.

Report all6arms per schedule andstage segments,matchedeta comparisons,parent
fixed-rate controls only with source/config caveats,and exploratory paired blocks.
One seed,sharedprompts,repeated development; no sealed confirmation. Parent
chooses drop/follow-up after the six-arm screen; no automatic grid expansion.

Command:
```
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/normalized_study.py --manifest experiments/online-training/normalized_study/manifest_s0.json --output experiments/online-training/normalized_study/pilot_s0
```

## Preapproved BAD4 diagnostic control

Parent approved before normalized screen completion: after all six normalized
arms, rerun exactly the original bad fixed-rate configuration k4/lr3e-4
(eta1.2e-3), once per same schedule, with identical diagnostics and strict flags.
Separate bad4_control.py source/manifest/output; no tuning or added grid. Frozen
score reference comes from the completed normalized run and initial equality
is verified. This provides function drift for the actual bad control; do not
infer it only from the nominal learning-rate sum. Normalized control quality
traces may be checked against prior fixed-rate outputs, but costs remain
specific to each source/diagnostic scope.

## Prespecified exploratory lag analysis

Parent requested before screen completion: fixed lag1, associate current-request
post-update outputKL drift with NEXT-request pre-update tau gain versus frozen,
and paired candidate-minus-baseline drift with next-request paired tau gap.
Compare k2/k4 versus k1 at matched eta, plus fixedlr3e-4 k1/k2/BAD4. Report
Pearson/Spearman and rawpairs, all59 lags and within-segment57 lags excluding
cross-boundary updates19/39, with no selecting a favorable lag. These are
exploratory,confounded by modelhistory andcurrent/next request difficulty;
serial observations are not independent. Current post-training loss is not a
future gain metric. No causal trust-region claim follows from a correlation.
