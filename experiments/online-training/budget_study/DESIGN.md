# Update-dose response curve, stage 1

Parent-approved development screen, locked before GPU execution, 2026-11-10.
Question: does additional update work improve prequential drafting enough to
justify designing an admission controller? No adaptive controller is tested yet.

Seed0,60requests each math/code/return and math/SQL/return (20/20/20), disjoint
records within each schedule, same40math records across schedules. Exact cached
train11 pools, maximum original length512, prompt-token SHA256 frozen; exclude
exact train/dev prompt overlaps and within-pool duplicate prompts. Source/meta
hashes, IDs, commands and fixed four-record-per-domain development IDs are frozen.
These repeated development schedules overlap and are not sealed confirmation.

T1k12 frozen base, all8 rank8 LoRA (722944 trainable parameters), horizon3 uniform
recursive-feature TTT, no input noise, B1 intact current sequences. Persistent
AdamW betas .9/.95, wd0, clip.5, lr1e-4 and3e-4 equally swept for every positive
update dose. Compare0(frozen score-only once),1,2,4optimizer updates AFTER each
served request. Fresh identical initialization per arm, no replay, no optimizer
resets, no boundary-aware or future-triggered decisions. Final adapters retained.

Score BEFORE any current-request update using exact cached E6 greedy-chain
simulator depth6 at up to32 fixed evenly spaced verifiable starts per prompt.
All arms share positive starts. Record each accepted prefix, tau, top1, losses,
gradnorms, real context/response counts and actual optimizer-step count. No full
tree tau or live generation is measured.

Strict reproducibility: set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing
Torch/CUDA; torch.use_deterministic_algorithms(True), cuDNN deterministicTrue,
benchmarkFalse, TF32False. Before the curve, run a duplicated fresh baseline on
two fixed requests with two updates each; require exact score/loss/gradnorm trace
and final adapter SHA256 equality. Stop if the duplicate diverges or an operation
rejects deterministic execution. Record flags/version. Earlier locality studies
had fixed seeds but did not enable these strict CUDA flags; do not relabel them.

Synchronized scopes: cached teacher-anchor/token lookup, batch construction and
host-to-device transfer are measured separately and included in total training
with preparation. Each update timer includes zero_grad, fresh recursive feature
unroll, teacher LM target projection/softmax, draft projections, response-masked
objective, backward, clip and Adam. Cached teacher features replace teacher
forward inference: NO live teacher feature-generation latency is measured.
Prequential chain scoring time is separate and is an offline diagnostic cost,
not serving latency. Report tau versus measured update/preparation time only;
no payback estimator, throughput or speedup claim follows from this curve.

Primary table reports all doses/lrs and paired prompt differences to frozen and
to one-update at the same lr, with schedule segments separately. A response curve
may show saturation or harm; parent decides any120-request/multi-seed extension
before a controller is implemented. No retrospective update-count oracle control.

Command:
```
CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/budget_study.py --manifest experiments/online-training/budget_study/manifest_s0.json --output experiments/online-training/budget_study/pilot_s0
```
