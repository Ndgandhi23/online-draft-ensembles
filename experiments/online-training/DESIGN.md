# Single-draft online training: proposed preregistration

Status: implementation and CPU invariants only; no experiment outcome or novelty claim.
The confirmation manifest (stream IDs/order, seeds, checkpoints, hyperparameters,
resource envelope, code revision) must be frozen before opening sealed test results.

## Hypothesis and scope

One draft trained on its actual rollout states, using fresh causal replay and
updates whose predicted savings repay their cost, can improve cumulative serving
throughput under shift. Priority 1 is the interaction between data freshness and
update scheduling. Rollout weighting is a baseline/online extension, not established
novelty. SYNTHESIS reports better single-draft depth training and weak ensemble
returns; E11's semi-online cached scoring does not establish live throughput.

Related work requiring full-text novelty review before a publication claim:
[OnlineSPEC](https://arxiv.org/abs/2603.12617),
[OSD](https://arxiv.org/abs/2310.07177),
[2603.18567](https://arxiv.org/abs/2603.18567), and
[D-PAL](https://arxiv.org/abs/2610.28355).
D-PAL's acceptance-derived detached position weighting and Renyi objective make
weighting especially crowded. Also review HASS, EAGLE-3, SpecRoll, Aurora, EvoSpec,
and E11's novelty notes; abstract absence is not evidence of novelty.

## Arms and controlled factors

Use a single shared starting checkpoint, target, decoding configuration, serving
hardware, request sequence, maximum update budget and trainable parameter count.
Include frozen; dev-tuned single online TTT; TTT plus replay; a faithful OnlineSPEC
optimistic baseline (or explicitly labelled approximation until faithfully ported).
An offline multitask reference may diagnose attainable adaptation but cannot use
sealed test labels or enter the causal primary comparison.

Factor families: (1) uniform versus detached reach-weighted loss on actual draft
rollout states; (2) latest-window versus bounded reservoir replay and mixed
recency/reservoir; (3) degradation-triggered payback control versus periodic
updates with the same offered budget and per-update cost cap. Compare data
freshness at fixed update count/cost, then schedule at fixed replay policy.
Report actual spend; add matched realized-spend periodic controls because identical
caps do not imply identical utilization. Tune all arms with equal dev search effort.

Record state provenance, request completion ID, draft version, teacher labels and
feature version. Replay may contain only completed earlier requests. Regenerate
rollouts from available past contexts with the current draft when requested;
charge regeneration and feature/label caching to total time. Never silently reuse
stale draft states as fresh rollouts. Measure replay age and version lag.

For stochastic rejection-sampling decoding at a fixed context, exact full-vocabulary
`sum_v min(p(v), q(v))` is exact one-step marginal acceptance. Products of marginal
acceptances and draft-confidence reach weights are rollout approximations. For greedy decoding, actual acceptance is exact verified prefix
agreement with target argmax along the deployed tree; confidence, top-k coverage,
CE, overlap and teacher-forced token accuracy are not greedy acceptance. State
which weighting estimator is used, detach it, normalize its mean, clip on dev,
and separately measure empirical reach by depth. Train on post-score rollout
states, including rejected states only when their target supervision is available
and its extra verification cost is charged.

## Causal protocol and streams

Chronological prequential evaluation: serve and score request t with checkpoint
v_t; finish verification and log latency/tokens; only then admit its data and
possibly train v_(t+1). No current-request post-update rescoring in primary metrics.
Controller sees only completed history, no regime labels or future boundaries.
Payback forecasts are fitted on dev/completed history with a fixed planning horizon;
no realized future savings feed admission. Boundary labels are analysis only.

Build disjoint heldout dev and sealed confirmation prompt pools before tuning.
Deduplicate source conversations and near-duplicate prompts across pools. Fix
stationary, abrupt A-B, returning A-B-A, gradual mixture drift and interleaved
streams, including multiple domain pairs. Keep request-length distributions matched
where possible and stratify results by length. Freeze lengths, transitions and
mixing schedules in the manifest. At least three paired seeds (proposed 0, 1, 2),
same request orders and initial states for all arms, reset between streams.

## Budget and outcomes

`budget.py` uses integer microseconds for both cost and predicted savings. An
admission reserves the full worst-case update cost immediately; no refunds. The
executor must enforce the cap, with kernel-boundary slack reserved inside it.
Charge training, optimizer steps, replay sampling/regeneration, caching, swaps,
controller work and synchronization. A cap alone cannot bound an uninterruptible
GPU operation: calibrate maximum batch/step sizes on dev and refuse unsafe work.
The controller is a causal admission heuristic, not a proof of realized benefit.

Primary: cumulative verified output tokens / total measured wall time, from first
request start through final update completion, including every online overhead.
Report model/data load and one-time setup separately and also an inclusive cold
start sensitivity result. Concurrency is fixed; asynchronous work counts through
drain and its contention affects latency. Report p50/p95 request latency, time to
first token, training duty cycle, total tokens, spend, memory, and per-segment and
return-segment throughput. Tau (accepted tokens/cycle) is secondary; tree simulator
and cache metrics are diagnostics and cannot support live speedup claims.

Paired seed and chronological-block bootstrap 95% CIs for throughput ratios and
p95 latency ratios; blocks preserve local dependence and transitions, with block
length chosen on dev and frozen. Report per-seed results and block-length
sensitivity; three seeds alone give weak uncertainty estimates. Predeclare one
primary selected arm versus strongest dev-selected online baseline, aggregate
streams with fixed equal weights, and label remaining comparisons exploratory.

Proposed promotion gate: at least 3% measured throughput gain, paired CI lower
bound above zero, and no more than 5% p95 latency regression versus that baseline.
Also require exact output equivalence for greedy decoding (or distributional
correctness of the verifier for sampling), no causal/budget violations, and no
unreported training failures. These thresholds are proposed until manifest freeze.

## Stages and feasibility evidence

1. Feasibility: inspect local runtime/checkpoints read-only; verify target/draft
   compatibility and availability of the actual decoding engine and cost timers.
2. Tiny smoke: CPU causal/budget/replay tests, then tiny local live rollout/update
   when an authorized compatible GPU is available. Check outputs against target
   decoding, finite gradients, provenance, costs and train-after-score ordering.
3. Dev pilots: calibrate bounded update costs, tune rates/replay/weights/thresholds,
   choose the one primary arm and freeze manifest. Stop if overhead dominates.
4. Heldout confirmation: run the locked protocol at least three seeds; no tuning
   after observing sealed test. Report failures and negative findings.
5. External replication: modern EAGLE-3 and contemporary target are required before
   broad competitiveness claims. EAGLE-1 results cannot support SOTA claims.

Local inspection on 2026-11-10 found Hugging Face cache directories for
`lmsys/vicuna-7b-v1.3`, `yuhuili/EAGLE-Vicuna-7B-v1.3`, and
`Qwen/Qwen2.5-1.5B-Instruct`; directory presence does not verify complete weights.
No EAGLE-3 cache directory was observed. `nvidia-smi` initially could not communicate with
the driver inside the sandbox. Subsequent authorized outside-sandbox checks
reported eight RTX A5000 GPUs and verified a cudaPy tensor operation. The earlier
observation was an access limitation, not evidence of a broken driver. Local GPU
pilots can proceed with elevated execution; end-to-end wall-clock benefit remains
unverified.
The command `python` is absent; use an available Python 3 runtime for CPU checks.
No remote jobs or downloads were launched during this inspection.

Implementation boundary: the budget controller is a scaffold. Its
`expected_saving_us` input is supplied by the caller; no payoff estimator or
online learning of savings is implemented. Equal admitted worst-case budget is
not equal measured compute: log measured costs and include matched-update-count
and matched-realized-spend ablations. End-to-end serving integration is pending.
The E11 sequence-batch path additionally needs per-position causal masks before
it can consume token-level rollout/replay examples safely.

## Additional high-priority baseline: optimizer continuity

Before attributing gains to freshness or scheduling, isolate optimizer state:
carry Adam moments across updates versus reset them every round, crossed with
constant learning rate versus restart warmup. The existing repository diagnosed
reset effects, so optimizer resets are a potential confound and a cheap strong
baseline. Match token exposure and measured cost, preserve the same trainable
parameters, and log optimizer age and effective step size.

As a subsequent design-only extension, constrain each update with a bounded
proximal/trust-region penalty toward the frozen checkpoint or a causal EMA anchor.
Compare fixed strength with strength adapted only from completed-history shift
statistics; freeze that mapping on dev, update anchors after scoring, and charge
anchor memory/compute. Factor anchor and optimizer choices separately before
combining them with the primary controller. This extension is not implemented and
must receive its own locked manifest before confirmatory evaluation.

Current rollout implementation limitation: teacher-forced tokens with recursive
draft features exercise feature-state drift but are not full actual on-policy
draft-token rollouts. Label this path teacher-forced TTT in results. Full on-policy
training requires sampled or greedy draft tokens, corresponding target supervision,
and verified provenance and cost accounting before testing the main hypothesis.
