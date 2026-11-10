# Autonomous research ledger

## Decision 1: promote measurement before complexity (2026-11-10)

The six-arm two-update development smoke offers insufficient evidence to expand
reach weighting: it trails uniform in the tested depth-2/depth-4 diagnostics.
Provisionally stop expanding that axis; retain uniform as the training baseline.
This is a resource decision, not evidence that weighting never works.

Replay progressed from metadata feasibility to working causal masked LoRA updates,
but equal selected loss tokens conceal 4.06×/3.17× context-token work for uniform/
age replay versus current only. Promote replay only to a fair-compute sequence
study: budget full regenerated contexts, group/reuse contexts, keep persistent
optimizer state fixed, and compare matched measured costs as well as exposures.

Next hypotheses, in order:

1. Response-level grouped replay reduces context overhead enough to test benefit.
2. Persistent Adam moments versus resets interact with shift; constant versus
   restarted warmup must be controlled separately.
3. Lightweight output correction may beat full LoRA when update overhead dominates.
4. Proximal regularization is justified only after measurable instability.

No expansion to expert banks, new uncertainty mechanisms, or exhaustive unrelated
novelty claims follows from these diagnostics. A promoted method eventually needs
live generation throughput including updates, not simulator-estimated speed.

## Prior-art guardrails

[Aurora](https://proceedings.mlr.press/v306/wang26j.html) studies asynchronous
online RL from live feedback and model hot swaps.
[OnlineSPEC](https://proceedings.mlr.press/v306/qian26k.html) includes optimistic
gradient reuse. These preclude claims of first online adaptation or first
cost-conscious online learning. The narrower question here is empirical benefit
of freshness, context-budgeted replay and optimizer continuity under controlled
shift, with complete measured costs. Full-text mechanism review remains necessary
before any novelty assertion.

## Live measurement feasibility audit

Local Vicuna weights and tokenizer are present in the existing cache (~13.5 GB
weights); a public EAGLE-1 head is also cached (~1.47 GB). Repository code provides
cached simulators and training heads, not an immediately found live EAGLE decoder.
Searching installed/local upstream source and checking GPU2 dependencies is in
progress. No new decoder will be invented for a speed claim; use a compatible
existing implementation or record the integration barrier explicitly.

## Prospective next-stage screening rule

Before observing the next-stage comparisons, propose promoting a candidate only
if its mean prequential greedy chain-tau gain is at least 0.03 over the strongest
matched baseline on at least two streams. This is a new screening rule, not a
retroactive original-pilot criterion. A short single-seed miss does not establish
a conclusive rejection; it lowers priority. Confirmation still requires multiple
paired seeds, uncertainty intervals and measured total serving throughput.

## Decision 2: stage-1 screening stops expansions

The parent reviewed new replay/optimizer stage-1 development results. Age replay
versus uniform replay gained about 0.008 chain tau on the blocked stream and lost
0.0125 on alternating; returning math was worse. Do not expand age weighting.
No optimizer reset configuration exceeded persistent moments by 0.03 on at least
two streams. Do not scale that factorial; retain persistent Adam as baseline.
These priority decisions follow the prospective screening rule and do not assert
absence of an effect. Streams reuse some records, so two schedules are not two
independent datasets. Next: LoRA module locality and feature/soft-CE alignment,
with the same screening gate or comparable quality at meaningfully lower cost.

## Live frozen decoding feasibility: passed

`live_eagle_probe.json` records official EAGLE1 v1 commit
`4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5` on GPU2. Source is unmodified;
`live_probe_provenance.json` records reconstruction commands and dependency pins.
Only source and small tokenizer dependencies were downloaded into isolated `/tmp`;
no cached-model downloads or installed-environment changes were made.

Two synthetic development prompts, 32 useful output tokens each, were measured
in naive/speculative/speculative/naive order. Every generated useful prefix was
exactly equal across all four runs. Synchronized times: first prompt naive
1.958/1.051 s versus speculative 0.559/0.478 s; second naive 1.071/1.074 s versus
speculative 0.479/0.496 s. Model/tokenizer loading took 29.005 s separately.
The first speculative prompt generated 33 tokens; only the first 32 count as
useful output, and runtime includes the extra token.

This establishes a usable live decoder and exact greedy prefix agreement on a
tiny feasibility sample, not a promoted-method speed result. The official naive
path computes an unused final forward; correct that timing asymmetry or use a
fair baseline before reporting speed ratios. First-run warmup, prompt length,
EOS/cap handling and execution order need a larger paired benchmark. This probe
uses fp16 targets, whereas the training cache was generated from NF4 Vicuna:
trained-head transfer and live verification must be evaluated explicitly.

## Export and subsequent ablation audit

Explicit cached-head key mapping to official v1 strict-load passed feature parity
in float32: random lengths1/7/31 and cached ShareGPT training record19 length82.
Maximum absolute error for T1k12 was1.91e-5. The same test also passed after merging
an existing exploratory rank8 current-only LoRA state. Mapping/shape tests passed;
these validate feature architecture/export, not fp16 versus NF4 target identity.
Bitsandbytes is absent; live tests remain an explicit separate fp16 deployment.

Locality/loss manifests preserve pre-update scoring and fixed schedules. Replay
posthoc exact-token audit found no train/dev overlap or within-stream duplicates,
but25 records shared between its schedules. Locality declares this dependence;
semantic/source-conversation deduplication remains unverified. Fixed padded work
matches dense projection shapes, not measured latency. Loss-only/feature-only
arms intentionally differ in projection cost and must report it.

Relevant loss-alignment precedents:
[FSPAD](https://arxiv.org/abs/2408.15562),
[HASS](https://openreview.net/pdf?id=T9u56s7mbk), and
[domain draft distillation](https://arxiv.org/abs/2503.07807).
Feature/logit conflict and distillation are established concerns. The loss study
is an ablation, not a new-method claim by itself.

## Live repeated-evaluation issue under investigation

Exported T1k12, 64-token repeated live evaluation encountered a target/speculative
greedy-prefix mismatch, so its first attempt aborted rather than producing a speed
result. This does not invalidate head-feature parity; it means output equivalence
for the live deployment is not yet established at this cap/configuration. The
next diagnostic persists every token sequence and checks repeated target outputs,
first differing positions, and numerical path differences. Until resolved, do not
use those timings for a lossless speculative speed claim. The earlier public-head
32-token feasibility prefixes remain an accurately bounded observation.

The 64-token T1k12 repeated run persisted all outputs: all math prefixes agree;
for the code prompt, five target runs agree with each other and five speculative
runs agree with each other, but the two paths first diverge at generated token34
(zero based). The issue is deterministic in this sample. Derived throughput
fields were suppressed and `valid_for_speed_comparison` is false. A dedicated
diagnostic compares the corrected target loop to official naive generation and
records full-prefill/incremental logits at the shared divergent context, plus
official verifier tree-cycle traces. Do not dismiss this as random noise.

## Numerical divergence localized

`live_divergence_diagnostic.json`: corrected target tokens match official naive
exactly over64 tokens. At the shared context before generated token34, incremental
fp16 target logits tie token5415 and15634 at19.625, selecting5415 by argmax index.
Cache-free full-prefill logits instead rank15634 at19.640625 versus5415 at19.625.
The official speculative verifier tree cycle11 has the same preference for15634.
The deterministic disagreement is localized to target arithmetic changing with
attention/matmul shape at an fp16 tie. It is not explained by the cached-head key
mapping or the corrected baseline loop. No lossless speed ratio is reported.
A higher-precision target check is a possible separate deployment configuration,
not a retroactive fix to the failed fp16 equivalence observation.

## Locality follow-up decision and interval plan

The paired FFN-versus-all8 training timing pilot observed median ratio0.91937
and aggregate ratio0.91205, missing the aspirational >10% reduction gate. The
parent nevertheless authorized a three-seed120-request quality extension; record
this as a decision to gather more evidence, not a passed timing threshold.

`paired_bootstrap.py` implements paired request-difference resampling within fixed
stream segments, with block-length5/10/20 sensitivity. Report each schedule
separately; shared prompts make them dependent. Hierarchical seed+block intervals
and per-seed effects are exploratory, especially with only three seeds. Exact
request IDs and simulator starts must match before subtracting arms. Neither
training-region timing nor cached tau is a serving throughput claim.

## Additional screening decisions

The parent reports delayed-gradient accumulation failed its both-stream quality
screen and stops expansion. Output-only draft calibration is the next feasibility
hypothesis: freeze the feature head and adapt a separate draft projection/bias
with soft CE. Teacher LM weights and cached teacher labels must stay immutable.
The official live decoder currently shares the target LM head with draft scoring,
so any promoted output adaptation requires an explicit separate draft projection;
modifying the shared LM head would change the target and invalidate comparison.

## Higher-precision correctness diagnostic: passed

`live_eval_t1k12_fp32_diagnostic.json` uses float32 target and draft split across
idle GPUs2/3, the same two64-token prompts, and three paired repeats each. All12
runs agree exactly within each prompt; no speculative overshoot occurred. Together
with the shared-context logit trace this supports fp16 target arithmetic as the
cause of the earlier divergence. It does not erase that deployment's disagreement.

This run is correctness evidence only: model-parallel float32 is a different
cost configuration, and the diagnostic script synchronized the input device
rather than explicitly both devices. The reusable evaluator now synchronizes all
visible devices. Do not present the diagnostic's timing as a serving result.

## Locked live checkpoint-transfer panel

`live_transfer_manifest.json` fixes eight synthetic development prompts (four math,
four code), proper Vicuna conversation prefix,64useful output tokens, and six
paired repeats. Six rather than five gives exact position balance for three
draft checkpoints using randomized Latin rotations and reversals. The checkpoints
are T1k12 frozen, blocked-stream finalall8rank8 and FFNrank8, extensionseed31;
seed31 was chosen before considering its relative performance, not as a best seed.
Both adapted exports passed random/cached feature parity before launch.

Target and draft use float32 on GPUs2/3, loaded once. Every generation timing
synchronizes both devices; model swaps, loading and warmups are separately logged.
Every repeat obtains a target reference. A mismatch is persisted and aborts the
comparison, rather than dropping the prompt. The comparison is offline transfer
from NF4-cache training to fp32 live target trajectories, not online adaptation
benefit: training costs are excluded, and no net online speed claim is possible.

## Independent three-seed locality analysis

All request IDs and simulator starts align; saved accepted-prefix counts reproduce
tau exactly within1e-6. `locality_study/independent_paired_intervals.json` reports
paired hierarchical seed+segment-block intervals (block10,5/20 sensitivity similar):

| Candidate minus all8rank8 | Return mean (95% CI) | Alternating mean (95% CI) |
| --- | --- | --- |
| FFNrank8 | -0.00564 [-0.02297,0.01169] | -0.00776 [-0.02381,0.00803] |
| FFNrank16 | -0.00019 [-0.01373,0.01370] | -0.00234 [-0.01623,0.01256] |

These do not establish improvement or a strict quality-equivalence margin. The
rank8 point estimates regress slightly; three seeds weakly estimate variability.
The rank16 comparison changes optimization geometry as well as capacity. Report
the modest paired training-cost reduction as a tradeoff, not equal-quality proof
or net serving benefit. Development reuse, shared prompts between schedules and
non-deterministic BF16 extension execution further limit inference.

## Decision 3: close locality quality scaling

After reviewing the independent intervals, the parent closes further FFN quality
scaling. Retain only the measured approximately8% training-region cost tradeoff,
with no equal-quality claim. Finish the already locked live transfer panel as
feasibility evidence; do not add FFN followups. Next baseline question: adaptation
budget curve (0/1/2/4updates, symmetric learning-rate tuning) on math/SQL and
math/code, with strict deterministic settings and duplicate baseline validation.

Before inspecting checkpoint speed contrasts, analysis is fixed as cumulative
useful tokens over synchronized inference time, conditional on all eight prompts
passing exact equivalence. Paired percentile intervals resample the eight prompt
clusters, retaining all six repeated measurements together. Repeats are timing
replicates, not48independent prompts. Report all8/frozen, FFN/frozen and FFN/all8,
including every prompt's ratio, with no training-inclusive claim. The analyzer
refuses partial or non-equivalent panels.

Early troubleshooting `live_eval` runs were not immutable preregistered source
snapshots; their end-of-run file hashes do not establish the exact loaded source
because the runner evolved during diagnosis. Their persisted token/logit evidence
is diagnostic. The locked transfer panel instead validates frozen runner/export
hashes at launch and must not be edited during execution.

## Output-calibration budget extension

The parent reports output-only rank4 calibration reduces charged training work
about2.65× but trails the tuned head baseline by roughly0.03–0.04chain tau. Promote
only a budget-matched dose extension (2/4/8output updates, common macro-selected
hyperparameters) before interpreting usefulness. Teacher immutability and the
baseline's exact longitudinal match to the earlier loss study passed.

A required accounting item is constructing the separate draft projection:
`scoring_projection()` materializes approximately500MB of float32 Wdraft per call.
For an online proxy, charge necessary post-update materialization once per model
version and separately record diagnostic repeated scoring overhead. Alternatively
keep residual low-rank logits, but measure their inference overhead. Training-only
savings cannot be presented as net online savings. Head-LoRA merging has analogous
version-update work and also needs symmetric accounting.

## Locked live transfer panel: complete, no clear improvement

All192measured generations (eight prompts × six repeats × target plus three
checkpoints) pass exact greedy useful-prefix equivalence. Every checkpoint emits
3,072useful tokens. Full-device synchronized inference totals:

| Checkpoint | Generation seconds | Ratio versus frozen (paired prompt95% interval) |
| --- | ---: | --- |
| T1k12 frozen | 56.402 | 1.000 |
| all8rank8, seed31 final | 55.535 | 1.0156 [0.9982,1.0524] |
| FFNrank8, seed31 final | 55.567 | 1.0150 [0.9995,1.0385] |

FFN/all8 ratio is0.9994 [0.9739,1.0242]. The panel therefore does not establish
an inference improvement or FFN advantage. Both apparent gains over frozen are
small and their descriptive intervals include no gain. Loading took23.197seconds
separately. Target-only generation totaled146.522seconds, retained as a reference,
not a new-method or contemporary competitiveness claim.

Artifacts: `live_transfer_manifest.json`, `live_transfer_results.json`,
`live_transfer_analysis.json`. Intervals resample eight prompt clusters retaining
all repeats together. All training, swap and warmup costs are excluded from the
inference totals and separately scoped. These are previously trained checkpoints
from one prechosen seed, transferred from NF4 cached training to fp32two-GPU live
paths; there is no integrated online net-benefit result. The earlier fp16
numerical disagreement remains documented rather than discarded.

## True live online two-request smoke: passed

`live_online_smoke_results_v2.json` uses one synthetic math and one SQL prompt,
64useful output tokens each. Frozen and adaptive arms both exactly match serial
fp32target references. The adaptive arm collects normalized final hidden features
from its completed generated sequence with an extra full teacher forward, checks
all shifted response labels against actual generated tokens, and performs one
persistent-Adam rank8head update at3e-4 before GPU-resident merged export for the
next request. Live feature predictions match official EAGLE1 before each update,
including after the first exported update. Teacher LM weights remain bitwise
unchanged. Two alignment unit tests pass. No NF4cached trace data enters training.

Charged adaptive phases, request0/request1: teacher collection0.212/0.139seconds,
training0.627/0.055seconds, deployment0.0146/0.0131seconds. First-update cold overhead
is visible; do not substitute the second update's timing for total elapsed work.
Reference generation and parity instrumentation are separately recorded; method
cost sums generation, collection, batch transfer, update and deployment. This is
feasibility only, not evidence of benefit. The training remains recursive-feature,
teacher-token accepted-path TTT, not full rejected-state on-policy token training.

No32-request run is launched until the parent reviews this smoke. Proposed scale
uses real unused GSM/SQL prompt tokens only and regenerates all responses/features
live, with a separately frozen prompt manifest; old NF4responses/features stay
excluded.

## Output-budget accounting audit and new prospective hypothesis

All16dose-extension arms pass independent seven-component mandatory-cost sums,
model-version ordering, positive simulator-start and teacher-invariance checks.
For the selected common output4steps/LR0.001 versus head1step, request-paired
one-seed block10conditional intervals are SQL -0.01354[-0.04375,0.01771] and code
+0.00729[-0.03125,0.04583]. Mandatory cost ratios are0.774and0.798. These reused
development intervals establish neither population noninferiority nor superiority.

The parent now preregisters a distinct cost hypothesis on fresh disjoint
three-seed120-request development streams: macro quality lower95%bound above
-0.02tau versus head1, plus at least15%lower mandatory cost in paired timing.
This is a new prospective noninferiority/cost gate, not a retroactive pass of the
original0.03quality-improvement screen. No sealed or SOTA claim follows.

## Locked true-live32-request pilot launched

After the successful two-request smoke, the parent authorizes32real prompt-only
requests: math8/SQL16/math8,64useful tokens each, frozen versus one rank8head
update at3e-4. `live_online_reserved_prompts.json` freezes16math+16SQL IDs/tokens/
full-prompt hashes; selection uses only prompt length2..256 and excludes prior
online artifact IDs, with no cached response/exactness filtering. The fresh-pool
owner independently verified exact metadata-P token prefixes and excluded these
IDs/hashes from its new study. No cached NF4responses/features enter this run.

`live_online_32_manifest_v2.json` freezes runner/export/objective hashes, starting
checkpoint hash, full prompt order and randomized whole-arm order (the fixed
seed yielded frozen then head). Whole-arm timing order remains a pilot confound.
Source is not edited during execution. v1was prepared but not launched; v2adds
persisted failure diagnostics and checkpoint hash. Stop and save on any output,
label-alignment or export-parity failure rather than dropping a prompt.

Primary cost includes serving, actual extra teacher feature collection, input/
batch transfers, update, merged deployment and boundary checkpoint persistence.
Adaptive-only training setup is additionally charged; common loading, warmups,
serial-reference and parity validation are separately recorded. First Adam cold
cost is retained. Boundary states are saved after8/24/32completed adaptive requests.
No tuning or32-request efficacy claim is permitted before this fixed run ends.

The parent closes KL-controller exploration after weak/inconsistent lagged
associations despite much larger BAD4functional KL; no predictive controller
signal is established. A separate verified-hidden collector is under validation
as a possible later replacement for the charged extra teacher forward.

## Deferred modern replication candidate

The parent identifies the public
[AngelSlim/Qwen3-1.7B_eagle3](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3)
model card and Tencent AngelSlim inference/training implementation as a possible
future EAGLE3pair with Qwen/Qwen3-1.7B. Verify official compatibility and full
precision/runtime requirements before use. Do not start this while live32and
fresh output validation are pending. An uncarded TLT-Qwen2.5checkpoint is not
assumed compatible by name alone. Contemporary replication remains necessary
before broad competitiveness claims; the current EAGLE1pair supports none.

## True-live32-request result: adaptation does not repay cost

The fixed run passed: all64arm-request outputs exactly match fp32serial target
references, and all32adaptive requests pass live response-label alignment and
export-feature parity. One request ends atEOSafter27tokens; both arms produce
2,011useful tokens in total.

| Arm | Charged method seconds | Useful tokens/second |
| --- | ---: | ---: |
| Frozen T1k12 | 44.744 | 44.945 |
| One live head update/request | 56.413 | 35.648 |

The adaptive/frozen primary ratio is0.7931: about20.7%lower throughput in this
pilot. Serving alone is44.737versus44.396seconds, ratio1.00768; this tiny apparent
inference difference is confounded by whole-arm order and does not establish a
serving gain. Charged adaptive overhead includes fresh teacher collection6.630s,
updates2.603s, deployment0.424s, training-only initialization2.193s and boundary
checkpoint persistence0.155s. Cold first-Adam cost remains included. Common
loading24.330s and correctness-reference/parity instrumentation are recorded
separately, not claimed as intrinsic serving work.

Artifacts: `live_online_32_manifest_v2.json`, `live_online_32_results_v2.json`,
and boundary states after8/24/32adaptive requests. This is a direct negative
cost result for this baseline/horizon, not a conclusion that all online training
fails. A verified-state collector may remove the extra teacher pass, but remaining
update/setup/deployment costs still require measurement. No gain is extrapolated.

## Modern-pair preparation authorization supersedes deferral

The parent subsequently authorized isolated source/config/weight preparation
while old-pair work ran, superseding the earlier deferral. Downloads completed
into `/tmp/online-modern-pair`: Qwen/Qwen3-1.7B revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and AngelSlim/Qwen3-1.7B_eagle3 revision
`94441b48acc5804677ae12259617c83323b543a9`. Official AngelSlim source is pinned at
`dd0a81aba80298c5b042c2e3fe5398d6cd724459`. No installed environment was changed.
Target license isApache2.0; the draft card does not specify a weight license.
The configs match hidden2048,vocab151936,heads16/KV8,RoPE1e6; draft uses one
EAGLE3layer and a32,000token draft vocabulary, requiring explicit vocabulary-map
validation. Parent now authorizes only a two-prompt frozen modern baseline
feasibility check onGPU5; no modern adaptation before that passes.

## Modern EAGLE3 frozen baseline: passed

`modern_pair/baseline_results_v2.json` passes both fixed synthetic64-useful-token
prompts with exact official serial-target equality onGPU5. Target and draft are
float32, loading7.104s, peak allocated8.992GB. The draft generated67/71actual
tokens; only64count as useful, and timing includes overshoot. These are cold
feasibility calls, not a speed benchmark; the official serial path performs an
extra final forward, so no speed ratio is reported.

All15saved draft tensors load exactly with matching keys/shapes. No unexpected
keys exist; only embedding weights are omitted from the draft file and copied
from the target by the official loader. The32,000draft-token offset map is
unique and within the151,936target vocabulary (mapped IDs0..148442), with exact
t2d membership consistency. Target/draft config and checkpoint compatibility
are therefore checked rather than inferred from names.

`modern_pair/manifest_v2.json` records revisions, all downloaded-file SHA256s,
remoteLFS checksum verification, source hashes and fixed chat settings. Both flags
follow the pinned official AngelSlim PyTorch benchmark, selected before output
inspection; their thinking-disable interpretation is corrected below. Official inference code is
unmodified. A small namespace bootstrap bypasses only optional benchmark/train
package initialization (otherwise requiring unrelated benchmark dependencies);
no installed packages were upgraded. Modern adaptation has not been run and
must respect EAGLE3architecture/learning targets rather than reuse old EAGLE1
feature-regression assumptions.

## Fresh output confirmation: cost passes, quality gate fails

The parent closes the selected output candidate after fresh confirmation:
macro output-minus-head1tau -0.025555, shared-block hierarchical95%interval
[-0.044136,-0.006885]. Its lower bound does not exceed the preregistered -0.02
noninferiority margin. Mandatory cost ratio0.809[0.786,0.832] passes the cost gate,
but the joint gate fails. All six seed/schedule quality differences are negative.
Do not claim equal quality merely because the method is about19%cheaper.

Parent now approves only a two-request modern EAGLE3training feasibility check,
following the official token-only conditional teacher objective, vocabulary
membership mask,0.8depth weights and full-B×T loss normalization. An explicit
known-response validity guard excludes padded terminal targets; it is documented
as a difference from literal shipped assistant-position masking. Layer selection,
loaded train/inference weights and gradient/export alignment must pass before
any larger modern run. No EAGLE1feature-regression objective is reused.

The new accepted-path/rooted-context experiment is a faithfulness audit of the
repository approximation, not a new context/on-policy concept; HASS already
studies correct drafting context ([source](https://github.com/HArmonizedSS/HASS),
[paper](https://openreview.net/pdf?id=T9u56s7mbk)). No first-on-policy claim follows.

## Modern training numerical identity gate revision

The first modern training attempt stopped before any learning: one of167,936
late-layer elements exceeded atol0.0002 (near-zero value difference0.0002136).
The failed artifact and exact runner snapshot remain saved. A read-only probe
then verified all target parameters bitwise equal across custom and standard HF
implementations, and selected states bitwise equal to raw custom-layer hooks.
Cross-implementation relativeL2 errors were8.64e-7/1.04e-7/7.71e-7 at layers
1/13/24; maximum absolute errors8.58e-6/7.25e-5/9.77e-4.

Before seeing any learning result, the parent explicitly approved a diagnostic
revision: exact raw-hook identity plus HFrelativeL2<1e-5 and maxabs<1e-3. This
permits fp32implementation arithmetic differences, not efficacy threshold changes.
Exact generated-output and actual-response-label gates remain unchanged. The
new `training_smoke_manifest_v2.json` freezes this rationale and source hashes.
No threshold is silently retrofitted and no optimizer step occurred in v1.

Related online adaptation is crowded: EvoSpec already includes q/v-only rank32
LoRA, verified-trajectory buffering, soft top-k distillation, adaptive horizon
weighting and dynamic vocabulary. The planned modern all8rank8baseline is an
explicit adapter baseline, not a full EvoSpec reproduction or new component claim.

[EvoSpec](https://arxiv.org/html/2605.27390v1), sections3.4/A.2, is a required
component baseline reference: q/v-only LoRA rank32/alpha32/LR1e-5, verified buffer32,
soft top-k KD and exp(-0.3×base_loss×(depth-1)) weighting; its dynamic256-token
retrieval is additional machinery. Any limited q/v/adaptive-horizon port must be
labelled a component ablation, not complete EvoSpec reproduction without its
retrieval graph/vocabulary machinery. Current modern draft-versus-teacher-row
weights are logged read-only; that observation does not authorize changing them.

## Modern train/deploy parity caught a substantive source discrepancy

The revised raw-layer gate passed, but v2then stopped before learning because
98.5%of draft logits differed (maxabs5.91008). Strict weight loading alone was
insufficient: the official train model defaults its parameter-free rotary base
to10000when `rope_scaling=None`, while official inference honors the checkpoint's
`rope_theta=1000000`. These rotary buffers are nonpersistent and absent from the
checkpoint key comparison.

`modern_pair/rope_validation_results.json` isolates the cause read-only: rebuilding
only the training rotary module with the deployed configured base reduces max
logit difference5.91008→1.907e-5, relativeL2 5.39e-7, passing the original strict
forward-parity tolerance. No source file or checkpoint weights were changed and
no optimizer step occurred. Any subsequent training must explicitly record this
local parameter-free compatibility adjustment and preserve both failed attempts.
This finding concerns the pinned source/config combination; it does not identify
the original checkpoint's historical training procedure.

The modern draft output matrix is not a copy of selected teacher rows: measured
relativeL2 difference1.114and maxabs0.253. It stays frozen in the adapter baseline;
no projection tying/change follows from this diagnostic observation.

## Verified-state reuse result: removes collection but does not make updates pay

Independent accounting reproduced all96request cost sums in the within-run
three-arm32-request experiment. Same2,011useful tokens/arm: extra-teacher57.1625s,
frozen45.6717s, verified-trace50.1138s. Reusing verified states yields ratio1.14065
versus the extra-teacher arm but0.91136versus frozen. Thus reuse is useful plumbing
and necessary cost avoidance, not sufficient evidence of net adaptation benefit.
Initial serialization/cold-update and whole-arm order affect the relative gap;
their costs remain visible. All outputs/labels pass, and no net-win claim is made.

The parent approved the local parameter-free modern training RoPE alignment to
checkpoint/deployed base1e6. `training_smoke_manifest_v3.json` records it and retains
v1/v2failures and exact runner snapshots. Original logit/loss/gradient/export/output
gates remain unchanged; only the previously approved cross-implementation raw-layer
diagnostic gate differs. Official source and checkpoint weights remain untouched.
This is an essential train/inference compatibility correction, not a performance
method. Only the existing two-request feasibility run is authorized.

The parent closes the rooted-context study after no quality gain on either stream.
The context-faithfulness finding remains an audit of the repository approximation
and known HASS-style concerns; it does not become a new-method result. Verified
state capture remains useful collector infrastructure, with no net adaptation win.

## Modern full-draft plasticity screen launched after correctness gates

The new-template full-draft two-request smoke passed: independent trainable
storage, frozen target/embedding/mappings, correct live labels and OOV masking,
official objective/all-full-draft gradient parity, and before/after deployment
logits plus next-request target outputs. Full draft adapts136,847,360parameters
(547,389,440float32bytes); the target remains separate and immutable.

`modern_pair/plasticity_64/locked_prompts.json` fixes64real original-user prompts,
math16/SQL32/math16. Exact documented Vicuna wrappers are removed; no old wrapper
is fed to Qwen and no cached response is used. Raw text/model-token hashes are
frozen. Canonical text and ID audit shows no overlap with fresh480/dev6,
verified-feedback132or oldlive32. Prompt-only model length filter2..256 yielded
33..104tokens. max_length512covers64output tokens plus tree reserve; no truncation.

New prospective chat settings are `add_generation_prompt=True` and
`enable_thinking=False`. Correction to earlier wording: the old AngelSlim benchmark
settings passedFalsefor both flags, and Qwen's template only applies the thinking
flag inside its generation-prefix block. Thus those earlier smokes were valid
benchmark-format feasibility, but did not establish disabled-thinking behavior.
They are retained unchanged; the new template is fixed before new outcomes.

The approved five-arm single-development screen is now runningGPU5:
`plasticity_64/manifest_v2.json`, output `plasticity_64/run_v2/`. Fixed order from
seed20261110is frozen/full1e-5/full3e-5/LoRA1e-4/LoRA3e-4. Every arm uses identical
64prompts, one update after serving, guarded official tokenTTT3with0.8depth weights
and full-B×T normalization. Four same disposable warmups precede each arm;
parameters and Adam are reset afterward. Setup and all intrinsic serving/teacher
collection/training/deployment work are charged; common loading, warmups and
correctness instrumentation are separately recorded. Source hashes are immutable
through execution. Full target parameter fingerprints bracket every arm, with
per-request LM/mapping checks and underlying-storage independence guards.

Quality proxy is useful emitted tokens/actual verification calls, not cached
chain tau. Calls equal returned last-step+1 and accepted-list length; actual
output length must equal summed(root+accepted)tokens. Overshoot is timed but never
counted useful. Full-draft promotion requires at least3%whole-stream proxy gain
versus common best LoRA and frozen, without dropping either domain. It is a
plasticity screen, not a SOTA/method comparison or confirmatory timing result.

Modern64interpretation constraint fixed during execution: every frozen completion
hits the64-token cap. This is a short response-prefix study, not a study of full
natural responses. Setup/update amortization and tokens per update may differ
for256+outputs. A negative charged-cost result here must not be generalized to
all request lengths. The parent may design a separate matched long-response
payback trial after current candidate selection and modern collector validation;
all five current arms and caps remain unchanged.

## Modern64plasticity screen: quality gate passes; fastest arm differs

All five locked arms complete with4,096identical target-verified output tokens,
unchanged full target parameter fingerprints, immutable maps, matched input order,
and valid per-call/root-token and charged phase accounting.

| Arm | Verification calls | Useful tokens/call | Charged tokens/second |
| --- | ---: | ---: | ---: |
| Frozen | 1,220 | 3.3574 | 52.309 |
| Full draft1e-5 | 964 | 4.2490 | 53.364 |
| Full draft3e-5 | 1,002 | 4.0878 | 54.693 |
| LoRA1e-4 | 1,091 | 3.7544 | 55.123 |
| LoRA3e-4 | 1,024 | 4.0000 | 56.614 |

The common quality winner, full-draft1e-5, exceeds the common best LoRA by6.22%
and frozen by26.56%, passing the predeclared3%proxy gate. Both domains improve:
math4.4425versus LoRA4.1711/frozen3.4771, SQL4.0716versus3.8424/3.2456. Segment
proxies are4.1796/4.0716/4.7407for math/SQL/returning math. This establishes
plasticity in the modern baseline under this within-repository development test;
it is not a novel method or SOTA comparison.

Full-draft1e-5is not the fastest charged method. Best LoRA3e-4has56.614tokens/s
versus53.364for the quality winner. Adaptive setup costs vary substantially:
7.316/4.278seconds for full-draft1e-5/3e-5and3.197/3.558for LoRA1e-4/3e-4.
Only aggregate setup was measured (CPU construction/random initialization, GPU
copy, checkpoint copy, rotary compatibility, parameter setup and Adam creation);
no numeric sub-decomposition is invented. Single randomized whole-arm order and
64-token caps limit timing interpretation; no confirmed net-win claim follows.

Artifacts: `modern_pair/plasticity_64/run_v2/results.json`, `analysis.json` and
`development_curves.png`. The analyzer independently reconstructs phase costs,
verification accounting and output pairing. All final trainable checkpoints have
run-specific/tmp paths, sizes and SHA256s; no large weights are placed in git.
The prospective next question is whether LM/norm versus body adaptation explains
this capacity gap, and whether verified-state reuse improves payback—not another
old-pair grid or an unqualified claim that full training is best.

### Modern plasticity component screen: prospective development decision

The completed 64-request modern EAGLE3 screen passed its quality gate: full-draft learning at 0.00001 achieved 4.249 useful tokens per verification call, versus 4.000 for the best common LoRA setting and 3.357 frozen, with gains in both domains. Charged throughput favored LoRA at 56.61 tokens/s over full training at 53.36; frozen measured 52.31. These are one ordered development run, not confirmed timing improvements. All responses reached the 64-token cap, so conclusions concern short prefixes. Full training's measured cumulative savings relative to frozen became positive through the observed endpoint from request 43, versus request 32 for LoRA; this descriptive trajectory is sensitive to setup/order and is not an extrapolated break-even estimate.

The next fixed component experiment separates full body, private output projection/final norm, and their LoRA hybrid. It reuses the consumed 64 prompts and objective, with six arms and two reversed-order timing replicas on identical data and seed. Its new prospective gate requires at least 99% of full training's overall tokens/call, no more than 2% loss in either domain, and at least 2% higher charged throughput than both full and LoRA controls in both replicas. This is a component/cost hypothesis, not a retroactive pass of an earlier gate. New-subset two-request correctness probes and exact three-request reproduction of both original controls passed before the main run. See `modern_pair/plasticity_components/README.md` and the immutable `manifest_v1.json`.

The preceding boundary-loss screen is closed: tuned hard cross-entropy and both hinge settings lost quality against soft distillation in both domains at similar training cost. The rooted-context audit is likewise closed after no quality win. Verified-state collection remains infrastructure; prior live tests did not show net adaptation benefit over frozen.

Related-work interpretation remains conservative: Aurora v2 already studies accepted-only versus discarded-tree supervision, and OnlineSPEC's full EAGLE3 recipe uses multiple learning rates and chunked multi-epoch updates. The present within-repository adapter/full-parameter screen does not reproduce either complete method and supports no state-of-the-art or first-online-learning claim.

### Final component result and stop

All twelve modern component arms completed with exact greedy outputs, finite updates, intact full-target fingerprints and mappings, and identical per-method trajectories and final parameter fingerprints across reversed timing orders. Body-only retained 99.79% of full-training verification efficiency (99.57% math, 100% SQL). It measured 5.32% and 6.32% higher charged throughput than LoRA, and 6.56% and 6.69% higher than frozen, on the same development stream. Its advantage over full training was only 1.66% and 0.37%; both miss the prospective 2% requirement. Output-only and hybrid missed the quality gate. No component advances. These are useful local tradeoffs, not independent-seed confirmation or a state-of-the-art claim. The [component report](modern_pair/plasticity_components/README.md) links exact audits and measured costs.

The modern GPU-resident collector also passed exact same-capture gradient checks for full and LoRA learners and reduced the paired preparation endpoint modestly on two frozen probes. It ran no optimizer steps and establishes no trained serving benefit. The verified-feedback extension stopped at its prespecified first-repeat gate; the second timing repeat is incomplete. Historical migration is complete, with native modern paths retained. Under the user's direction, research stopped after these final checks; no further experiments were launched.
