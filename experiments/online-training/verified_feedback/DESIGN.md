# Budgeted selection from verified feedback

Locked before serving outcomes, 2026-11-10. Question: can infrequent useful online
updates repay their cost? This is development, not sealed confirmation or a
novelty claim. The selector never sees a reference completion or evaluation loss.

## Inputs and policy

The fixed real-prompt stream is math32 / SQL64 / math32, 128 unique full prompts,
plus four disjoint disposable warmup prompts. Selection uses only complete prompt
IDs/tokens and P<=256 from already-consumed train IDs or development pools. All
fresh-confirmation480 IDs/full-prompt hashes and its fresh six-prompt dev panel
are excluded. No cached response, exactness or completion-length filter is used.
The source pool and every ID/hash are locked in locked_prompts_s0.json before
outcomes. The existing live32 prompts may be reused as development.

Four arms use the same fp32 official EAGLE1/Vicuna target/draft, T1k12, 64 useful
response-token cap including EOS, rank8 LoRA, horizon3, lr3e-4, persistent AdamW
(.9/.95,wd0,clip.5). Current/selected training is one full-context B1 step with
fresh recursive draft features. No gradient accumulation or replay beyond block.

- Frozen: unchanged official decoder, no learner/update in the scored stream.
- Every1: capture/materialize each completed request, then update once on it.
- Latest: capture/materialize ALL four requests; after4,8,... update once on the
  latest completed request, then clear all four batches.
- Hard: same full four-batch buffer and exact update count; choose the lowest
  Fraction(useful committed response tokens, actual tree-verification calls)
  in the just-completed block, earliest request on an exact rational tie.

Committed tokens include verified roots, not only accepted draft extensions.
Cap/EOS trims only the numerator; every actual verification call stays in the
denominator, including the last overshooting call. A read-only forward prehook
counts official init=False target verification calls for every arm, and adaptive
counts must equal captured cycle counts. No extra forward produces this signal.
Feature batches are buffered on GPU and both sparse policies pay capture and
materialization for all four. Only completed-request integer feedback enters the
selector; labels, tensors and private reference cache are not selector inputs.

## Reset repetitions and warmup

Two complete same-seed0 reset timing repetitions use orders
frozen,every1,latest,hard and hard,latest,every1,frozen. They are not two independent
statistical seeds or independent data samples. Selected IDs and integer-call
trajectories must reproduce, otherwise record and diagnose numerical branching;
no retuning. Target outputs must remain exact in every repetition.

Before EACH arm, the same four disposable prompts exercise verified collection,
one update/request and deployment using a benchmark learner, including a dummy
learner for the frozen warmup. Warm checkpoint serialization is also exercised
uniformly. Warmup and its checkpoint are separately recorded, excluded from
primary. Restore all initial LoRA A/B tensors and create fresh empty Adam before
scored serving; verify the initial hash and fresh state. Target weights never
change. Frozen then discards its dummy learner. Actual adaptive trainer setup is
charged; frozen's benchmark-only dummy setup is not an algorithm cost. Initial
post-reset deployment is charged consistently. No scored warmup updates survive.

## Correctness and costs

First run four scored requests, all four arms. Gate on exact target-greedy output,
all adaptive teacher-LM labels matching actual responses, valid feature availability,
head-export parity at first/last, causal completed-request updates and target
parameter immutability. Unit tests cover ties, roots/cap/EOS score interpretation,
partial blocks, chronology, hook cleanup, view-aware byte counts and fingerprints.
After smoke passes, the preregistered128x4x2 run is authorized without further
approval. Stop and save partial results on any correctness failure.

Serial greedy references are computed once per unique scored/warm prompt in a
PRIVATE diagnostics-only token cache; no teacher features are retained there and
no getter feeds training/selection. Reference computation/checks, label checks,
first/last draft-head parity, initial/end full-target parameter fingerprints and
per-request LM-immutability checks are separately timed research instrumentation.
Full target fingerprints cover named parameter bytes, intentionally not mutable
KV buffers. Learner/teacher parameter storages must be disjoint. No extra full
teacher-feature forward is used by any adaptive method.

Primary is total useful tokens divided by ALL mandatory method costs: adaptive
setup, initial deployment, input preparation, serving (including capture), every
trace's materialization/transfer, selector/buffer bookkeeping, selected update,
deployment and one common END checkpoint per adaptive arm. There are no unequal
per-request/boundary checkpoint counts. Warm serialization removes cold serializer
startup from the scored checkpoint. Actual checkpoint time remains charged.
Common target/model loading and warmup are recorded separately. Do not double
count capture's host/CUDA subscopes already inside serving.

Record selected IDs/scores, exact logical unique tensor-storage bytes (views count
once), active/instrumented peak allocator bytes, feature-host transfer bytes,
input/output/index payloads, cross-device token copies and checkpoint tensor/file
bytes. Payload counters describe actual tensor payloads, not a CUPTI measurement
of PCIe/protocol overhead. Features are not offloaded to host by these policies.
Memory peaks include correctness instrumentation and are labeled accordingly.

## Promotion gate

Hard must improve full-method throughput by at least2% over BOTH frozen and
latest in BOTH reset timing repetitions, with every correctness/reproduction gate
passing. Otherwise close or report the observed tradeoff. No serving-only gain,
training-loss improvement, aggregate across repetitions or retrospective tuning
can replace this fixed gate. One counterbalanced pair still has residual order,
thermal and shared-data limitations; it is not population confirmation.
