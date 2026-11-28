# Locality follow-up, locked before execution

Parent decision after stage1: FFN rank8 at lr1e-4 has nonregressing prequential
chain tau on both schedules and lower sequential-order update time. This is a
cost candidate, not a demonstrated speed or quality improvement. Rank8 attention
also improves the alternating schedule, but the approved capacity comparison is
FFN. No .03 tau gain was established on both stage1 schedules.

First run fresh T1k12 all8-r8 and FFN-r8 models, not stage1 final states. Selected
initial low-rank tensors and base weights match. Both use persistent Adam lr1e-4,
horizon3 and the same sequence per pair, twice per request. Alternate AB/BA order
per paired step. Discard20 warm pairs then time60 pairs; log synchronized wall
training-region time and CUDA-event forward/loss, backward, clipping/Adam time.
Exclude batching/scoring/loading. This controls arm order and warmup, not all
possible GPU thermal/load effects. No generation or serving-time claim.

Then exploratory development extension: seeds31,47,73;120requests per schedule;
blocked40math/40code/40returnmath and alternating60/60. All8-r8 (722944 params),
FFN-r8 (362496), FFN-r16 (724992; +0.28% vs all8), fixedlr1e-4, persistentAdam,
two current-only updates/request, horizon3, exact cached chain depth6 at up to32
fixed starts. Same IDs per seed acrossarms, prompt hashes/dedup and dev filtering
as stage1. Save per-prompt prefix arrays and final adapters/optimizer states.
No sealed evaluation. Three seeds vary initialization and sampled/order manifests;
the schedules overlap records and are not independent data replications.

Report per-seed and paired prompt-block bootstrap differences, treating results
as exploratory. Gate: FFN-r8 reproduces near-equal/higher tau and >10% paired
training-time savings; rank16 comparison distinguishes restricted update location
from parameter capacity. No full-tree or serving-speed claim is supported.
