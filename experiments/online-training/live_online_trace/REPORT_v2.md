# True online verified-feature pilot

The collector removed the second teacher pass, but the tested adaptation
configuration remained slower than frozen decoding after all method costs.

Same32 reserved requests,2,011 useful response tokens per arm,64token cap,
T1k12 rank8 LoRA,horizon3,lr3e-4,one update after serving each request. All
target/draft/features/training are float32 on physical GPUs1/4. Arm order was
extra-teacher,frozen,verified-trace, selected before full data as the reverse of
the smoke order. This is one ordered development pilot, not a replicated speed
experiment or sealed confirmation.

|Arm|Full method seconds|Useful tokens/second|
|---|---:|---:|
|frozen|45.672|44.03|
|head_extra_teacher|57.162|35.18|
|head_verified_trace|50.114|40.13|

Verified trace throughput was14.07% above the extra-teacher control, but8.86%
below frozen. Serving alone does not settle this comparison: setup,learning,
deployment andcheckpoint costs remain. No overall adaptation speedup is shown.

|Measured component,seconds|Frozen|Extra teacher|Verified trace|
|---|---:|---:|---:|
|Adaptive setup|0.000|2.383|2.528|
|Initial deployment|0.551|0.004|0.004|
|input_preparation_seconds|0.003|0.003|0.003|
|serving_seconds|45.117|44.349|44.742|
|label_collection_seconds|0.000|6.595|0.000|
|batch_transfer_seconds|0.000|0.005|0.031|
|update_seconds|0.000|2.590|2.301|
|deployment_seconds|0.000|0.420|0.419|
|boundary_checkpoint_seconds|0.000|0.813|0.087|

The extra-teacher control spent6.595s in feature collection. The trace arm
spent zero there: its verified capture is already inside serving time. The
capture host subscope totaled0.190s and must not be added again; joint useful
capping andtraining materialization/transfer totaled0.031s. Full teacher passes
in the trace arm were research parity checks only at the first/last request;
serial greedy references andlabel checks were also research instrumentation.
They were separately recorded andnever supplied trace training features.

All outputs matched serial target greedy decoding. All4,022 adaptive response
labels matched actual tokens exactly. Trace normalized hidden states matched
a full teacher reference at both checked requests (maxabs8.82e-5 and7.77e-5,
rtol/atol2e-4). Initial learner parameter hashes matched andboth optimizers were
fresh. Target weights stayed frozen. Request28 naturally ended at27response
tokens; jointEOS/state slicing passed. The trace recorded33cycles with zero
accepted draft extensions, each correctly retaining the verified root feature.

Cold/order effects are visible: checkpointIO was0.813s for extra-teacher and
0.087s for trace, and the first adaptive arm paid cold training startup. These
differences contribute to observed arm differences; do not attribute the whole
14.07% to feature reuse. Common loading andwarmup are excluded from primary
but recorded. No latency is compared with prior runs on other GPU pairs.

A CPU audit independently confirmed feature-source isolation andcost accounting.
Six targeted tests pass (four collector/alignment tests,two manifest scope/order
tests). analysis.json reconstructs every primary total andchecks shared token
outputs,request alignment,optimizer updates andabsence of trace teachercollection.
Raw results,source manifest,capture-only diff and6boundary adapter/Adam snapshots
are retained under full_s0_v2/. No further GPU run was started after this pilot.
