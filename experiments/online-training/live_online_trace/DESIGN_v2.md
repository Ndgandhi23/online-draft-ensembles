# Three-arm verified-feature live pilot

Parent-approved32request development pilot after two-request three-arm smoke
passed all output,label,feature andhead-export parity gates. Immutablev2 runner
preserves smoke source/results. Same frozen32reserved prompt tokens/schedule,
64useful response cap,T1k12,rank8,horizon3,lr3e-4,one current-only update after
serving,persistentAdam independently fresh per adaptive arm. Target/draft/features
andtraining float32. Physical GPUs1/4; no cross-device-run speed comparison.

Arms: unchanged frozen decoder,head with extra completed-sequence teacher-forward
features,andhead using verified-prefill/tree targetfeatures. Whole-arm order is
extra,frozen,trace: reversal of predeclared smoke order, chosen before full data.
This is one order,not a randomized replicated timing experiment. Cold actual
first-update costs remain charged; no training warmup is inserted. Record exact
initial learner A/B hash equality and fresh optimizer states; their validation
copy/hash time is separate research instrumentation.

Primary denominator includes token input preparation,serving (trace capture
already inside),extra-control teacherforward only,feature materialization/H2D,
training,adapter merge/deployment,boundary checkpointIO,initial deployment and
adaptive-only setup. Checkpoint onlyafter8/24/32. All actual treeovershoot is timed;
only64useful/EOS-capped outputs count. Do not add capture subscopes twice.

Serial greedy reference and all-request teacher-label checks are recorded
outside primary. Full normalizedteacherhidden parity andindependent draft-head
export parity run onlyfirst/last request, separately recorded. Trace reference
teacherforward is diagnostic only and never supplies training features. Any
output,label,hidden orhead parity failure stops and saves partial results.

Main comparisons: verifiedtrace versus extra-teacher control feature-acquisition
cost,then full-method token throughput versus frozen. No general collector or
adaptation speedup claim from a one-order development pilot. Prior32run onGPUs2/3
is background only; its latency is not a matched control. Common loading and
excluded reference/warmup timings remain explicit. Smoke setup dominates and
its throughput values are not inferential results.

Command:
```
CUDA_VISIBLE_DEVICES=1,4 PYTHONPATH=/tmp/online-eagle-deps CUBLAS_WORKSPACE_CONFIG=:4096:8 /common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/live_online_trace_v2.py --manifest experiments/online-training/live_online_trace/full_manifest_s0_v2.json --output experiments/online-training/live_online_trace/full_s0_v2
```
