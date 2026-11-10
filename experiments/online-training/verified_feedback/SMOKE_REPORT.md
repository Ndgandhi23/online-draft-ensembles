# Four-request smoke and compatibility failure

Version1 stopped before any scored request: the inference-decorated reference
helper allocated persistent KV tensors under inference_mode, so the subsequent
official no_grad decoder rejected an in-place current-length reset. The failed
source,manifests andresults remain in smoke_s0/. No policy or outcome-based
tuning followed. Version2 allocates official mutable KV buffers as normal tensors
in common setup before reference generation and asserts their tensor mode.

Version2 passed all four arms on the fixed first four requests:223useful tokens
per arm,identical serial-greedy outputs,all adaptive labels exact. Updates were
0/4/1/1 for frozen/every1/latest/hard. Neither sparse control updated during the
first three requests. Both stored1/2/3/4full batches with exactly matching unique
storage bytes,peaking at9,294,795bytes. The hard selection was request3 with
score31/9,which was also the latest request in this particular smoke block.
Exact-rational ties andcap/EOS interpretation are covered independently by tests.

All26,953,662,464target parameter bytes hashed identically before/after the
smoke; mutable KV buffers are intentionally outside that parameter fingerprint.
Teacher andlearner storages were audited disjoint. Four identical disposable
warmups,serialization warmup,initialA/B restore andfreshAdam checks passed.

Seven focused tests passed:five selector/counter/storage tests andtwo protocol/
fingerprint tests. Smoke throughput is not efficacy evidence; setup dominates
four requests. The already-locked128request two-reset protocol proceeds without
changing scores,hyperparameters,selection rule orpromotion gate.
