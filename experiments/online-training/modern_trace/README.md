# Modern verified-state collection

**Status:** Collector validation and a paired GPU-resident preparation-cost trial are complete. No optimizer steps or efficacy trial. Updated 2026-11-10.

## Intuition

Modern EAGLE3 may need architecture-specific verified state capture before integrated online adaptation.

## Experimental design

The CPU prototype captures the official generator's prefill and committed verifier states without another target forward. It preserves all prefix auxiliary states and stores conditional teacher probabilities over the ordered 32,000-token draft support, together with full-vocabulary argmax membership.

Both fixed math and code probes reproduced the original raw output and target-greedy useful prefix. Independent raw-layer hooks matched all 96 selected prefill/tree paths bitwise. Compact and dense objectives using the same captured data produced bitwise-identical losses and all LoRA gradients.

## Results and interpretation

The original elementwise auxiliary tolerance failed at 50 coordinates and remains recorded as a failed gate. A separate read-only audit found layer relative errors below 1.42e-6 and parameter gradient relative errors below 5.91e-6 against a full teacher pass, with exact labels and vocabulary membership. The parent approved a documented revised numerical diagnostic gate based on layer/token relative errors, unchanged teacher-logit tolerances, and loss/gradient effects. No historical result or source was replaced.

The completed GPU-resident trial compared the CPU prototype and the existing extra-teacher-pass baseline, charging complete serving and payload preparation costs with counterbalanced repetitions. CPU/GPU tensors and compact/dense gradients matched bitwise for both LoRA and full draft training. Median paired preparation costs were 4.3–5.1% lower than the extra-teacher-pass baseline and 1.6–3.9% lower than the CPU prototype on the two frozen probes. Timing drift and outliers limit interpretation.

This is a modest engineering preparation result, not a trained online end-to-end speedup. There were no optimizer updates or efficacy results. Work stopped before any integration or further GPU experiment.

## Evidence

- [Collector checkpoint](collector_checkpoint.json)
- [Original feasibility result, including the failed gate](feasibility_v1/results.json)
- [Independent numerical audit](numerical_audit_v1/results.json)
- [Revised diagnostic gate and cost-trial design](gpu_resident/DESIGN.md)
- [GPU-resident trial report and evidence](gpu_resident/README.md)
- [Modern compatibility](../modern_pair/README.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.
