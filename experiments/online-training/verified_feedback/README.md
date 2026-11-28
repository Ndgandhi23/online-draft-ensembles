# Verified feedback and update selection

**Status:** closed after a failed first-repeat promotion gate; interrupted second timing repeat was abandoned after user steering. The planned two-repeat confirmation is incomplete.

## Intuition

Verified decoding feedback might select more useful updates while avoiding redundant feature collection.

## Experimental design

128 requests and four arms: frozen; update after every request; update every four requests using the latest response; and update every four requests using the response with the lowest committed tokens per verifier call. Two timing repeats reverse arm order with the same seed, controlling order without supplying independent data or seed replications. All adaptive arms use verified-state features and chronological score-before-update ordering. The preset selection promotion gate requires at least a 2% throughput improvement over the strongest matched baseline.

## Observed results and incomplete execution

Repeat 0 completed all four arms. Repeat 1 completed hard selection and latest-response arms; every-request adaptation stopped after 5 of 128 requests, and its frozen arm never ran. Thus six arm-runs are complete, one is partial and one is missing. The process exited without a recorded exception; its host PID was independently confirmed absent before source migration. No restart or new GPU study followed the user’s stop instruction.

| Timing repeat | Arm | Completed requests | Charged useful tokens/second |
| --- | --- | ---: | ---: |
| 0 | frozen | 128 | 43.250761 |
| 0 | every1 | 128 | 40.957881 |
| 0 | latest | 128 | 42.043528 |
| 0 | hard | 128 | 41.874707 |
| 1 | frozen | 0 | Not run |
| 1 | every1 | 5 | Partial; no total |
| 1 | latest | 128 | 41.877775 |
| 1 | hard | 128 | 42.127355 |

Hard selection reaches 41.874707 tokens/second in repeat 0, below latest-response selection (42.043528) and frozen decoding (43.250761). It fails the preset +2% gate, so this policy is not expanded. Repeat 1 does not complete the counterbalanced comparison and cannot rescue or confirm the full timing result.

The completed hard-selection arm reproduces its selected-request list, all 128 integer verifier-call counts and final LoRA hash exactly across the two timing repeats. That is limited trajectory reproducibility evidence, not an independent efficacy replication. The persisted top-level `passed` remains false; `correctness_passed` is true for recorded checks, failures and trajectory-mismatch lists are empty, and no terminal full-teacher parameter fingerprint is present. The interrupted raw result is preserved byte-for-byte. No completion-only analyzer was applied and no terminal teacher hash was inferred.

## Evidence

- [Locked design](DESIGN.md)
- [Frozen full manifest](full_manifest_s0_v2.json)
- [Interrupted raw results](full_s0_v2/results.json)
- [Historical active-run handoff](ACTIVE_HANDOFF.json) (a snapshot from before interruption, not current process status)
- [Byte-preserved runner](../runtime/legacy/verified_feedback_v2.py)
- [Selection implementation](../runtime/legacy/feedback_selector.py)
- [Preceding verified-state reuse](../live_online_trace/REPORT_v2.md)

## Code and reproduction

Old source paths are mapped in [PATH_MAP.json](../PATH_MAP.json); exact sources live in the [historical runtime](../runtime/README.md). `python3 experiments/online-training/runtime/reproduce.py verified_feedback_v2.py --help` inspects the archived interface. Frozen absolute paths require the documented temporary path-only manifest remapping and hash checks. This closed, interrupted study is retained for inspection; no continuation is planned.

[All online-training studies](../README.md).
