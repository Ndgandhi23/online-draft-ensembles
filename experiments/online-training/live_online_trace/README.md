# Integrated verified-state online adaptation

**Status:** Complete; useful infrastructure, no net adaptation win. Updated 2026-11-10.

## Intuition

Removing redundant teacher collection may let online training repay its cost.

## Experimental design

Three arms on the same 32 reserved requests: frozen, extra-teacher collection and verified-trace reuse; rank 8, one update/request, float32 target, full method cost accounting.

## Results and interpretation

All outputs match serial references. For 2,011 useful tokens/arm, method totals are 45.672 s frozen, 57.162 s extra-teacher and 50.114 s verified-trace. Trace throughput improves 14.07% over extra-teacher but remains 8.86% below frozen; ordered cold effects limit attribution.

## Evidence

- [Report](REPORT_v2.md)
- [Accounting analysis](full_s0_v2/analysis.json)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/live_online_trace_v2.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py live_online_trace_v2.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
