# Context-budgeted replay

**Status:** Complete; drop age-weighting expansion. Updated 2026-11-10.

## Intuition

Grouping complete historical responses might recover replay benefit without hiding regeneration cost.

## Experimental design

Seed 31; 30 requests each on blocked-return and alternating schedules; current-only, uniform replay, age replay and frozen controls. Adapted arms match padded context work and 60 updates with persistent Adam.

## Results and interpretation

Age-minus-uniform chain tau is +0.008333 blocked and -0.0125 alternating; returning math also loses. Schedules share 25 prompts and do not constitute independent datasets. No serving throughput was measured.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Report](REPORT_s31.md)
- [Artifacts](pilot_s31)
- [Initial replay design](../REPLAY.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/replay_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py replay_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
