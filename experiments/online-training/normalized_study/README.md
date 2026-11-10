# Normalized update budget and drift

**Status:** Complete; close KL-controller exploration. Updated 2026-11-10.

## Intuition

Dividing a fixed nominal rate sum across steps might separate dose from step size; output drift might predict harm.

## Experimental design

Same seed 0 60-request dose streams, eta/k rates over 1/2/4 updates, exact repeated controls; BAD4 high-dose comparison and lagged drift-versus-next-request scoring.

## Results and interpretation

Scaling rates down repairs much of BAD4 regression but does not beat the best two-step arm. Equal rate sums do not match functional drift. BAD4 KL is 0.1684/0.1786 versus 0.02252/0.02538 for the best two-update arm, yet lag associations are weak or inconsistent.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Report](REPORT_s0.md)
- [Artifacts](pilot_s0)
- [BAD 4 control](bad4_s0)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/normalized_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py normalized_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
