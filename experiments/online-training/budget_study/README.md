# Update-dose and learning-rate curve

**Status:** Complete; follow-up normalized budget screen retained separately. Updated 2026-11-10.

## Intuition

Additional updates may help initially and then overfit or waste work.

## Experimental design

Seed 0; 60 requests on math/code/return and math/SQL/return, frozen versus 1/2/4 updates at rates 1e-4/3e-4. Identical current contexts, persistent Adam, deterministic duplicate-baseline checks.

## Results and interpretation

Two updates at 3e-4 give highest mean tau on both schedules (3.615991 code; 3.555335 SQL). Four at that rate regress to 3.537824/3.491811. Rate and dose interact; this is a cached one-seed response curve, not an online admission rule.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Report](REPORT_s0.md)
- [Artifacts](pilot_s0)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/budget_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py budget_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
