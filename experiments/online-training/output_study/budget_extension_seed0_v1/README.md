# Output calibration dose extension

**Status:** Complete; advanced to fresh confirmation. Updated 2026-11-10.

## Intuition

More cheap output updates might recover head quality at matched mandatory cost.

## Experimental design

One-seed consumed development streams; output 2/4/8 steps and common macro-selected hyperparameters versus head 1; mandatory seven-component accounting includes deployment.

## Results and interpretation

Selected output 4 / LR 0.001 minus head 1 tau is -0.01354 SQL and +0.00729 code; conditional intervals include zero. Cost ratios 0.774/0.798 motivate fresh confirmation rather than establish noninferiority.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Summary](summary.json)
- [Independent accounting](../budget_extension_independent_audit.json)
- [Protocol](../PREREG_BUDGET_EXTENSION.md)

[All online-training studies](../../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../../runtime/legacy/run_output_budget_study.py) lives in the shared [historical runtime](../../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_output_budget_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
