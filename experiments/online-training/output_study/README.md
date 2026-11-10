# Separate draft-output calibration

**Status:** Complete; selected output candidate closed after fresh confirmation. Updated 2026-11-10.

## Intuition

A low-rank output correction may cost less than adapting the full feature head.

## Experimental design

Freeze teacher and feature head; adapt a separate draft projection/bias with soft CE, compare tuned head-LoRA. Follow with 2/4/8-step output doses and fresh three-seed confirmation; charge projection materialization per model version.

## Results and interpretation

Initial output rank 4 costs about 2.65× less training work but trails head quality by 0.03–0.04 tau. Budget matching motivates fresh confirmation, which fails its joint quality/cost gate. Teacher projection stays immutable.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Initial protocol](PREREG.md)
- [Feasibility](FEASIBILITY.md)
- [Dose protocol](PREREG_BUDGET_EXTENSION.md)
- [Fresh confirmation](fresh_confirmation_v1)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/run_output_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_output_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
