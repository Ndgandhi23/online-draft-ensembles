# Fresh output confirmation

**Status:** Complete; drop selected output candidate. Updated 2026-11-10.

## Intuition

Test whether selected output calibration keeps quality within 0.02 tau while reducing mandatory cost at least 15%.

## Experimental design

Fresh disjoint three-seed 120-request development streams; locked shared-block hierarchical quality interval and paired cost gate, selected four-update output arm versus one-update head arm.

## Results and interpretation

Macro tau difference -0.025555, 95% interval [-0.044136,-0.006885]; lower bound fails the -0.02 margin. Cost ratio 0.809 [0.786, 0.832] passes. All six seed/schedule quality differences are negative; joint gate fails.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Preregistered gates](../PREREG_FRESH_CONFIRMATION.md)
- [Analysis](confirmation_analysis.json)

[All online-training studies](../../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../../runtime/legacy/run_output_confirmation.py) lives in the shared [historical runtime](../../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_output_confirmation.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
