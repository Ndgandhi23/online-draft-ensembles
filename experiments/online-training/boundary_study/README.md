# Greedy boundary losses

**Status:** Complete; drop all boundary-loss candidates. Updated 2026-11-10.

## Intuition

Hard labels or margin losses may align better with greedy acceptance than full soft targets.

## Experimental design

Consumed seed 0 60-request math/code and math/SQL return streams; feature+softCE, hardCE, zero-margin and unit-margin hinge; equal two-rate tuning and prequential starts.

## Results and interpretation

Tuned hard CE minus tuned soft control is -0.01166 tau on SQL and -0.02440 on code; unit-margin hinge is -0.01356/-0.02135 and zero-margin hinge is -0.05503/-0.04530. None achieves a cost win. All candidates are dropped. These remain surrogate losses, and zero-margin ties can disagree under greedy tie-breaking.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Protocol](PREREG.md)
- [Per-arm summary](stage1_seed0_v1/summary.json)
- [Decisions](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Recorded arm outcomes

stream | recipe | lr | prequential_tau | mandatory_seconds
--- | --- | --- | --- | ---
mathcode | hard | 0.000100 | 3.567116 | 3.613842
mathcode | hard | 0.000300 | 3.585113 | 3.611696
mathcode | hinge 0 | 0.000100 | 3.542330 | 3.937363
mathcode | hinge 0 | 0.000300 | 3.564208 | 3.684848
mathcode | hinge 1 | 0.000100 | 3.547985 | 3.689157
mathcode | hinge 1 | 0.000300 | 3.588164 | 3.687167
mathcode | soft | 0.000100 | 3.556845 | 3.645216
mathcode | soft | 0.000300 | 3.609509 | 3.645630
mathsql | hard | 0.000100 | 3.494466 | 3.604368
mathsql | hard | 0.000300 | 3.511347 | 3.565950
mathsql | hinge 0 | 0.000100 | 3.467972 | 3.636029
mathsql | hinge 0 | 0.000300 | 3.462417 | 3.634863
mathsql | hinge 1 | 0.000100 | 3.467572 | 3.741011
mathsql | hinge 1 | 0.000300 | 3.509440 | 3.637369
mathsql | soft | 0.000100 | 3.487472 | 3.969675
mathsql | soft | 0.000300 | 3.523004 | 3.605532

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/run_boundary_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_boundary_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
