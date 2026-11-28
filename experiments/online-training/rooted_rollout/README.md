# Rooted accepted-path context audit

**Status:** Complete; close expansion. Updated 2026-11-10.

## Intuition

The parallel recursive-feature approximation may use less faithful context than a rooted accepted path.

## Experimental design

Consumed seed 0 streams; rooted, parallel with matched root/depth positions, and full parallel controls, equal two-rate tuning. Prefix-gradient treatment also differs and is logged.

## Results and interpretation

Rooted does not improve quality on either stream against the tuned controls. Parent closes the study. This is a context-faithfulness audit related to HASS, not a new on-policy mechanism.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Protocol](PREREG_STAGE1.md)
- [Per-arm summary](stage1_seed0_v1/summary.json)
- [Decisions](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Recorded arm outcomes

stream | method | lr | prequential_tau | mandatory_seconds
--- | --- | --- | --- | ---
mathcode | full | 0.000100 | 3.556845 | 3.979191
mathcode | full | 0.000300 | 3.609509 | 3.615659
mathcode | paired | 0.000100 | 3.555211 | 4.261741
mathcode | paired | 0.000300 | 3.582967 | 3.490441
mathcode | rooted | 0.000100 | 3.564735 | 3.252718
mathcode | rooted | 0.000300 | 3.577000 | 3.247245
mathsql | full | 0.000100 | 3.487472 | 3.573761
mathsql | full | 0.000300 | 3.523004 | 3.570251
mathsql | paired | 0.000100 | 3.486282 | 3.362036
mathsql | paired | 0.000300 | 3.503813 | 3.361900
mathsql | rooted | 0.000100 | 3.484359 | 3.620122
mathsql | rooted | 0.000300 | 3.503562 | 3.281645

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/run_rooted_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_rooted_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
