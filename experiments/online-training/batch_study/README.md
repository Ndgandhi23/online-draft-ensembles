# Delayed gradient accumulation

**Status:** Complete; drop expansion. Updated 2026-11-10.

## Intuition

Averaging request gradients may reduce noise at the cost of adaptation delay.

## Experimental design

Sixty requests on return/alternating math/SQL; B1/B 4/B1 2, rates3e-4/1e-3, one backward per request and equal request weighting within each delayed commit.

## Results and interpretation

Delayed accumulation fails the both-stream quality screen; parent closes expansion. Optimizer commits differ despite equal context work; no serving claim.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Protocol](PREREG.md)
- [Per-arm summary](stage1_mathsql_seed0_v1/summary.json)
- [Decisions](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Recorded arm outcomes

stream | batch_size | lr | prequential_tau | training_seconds
--- | --- | --- | --- | ---
alternating | 12 | 0.000300 | 3.541667 | 3.607588
alternating | 12 | 0.001000 | 3.571875 | 3.617995
alternating | 1 | 0.000300 | 3.602083 | 3.484819
alternating | 1 | 0.001000 | 3.587500 | 3.335331
alternating | 4 | 0.000300 | 3.548958 | 4.455831
alternating | 4 | 0.001000 | 3.565625 | 4.440463
return | 12 | 0.000300 | 3.388542 | 2.939115
return | 12 | 0.001000 | 3.376042 | 3.354257
return | 1 | 0.000300 | 3.425000 | 4.096910
return | 1 | 0.001000 | 3.378125 | 3.590194
return | 4 | 0.000300 | 3.387500 | 3.346458
return | 4 | 0.001000 | 3.397917 | 3.144953

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/batch_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py batch_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
