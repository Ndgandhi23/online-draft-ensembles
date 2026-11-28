# Adam state and warmup

**Status:** Complete; stop factorial scaling. Updated 2026-11-10.

## Intuition

Persistent moments may interfere with shifted streams.

## Experimental design

Thirty requests on stationary, blocked-return and alternating math/code; persistent/reset moments × constant/restarted warmup, two rates, equal updates.

## Results and interpretation

No reset configuration clears the +0.03 tau screen over persistent moments on at least two streams. Retain persistent Adam.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Protocol](PREREG.md)
- [Per-arm summary](stage1_seed0_v1/summary.json)
- [Decisions](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Recorded arm outcomes

stream | lr | prequential_tau
--- | --- | ---
alternating | 0.000100 | 3.681250
alternating | 0.000100 | 3.654167
alternating | 0.000100 | 3.708333
alternating | 0.000100 | 3.662500
alternating | 0.000300 | 3.697917
alternating | 0.000300 | 3.706250
alternating | 0.000300 | 3.727083
alternating | 0.000300 | 3.722917
return | 0.000100 | 3.462500
return | 0.000100 | 3.447917
return | 0.000100 | 3.508333
return | 0.000100 | 3.489583
return | 0.000300 | 3.520833
return | 0.000300 | 3.512500
return | 0.000300 | 3.512500
return | 0.000300 | 3.527083
stationary | 0.000100 | 3.297917
stationary | 0.000100 | 3.287500
stationary | 0.000100 | 3.316667
stationary | 0.000100 | 3.308333
stationary | 0.000300 | 3.312500
stationary | 0.000300 | 3.322917
stationary | 0.000300 | 3.335417
stationary | 0.000300 | 3.333333

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/optimizer_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py optimizer_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
