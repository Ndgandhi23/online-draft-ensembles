# Feature and token-loss mix

**Status:** Complete development ablation; retain mix 0.1 baseline. Updated 2026-11-10.

## Intuition

Feature regression and token agreement may favor different feedback mixtures.

## Experimental design

Sixty requests per return/alternating math/code schedule; feature-only, token-only and four soft-CE mixtures, coefficient sum 1.1, equal tuning at two rates.

## Results and interpretation

Raw per-arm tau, costs and clipping are preserved below. The baseline is mix 0.1; feature-only reduces projection work but is not an equal-compute comparison. Development evidence does not establish serving benefit.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Protocol](PREREG.md)
- [Per-arm summary](stage1_seed0_v1/summary.json)
- [Decisions](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Recorded arm outcomes

stream | recipe | lr | prequential_tau | training_seconds
--- | --- | --- | --- | ---
alternating | feature | 0.000100 | 3.565625 | 4.738525
alternating | feature | 0.000300 | 3.520833 | 5.176993
alternating | mix 0.03 | 0.000100 | 3.656250 | 6.445356
alternating | mix 0.03 | 0.000300 | 3.654167 | 6.342744
alternating | mix 0.1 | 0.000100 | 3.657292 | 5.737716
alternating | mix 0.1 | 0.000300 | 3.673958 | 5.764771
alternating | mix 0.3 | 0.000100 | 3.640625 | 5.826214
alternating | mix 0.3 | 0.000300 | 3.689583 | 5.843305
alternating | mix 1.0 | 0.000100 | 3.639583 | 5.820911
alternating | mix 1.0 | 0.000300 | 3.664583 | 5.828647
alternating | token | 0.000100 | 3.642708 | 6.658241
alternating | token | 0.000300 | 3.659375 | 6.669709
return | feature | 0.000100 | 3.434375 | 5.043498
return | feature | 0.000300 | 3.388542 | 4.876061
return | mix 0.03 | 0.000100 | 3.487500 | 6.337988
return | mix 0.03 | 0.000300 | 3.541667 | 6.738963
return | mix 0.1 | 0.000100 | 3.498958 | 6.762832
return | mix 0.1 | 0.000300 | 3.533333 | 5.947882
return | mix 0.3 | 0.000100 | 3.493750 | 7.145297
return | mix 0.3 | 0.000300 | 3.512500 | 6.441363
return | mix 1.0 | 0.000100 | 3.505208 | 6.260898
return | mix 1.0 | 0.000300 | 3.519792 | 6.544299
return | token | 0.000100 | 3.526042 | 6.747585
return | token | 0.000300 | 3.492708 | 6.089138

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/loss_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py loss_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
