# Live decoding correctness and export

**Status:** Complete diagnostics; fp16 disagreement retained. Updated 2026-11-10.

## Intuition

Cached-head training is useful only if export and target verification remain correct in deployment.

## Experimental design

Strict key mapping and random/cached feature parity; public-head 32-token probe, repeated T1k12 64-token fp16 diagnostics, shared-context logits, then separate fp32 correctness configuration.

## Results and interpretation

Export parity passes (T1k12 max error 1.91e-5). fp16 code prompt deterministically diverges at token 34 because incremental versus full-prefill arithmetic changes an argmax tie; speed fields suppressed. fp32 two-prompt repeats agree exactly, but diagnostic timing is not serving evidence.

## Evidence

- [Probe](live_eagle_probe.json)
- [Divergence evidence](live_divergence_diagnostic.json)
- [fp32 correctness](live_eval_t1k12_fp32_diagnostic.json)
- [Export parity](export_parity_t1k12.json)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/live_eval.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py live_eval.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
