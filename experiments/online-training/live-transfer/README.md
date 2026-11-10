# Frozen and adapted checkpoint transfer

**Status:** Complete; no clear inference improvement. Updated 2026-11-10.

## Intuition

Cached-training improvements may transfer to live inference with the same greedy outputs.

## Experimental design

Locked eight synthetic prompts × six balanced repeats, frozen/all-module rank 8/FFN rank 8 checkpoints; float32 target, synchronize both devices, prompt-cluster intervals. Training costs excluded.

## Results and interpretation

All 192 generations agree exactly. Generation totals 56.402/55.535/55.567 s; ratios versus frozen 1.0156 [0.9982, 1.0524] and 1.0150 [0.9995, 1.0385]. Neither adapted head establishes gain; no integrated online claim.

## Evidence

- [Locked manifest](live_transfer_manifest.json)
- [Raw results](live_transfer_results.json)
- [Analysis](live_transfer_analysis.json)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/live_transfer.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py live_transfer.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
