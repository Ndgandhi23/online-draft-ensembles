# Verified target-state collector

**Status:** Complete; collector used in integrated online study. Updated 2026-11-10.

## Intuition

Reuse states already computed during verification to remove the extra target-feature forward pass.

## Experimental design

Pinned official EAGLE-1; two synthetic prompts, 32 useful tokens each, float32 target, no updates. Compare captured raw outputs to official generation and features to a separate reference.

## Results and interpretation

Both raw outputs match official generation; all 64 useful token labels match. Feature maximum errors are 1.3441e-4 and 7.6294e-5. Zero-extension cycles retain verified roots. Timing pairs establish feasibility only.

## Evidence

- [Report](REPORT_s0.md)
- [Artifacts](pilot_s0)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/trace_eagle.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py trace_eagle.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
