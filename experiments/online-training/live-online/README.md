# True live extra-teacher online baseline

**Status:** Complete; negative cost result for this baseline/horizon. Updated 2026-11-10.

## Intuition

Training after each served request might improve future drafting enough to repay collection and update work.

## Experimental design

Two-request synthetic smoke, then fixed 32 real prompt-only math 8/SQL 16/math 8 requests; frozen versus one rank 8 head update/request, float32, actual fresh features, full method cost.

## Results and interpretation

All 64 outputs and 32 adaptive label/export checks pass. Both arms emit 2,011 useful tokens. Frozen 44.744 s/44.945 tokens/s versus adaptive 56.413 s/35.648 tokens/s: adaptive ratio 0.7931, about 20.7% slower. Whole-arm order confounds tiny inference-only difference.

## Evidence

- [Smoke](live_online_smoke_results_v2.json)
- [Locked manifest](live_online_32_manifest_v2.json)
- [Results and costs](live_online_32_results_v2.json)
- [Reserved prompts](live_online_reserved_prompts.json)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/live_online.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py live_online.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
