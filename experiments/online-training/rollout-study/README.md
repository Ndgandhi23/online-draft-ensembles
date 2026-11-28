# Recursive rollout and reach weighting

**Status:** Complete; stop reach expansion, retain uniform. Updated 2026-11-10.

## Intuition

Weighting recursive prediction losses by reach might emphasize errors that matter for accepted prefixes.

## Experimental design

Six horizon {1, 2, 4} × {uniform, reach} arms; two full-head updates on identical cached records, seed 0. Four development records provide teacher-forced depth diagnostics. A separate nine-request causal masked-replay pilot uses rank 8 LoRA and a frozen control.

## Results and interpretation

At depth 4, uniform/reach accuracy is 0.1628/0.1628 (h1), 0.4109/0.3953 (h2), and 0.3798/0.3643 (h4). Reach did not beat uniform in this tiny screen. Masked replay works, but equal selected loss tokens hide 4.06×/3.17× context work for uniform/age replay. These are plumbing diagnostics, not live acceptance or speed evidence.

## Evidence

- [Detailed pilot results](../RESULTS.md)
- [Design](../DESIGN.md)
- [Six-arm raw summary](rollout_gpu_steps2_summary_v2.json)
- [Causal pilot](online_pilot.json)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/run_online_pilot.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py run_online_pilot.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
