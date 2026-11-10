# Adapter module locality

**Status:** Complete; close quality scaling, retain modest cost tradeoff. Updated 2026-11-10.

## Intuition

Updating a smaller subset of head modules might retain quality with cheaper updates.

## Experimental design

Stage 1 compares fc/FFN/attention/all-module at equal rank with symmetric rates. Follow-up compares FFN rank 8/rank 16 with all-module rank 8 over three seeds and 120 requests, paired starts and training timers.

## Results and interpretation

FFN rank 8 minus all-module tau: -0.00564 blocked and -0.00776 alternating; 95% intervals include zero. FFN rank 16 also has no demonstrated gain. Paired update cost falls roughly 8%; strict equal-quality equivalence and net serving benefit are unproved.

Tau here is a cached prequential greedy-chain proxy, not measured live serving speed.

## Evidence

- [Stage 1 report](REPORT_s31.md)
- [Independent intervals](independent_paired_intervals.json)
- [Decision ledger](../RESEARCH_LOG.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.

## Code and reproduction

The byte-preserved [implementation](../runtime/legacy/locality_study.py) lives in the shared [historical runtime](../runtime/README.md). Run `python3 experiments/online-training/runtime/reproduce.py locality_study.py --help` from the repository root to inspect its interface in a recreated historical layout. Use the archived manifest and fresh outputs for a rerun; the runtime guide explains absolute-path remapping and hash validation.
