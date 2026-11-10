# v 2: five heads that differ only by data order

A copy of experiment v 2 from `../../../student-multiplicity/onlinespec-rashomon-experiment/`, taken 2026-09-26. The originals are still there. This folder is a snapshot, so it won't pick up later changes.

- `experimentv2.md`: the design
- `analysis/`: the analysis scripts (they expect the original repo's paths)
- `results/v2A`, `results/v2_main`, `results/v2-learned.md`: analyses and write-ups
- `results/runs/`: per-run `rounds.csv`, `state.json` and per-round measurements (`run_switch_v2A_fix` is the rerun with the pairing fix)
- `results/logs/`: SLURM logs

## Intuition, design and results

**Intuition:** data order alone may produce comparably accurate drafts with different errors. Five heads share the frozen Vicuna teacher and all settings except training order, with a same-seed deterministic control and matched weight-noise controls. The 100-round main stream switches from GSM8K to Spider; earlier pairing-bug runs are preserved separately.

**Observed:** main-run mean acceptance per student is 0.629–0.630on GSM8K and 0.581–0.585on Spider. Same-seed disagreement is exactly zero; JSD exceeds the noise floor 18×–59×. Wider disagreement after the switch does not isolate shift from domain identity. Diversity alone does not demonstrate a useful ensemble or throughput gain.

**Status:** complete snapshot. See the [detailed learned results](results/v2-learned.md), [original design](experimentv2.md), [main analysis artifacts](results/v2_main/) and [per-run evidence](results/runs/).
