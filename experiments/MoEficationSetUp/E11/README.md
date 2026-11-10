# E11: Expert banks under regime shift

**Status:** Complete; weak modular advantage; data adaptation dominates.

## Intuition

Conditional adapter banks may help returning regimes even when fixed-distribution diversity fails.

## Design and controls

Seven regimes; offline parameter-matched multitask versus specialists; semi-online single/replay/bank/Hedge and facility-location controls.

## Results

Offline multitask ties experts (+0.005 tau) and gains 0.135 over base; single online gains 0.054. Labelled bank gains only 0.028 over best online replay. Novelty AUROC 0.55; facility spawning about frozen.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e11_report.txt](../results/e11_report.txt)
- [results/fig_e11a.png](../results/fig_e11a.png)
- [results/fig_e11b.png](../results/fig_e11b.png)
- [results/e11b_dev_selection.json](../results/e11b_dev_selection.json)
- [results/_contaminated_dev/](../results/_contaminated_dev/)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
