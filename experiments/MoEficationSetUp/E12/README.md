# E12: Disagreement as uncertainty signal

**Status:** Complete; gate fails, downstream stages dropped.

## Intuition

Draft disagreement may add epistemic information beyond one-head confidence for tree allocation.

## Design and controls

Acceptance prediction with confidence versus confidence+MCL disagreement; gate before probe and dynamic-tree stages.

## Results

AUROC improves by 0.0006 [0.0005, 0.0008], below the 0.01 gate; log-loss improves 0.5%, below the 3% gate. Stages 2 and 3 were not run.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e12_report.txt](../results/e12_report.txt)
- [results/fig_e12.png](../results/fig_e12.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
