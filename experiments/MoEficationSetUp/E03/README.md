# E03: Teacher-layer views

**Status:** Complete; close view-diversity direction.

## Intuition

Different input information may decorrelate errors more than parameter seeds.

## Design and controls

Train drafts with different teacher-layer views; compare individual quality, pooled coverage and the complementarity gate.

## Results

Views decorrelate mistakes but weaken individual drafts enough that pooling loses.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e3_report.md](../results/e3_report.md)
- [results/fig_e3.png](../results/fig_e3.png)
- [results/fig_e3_delta.png](../results/fig_e3_delta.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
