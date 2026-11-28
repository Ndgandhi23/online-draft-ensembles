# E07: Training-time test and MCL heads

**Status:** Complete; continue single-draft TTT, no mixed-tree promotion.

## Intuition

Recursive training and winner-take-all heads might improve depth-specific decisions.

## Design and controls

Compare frozen/continued training, training-time test and MCL pairs, then evaluate depth-conditioned coverage and mixed trees.

## Results

TTT gains 0.055 simulated tau over B0. MCL complementarity rises from 0.5 points at depth 1 to 1.1 at depth ≥ 3, but mixed trees lose at 2× draft cost.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e7_report.txt](../results/e7_report.txt)
- [results/fig_e7.png](../results/fig_e7.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
