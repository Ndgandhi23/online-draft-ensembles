# E10: Token boosting

**Status:** Complete; drop boosting.

## Intuition

Reweight missed tokens inside one head to capture complementarity at one-draft cost.

## Design and controls

Hard-miss and focal weighting versus continued TTT with matched broad-data training.

## Results

Hard/focal weighting lose 0.014/0.025 tau versus T1-long. Best continued TTT reaches 3.904 versus B0 3.794; speedups in legacy report are estimates.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e10_report.txt](../results/e10_report.txt)
- [results/fig_e10.png](../results/fig_e10.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
