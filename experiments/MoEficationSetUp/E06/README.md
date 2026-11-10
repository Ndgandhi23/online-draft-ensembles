# E06: Diversity at recursive depth

**Status:** Complete; retain simulator infrastructure.

## Intuition

Recursive drafting might reveal complementarity hidden by one-step metrics.

## Design and controls

Validate exact cached simulator against published EAGLE-1 tau, then measure near-clone complementarity by depth.

## Results

Simulator matches benchmark scale (MT-Bench 3.71, HumanEval 4.28, GSM8K 3.88); near-clones have no complementarity by depth. Acceptance decays 0.77 to 0.65.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e6_report.txt](../results/e6_report.txt)
- [results/fig_e6.png](../results/fig_e6.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
