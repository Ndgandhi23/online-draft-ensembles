# E09: Scale and specialization

**Status:** Complete; close multi-draft diversity line.

## Intuition

More broad data might make specialist complementarity materially larger.

## Design and controls

Scale ShareGPT to 12,000 prompts; TTT and MCL comparison with preregistered doubling gate.

## Results

TTT gains 0.097 tau over B0; MCL depth 3 complementarity only 1.24 versus 1.14 points. Best mixed tree adds 0.007 tau at 2× draft cost.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e9_report.txt](../results/e9_report.txt)
- [results/fig_e9.png](../results/fig_e9.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
