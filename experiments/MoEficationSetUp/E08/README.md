# E08: Depth gating and one-trunk experts

**Status:** Complete; drop proposed architecture.

## Intuition

Use complementary experts only at depths where they help, reducing draft overhead.

## Design and controls

Depth-gated mixing of existing heads plus one-trunk LoRA-MCL expert training; fixed-size tree controls.

## Results

All four hypotheses fail. Gating adds at most 0.007 simulated tau; one-trunk experts do not specialize.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e8_report.txt](../results/e8_report.txt)
- [results/fig_e8.png](../results/fig_e8.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
