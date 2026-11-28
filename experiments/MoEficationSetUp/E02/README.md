# E02: Capacity and multi-domain specialization

**Status:** Complete; direct specialization hypothesis unsupported.

## Intuition

Larger or domain-trained experts might avoid the capacity loss of E1.

## Design and controls

E0 complementarity ceiling; E1 wider dense capacity; E2 upcycled and BTX experts on domain data with pooled controls.

## Results

Wider capacity gives no gain; pooled routes resemble a deep ensemble. Upcycled specialization MI is 0.01 bits; domain specialists hurt unseen domains.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e0_complement.json](../results/e0_complement.json)
- [results/B1w2_s0.json](../results/B1w2_s0.json)
- [results/e2_report.txt](../results/e2_report.txt)
- [results/fig_e2.png](../results/fig_e2.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
