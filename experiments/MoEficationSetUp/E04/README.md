# E04: Online specialist adapters

**Status:** Complete; retain online adaptation question, no bank advantage.

## Intuition

Online domain-specific adapters might specialize without forgetting and permit confidence selection.

## Design and controls

Cached prequential narrow streams, single versus multi-adapter controls; E4a confidence combiner on E3 saved outputs.

## Results

Online coverage gains about 1.2 points, but no forgetting appears at this scale, so a bank does not beat one adapter. Combiner recovers at most 17% of oracle headroom.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e4a_report.md](../results/e4a_report.md)
- [results/e4_report.md](../results/e4_report.md)
- [results/fig_e4.png](../results/fig_e4.png)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
