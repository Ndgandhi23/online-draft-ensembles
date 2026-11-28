# E05: Broad-data self-discovered specialists

**Status:** Complete; broad-data specialization unsupported at this scale.

## Intuition

Verification-loss routing might discover useful unlabeled specialists on broader data.

## Design and controls

ShareGPT 3,000 prompts; generalist, specialist and routing controls; revised early stopping and split-half check after initial overfit.

## Results

Early stopping only ties the public head; specialization emerges but adds approximately zero. Split-half routing headroom is selection bias.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results/e5_report.txt](../results/e5_report.txt)
- [results/fig_e5.png](../results/fig_e5.png)
- [results/e5r_report.txt](../results/e5r_report.txt)
- [results/fig_e5r.png](../results/fig_e5r.png)
- [results/e5r_splithalf.txt](../results/e5r_splithalf.txt)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
