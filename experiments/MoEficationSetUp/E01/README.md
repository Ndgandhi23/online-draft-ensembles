# E01: MoE FFN candidate diversity

**Status:** Complete; original design has no standalone result section; outcome is from synthesis.

## Intuition

Forced-diverse expert routes might cover tokens that a dense head misses.

## Design and controls

Compare dense top-N to split FFN forced routes; gate capacity and per-route quality before confirmation.

## Results

Splitting FFN weakens each pass and learned routes collapse toward clones, as summarized in the synthesis.

Legacy tau results use the cached simulator unless the original record explicitly states otherwise; estimated speedups are not measured live throughput.

## Evidence

- [Original design and recorded results](design.md)
- [Cross-experiment synthesis](../SYNTHESIS.md)
- [results](../results)

[Experiment index](../README.md). Code and artifact paths mentioned inside the original design are relative to the parent MoEficationSetUp directory.
