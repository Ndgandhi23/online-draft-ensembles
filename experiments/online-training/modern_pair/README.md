# Modern Qwen 3/EAGLE-3 compatibility and training

**Status:** Complete; compatibility and development plasticity checks passed, with cost tradeoffs. Updated 2026-11-10.

## Intuition

Check whether conclusions and adaptation plumbing extend beyond the old Vicuna/EAGLE-1 pair.

## Experimental design

Pinned Qwen3-1.7B and AngelSlim EAGLE-3 revisions; two-prompt frozen checks, vocabulary-map/strict-load validation, official conditional token objective and train/export parity gates. Separate larger plasticity experiment below.

## Results and interpretation

Frozen baseline passes exact target prefixes and 32,000-token map checks. v1/v2 training attempts stopped before learning on identity/parity gates. Read-only diagnosis found training RoPE base 1e4 versus deployed 1e6; explicit compatibility correction is recorded in later manifests. Inspect versioned smoke artifacts rather than treating earlier failures as efficacy outcomes. The completed 64-request screen found full training more verification-efficient than LoRA. The component follow-up retained nearly all quality with body-only training, but missed its stricter joint promotion gate. Research is stopped; no confirmed net or state-of-the-art claim is made.

## Evidence

- [Frozen baseline](baseline_results_v2.json)
- [Pinned manifest](manifest_v2.json)
- [Training interface](TRAINING_API.md)
- [RoPE diagnosis](rope_validation_results.json)
- [Plasticity baseline](plasticity_64/README.md)
- [Body/output component study](plasticity_components/README.md)

[All online-training studies](../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.
