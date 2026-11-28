# Modern-pair plasticity baseline

**Status:** Complete development screen; sources and results remain frozen. Updated 2026-11-10.

## Intuition

Limited adapter capacity may constrain modern online adaptation; full-draft training tests whether greater plasticity changes that result.

## Experimental design

64 requests ordered math 16 / SQL 32 / math 16, horizon 3 and one update per request. Five arms: frozen, rank 8 LoRA at learning rates 1e-4 and 3e-4, and full-draft training at 1e-5 and 3e-5. Shared prompts, pre-update scoring and exact target-output checks control the comparison. Sources, prompts and manifests remain locked during execution.

## Results and interpretation

Full training at 0.00001 achieved 4.249 useful tokens per verification call, compared with 4.000 for the best common LoRA setting and 3.357 frozen. Both domains improved, passing the prespecified quality gate. Charged throughput was 53.36 tokens/s for that full arm, 56.61 for LoRA, and 52.31 frozen in one ordered run. These are development points, not confirmed timing or state-of-the-art results. All responses reached the 64-token cap; longer-response payback was not tested.

The [component follow-up](../plasticity_components/README.md) ran two reversed-order timing replicas. Body-only retained 99.79% of full quality, but did not clear the required 2% speed margin over full training. The research loop is now stopped.

## Evidence

- [Completed results](run_v2/results.json)
- [Independent analysis](run_v2/analysis.json)
- [Run source](run.py)
- [Locked prompts](locked_prompts.json)
- [Compatibility context](../README.md)

[All online-training studies](../../README.md). Historical source, manifest and checkpoint paths remain in place for reproducibility.
