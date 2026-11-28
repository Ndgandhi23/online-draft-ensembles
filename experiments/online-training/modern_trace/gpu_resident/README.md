# GPU-resident verified-state preparation

**Status:** Engineering validation and paired cost trial complete. No optimizer steps, adaptation efficacy trial, or trained online end-to-end speedup was measured. Updated 2026-11-10.

## Question and design

Can verified EAGLE3 states and compact teacher targets stay on the GPU, avoiding per-cycle CPU copies and a second teacher pass? The new collector preserves the official generation path, reuses its existing tiny token metadata, and performs one final GPU concatenation and conditional softmax. The CPU prototype remains unchanged.

Two fixed synthetic math/code prompts used the pinned Qwen3-1.7B/EAGLE3 pair, the new assistant generation template, and a cap of 64 useful tokens. Each method received two warmups and eight measured repeats per prompt, with counterbalanced orders.

- **A:** Original serving, an additional full teacher pass, and compact GPU payload preparation.
- **B:** CPU prototype capture with full-logit debug retention off, finalization, and required H2D transfer.
- **C:** GPU-resident capture and final payload materialization, with full-logit debug retention off.

Timed boundaries include collector construction and binding, serving, finalization, conditional normalization, the extra teacher pass for A, and H2D for B. Common tokenization, one-time instrumentation, model loading, and validation are outside these boundaries.

## Verified correctness

CPU and GPU payload tensors and their logical byte counts matched bitwise. All 192 raw-layer/path hook comparisons matched exactly. Raw outputs, labels, OOV membership, and depth masks remained correct.

Compact and dense objectives using the same captured data produced bitwise-identical losses and every gradient for both restricted LoRA (425,984 trainable parameters) and full draft training (136,847,360 parameters, excluding token embeddings). Trainable underlying storages did not alias the target.

The original failed auxiliary tolerance is preserved. The separate audit justified an explicitly approved revised numerical diagnostic gate before this trial. Both probes passed that gate; the original teacher-logit tolerance and exact capture/gradient checks remained strict. Maximum reference-effect gradient relative errors were 5.90e-6 for LoRA and 5.00e-6 for full draft training.

## Observed preparation costs

| Probe | A median (s) | B median (s) | C median (s) | Median paired C/A | Median paired C/B |
|---|---:|---:|---:|---:|---:|
| Math | 0.9181 | 0.9860 | 0.8535 | 0.9487 | 0.9609 |
| Code | 0.9931 | 0.9671 | 0.9512 | 0.9574 | 0.9843 |

Paired median reductions were 5.1% and 4.3% against the extra-teacher-pass preparation baseline, and 3.9% and 1.6% against the CPU prototype. All 16 paired comparisons favored C, but the math run had substantial timing drift and outliers. Ratios of marginal medians therefore differ from the paired ratios; the raw repetitions are retained.

The GPU method eliminated bulk payload host transfers of approximately 8.8 MB for math and 10.6 MB for code in each direction. Peak GPU allocation was 4.7–5.7 MB higher than A and 3.2–4.2 MB higher than B. The collector made no additional target forwards: math used 15 and code used 17, while method A used one extra forward.

These are modest preparation-cost observations on two frozen synthetic probes. They do not establish adaptation efficacy, net online training benefit, general throughput, or a novel method. No integration, confirmation run, or further GPU experiment was launched after the user's stop instruction.

## Interface and evidence

`GPUVerifiedTrace` accepts the ordered draft target IDs, fixed target-support mask, EOS ID, and useful cap. Its final record contains all prefix auxiliary states and tokens, response-only conditional probabilities, original full-vocabulary argmax IDs and membership, and aligned target positions. `compact_token_ttt` consumes this record with the official shifts, full batch×sequence denominator, and depth weights. The isolated generator copy never modifies upstream files.

- [Frozen design and revised diagnostic gate](DESIGN.md)
- [Executed manifest](manifest_v2.json)
- [All measurements and gradient checks](trial_v2/results.json)
- [Independent integrity checks](trial_v2/integrity_validation.json)
- [GPU callback-only source diff](trial_v2/production_generators/gpu/gpu_metadata_only.diff)
- [Original failed gate](../feasibility_v1/results.json)
- [Separate numerical audit](../numerical_audit_v1/results.json)

[Modern collector overview](../README.md) · [All online-training studies](../../README.md)
