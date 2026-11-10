# Which draft parameters need online adaptation?

The preceding [64-request study](../plasticity_64/README.md) found that full-draft training improved useful tokens per verification call over rank 8 LoRA, but was not the fastest method after charging training costs. This experiment separates body learning from changes to the private output projection and final norm. It is a component baseline audit.

The study reuses 64 consumed development prompts in a math 16 / SQL 32 / math 16 schedule. Every arm uses the same Qwen assistant prefix with thinking disabled, a 64-token output cap, float32 weights, and the pinned AngelSlim EAGLE3 pair. One update follows each completed request. The validated token-only objective uses the conditional 32,000-token vocabulary, three TTT depths, depth weights of 0.8, full B × T averaging, and a known-response validity mask. Training rotary embeddings use the deployed configuration's base of 1,000,000.

| Arm | Trainable parameters | Learning rate |
|---|---|---|
| Frozen | None | — |
| Full draft | Body, final norm, private output projection | 0.00001 |
| LoRA | Rank 8 adapters on eight body projections | 0.0003 |
| Body only | Full body, including its internal norms | 0.00001 |
| Output only | Private output projection and final norm | 0.00001 |
| Hybrid | Body LoRA plus full output projection and final norm | 0.0003 / 0.00001 |

All adaptive arms use Adam with betas (0.9, 0.95) and global gradient clipping at 0.5. Target parameters, token embeddings, and vocabulary mappings remain frozen. Every trainable tensor must have storage independent of the target.

Preflight requires two probes for each new subset, checking finite gradients, exact response labels and outputs, deployment parity, and teacher/mapping immutability. The first three full-training and LoRA requests must also reproduce the preceding study's traces exactly. Two timing replicas then run reversed whole-arm orders, with fresh weights and Adam state and four disposable warmups before each reset. These reuse the same data and seed; they are not independent statistical samples. No startup optimization is introduced.

A candidate must retain at least 99% of the full control's useful tokens per verification call overall, lose no more than 2% in either domain, and deliver at least 1.02 times the charged tokens per second of both full and LoRA controls in **both** timing replicas. Frozen comparisons, phase costs, and segment trajectories remain explicit. Other outcomes are classified as tradeoffs or dropped.

## Results

**Complete. No candidate passed the joint gate.** Both timing replicas completed all 64 requests per arm with identical target outputs, exact learning trajectories, and matching final learner parameter fingerprints. Full target and vocabulary mappings remained unchanged. The preflight also reproduced the original full and LoRA controls exactly.

| Arm | Useful tokens / verification call | Charged tokens/s, order 1 | Charged tokens/s, order 2 |
|---|---:|---:|---:|
| Frozen | 3.357 | 56.44 | 54.82 |
| LoRA | 4.000 | 57.11 | 55.01 |
| Full | 4.249 | 59.16 | 58.27 |
| Body only | 4.240 | 60.15 | 58.49 |
| Output only | 3.422 | 51.33 | 49.91 |
| Hybrid | 4.000 | 57.63 | 55.37 |

Body-only retained **99.79%** of full training’s quality overall, 99.57% on math, and 100% on SQL, while updating 71.3 million rather than 136.8 million parameters. It was **5.32% and 6.32%** faster than LoRA and **6.56% and 6.69%** faster than frozen in these two timing orders. Its gains over full training were **1.66% and 0.37%**, below the required 2% in both orders. That is a useful observed quality/cost tradeoff, not a promotion. Output-only and hybrid missed the quality gate; adding a trainable output projection to LoRA did not recover full-training quality under this recipe.

The throughput denominator includes setup, input preparation, serving, extra teacher collection, updates, and deployment. Shared model loading, correctness-only references, disposable warmups and resets, and research checkpoints are reported separately. These are short response prefixes on reused development prompts and one repeated seed. The results do not establish a general net serving gain or a state-of-the-art comparison.

[Preflight](preflight_results_v1.json) · [Frozen manifest](manifest_v1.json) · [Run results](run_v1/results.json) · [Gate audit](run_v1/analysis.json) · [Comparison figure](run_v1/component_comparison.png)

Research stopped after this audit. No additional experiments were launched.
