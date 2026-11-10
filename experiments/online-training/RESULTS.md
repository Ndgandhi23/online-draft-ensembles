# Local implementation and pilot evidence

Updated 2026-11-10. These are feasibility and development diagnostics, not sealed
confirmation results. No acceptance, tau or end-to-end serving speedup is established.

## Runtime and verification

The sandbox hid GPU access: its `nvidia-smi` failure did not diagnose a driver
failure. The parent agent subsequently verified eight RTX A5000 devices and a
cudaPy CUDA tensor outside the sandbox with authorized elevated execution. The
first persisted rollout pilot identifies an NVIDIA RTX A5000.

Independent verification command:

```
/common/home/djk255/miniforge3/envs/cudaPy/bin/python -m unittest discover -s experiments/online-training -p 'test_*.py' -v
```

All 17 tests passed: four budget, five replay, six rollout and two integration-mask tests. System
`python3` lacks torch and runs only the budget/replay tests; use cudaPy for the
complete suite. Tests cover chronological admission, fixed-cost overspend,
causal replay/resume, predecessor weighting and detach, recursive gradients,
padding and loss equivalence. They do not prove serving correctness.

## Replay sampler pilot

Source: `replay_pilot.json`; metadata-only cached train11 lengths, seed 17,
eight math records, eight code, eight disjoint returning math records. All three
policies sampled 11,776 loss-token references (512 at each nonempty step); the
empty first step reported a 512-token shortfall.

| Replay policy | Duplicate draws | Mean per-step multiplicity ESS |
| --- | ---: | ---: |
| Uniform recency/reservoir mixture | 2,526 | 350.87 |
| Age scale 4 | 3,254 | 306.79 |
| Age scale 16 | 2,669 | 341.89 |

These are sampling diagnostics. Equal references do not imply equal training
compute; full causal context and duplicate loss multiplicities still need explicit
masks when integrated into the E11 whole-sequence trainer.

## GPU rollout smoke

The first persisted run, `results/rollout_gpu_h1_uniform_s0_steps2_v1.json`, uses
two full-head AdamW steps, horizon 1, uniform loss, seed 0, cached
`sharegpt_train` records 19 and 26, maximum sequence length 128. Both losses and
gradients were finite. Recorded update-region times were 2.017 s and 0.049 s;
these exclude loading, batch preparation, zeroing and development evaluation,
and contain cold-start effects. They cannot estimate serving throughput.

The four fixed `sharegpt_val` development records provide pre-update frozen
checkpoint diagnostics and post-update diagnostics. This tiny run shows no
improvement claim: several development losses increased. Neither the before
checkpoint diagnostic nor token top-1 accuracy is an independent prequential
frozen serving baseline or greedy prefix acceptance measurement.

## Independent review and remaining work

The trainer keeps teacher-forced tokens and recursively predicted features; it
is an accepted-path surrogate, not actual on-policy token rollout training.
Uniform weighting is implemented; frozen pre-update diagnostics exist. The cached integration pilot below adds a frozen scoring control, causal
per-record score-before-train stream and masked replay. Actual live serving, an
integrated controller and complete serving timers remain necessary for the main
hypothesis. Train and development pools are distinct named cache splits;
near-duplicate and source-conversation independence remain unaudited. No sealed
confirmation pool was evaluated by these pilots.

Review requested and the rollout runner added explicit training-split protection,
clear raw-versus-normalized weight documentation and timing labels. Single-sequence batches avoid padding in
the current pilot; future batching must pass validity and per-position loss masks.
Compare horizon/mode arms at both matched update counts and measured compute,
retain optimizer state consistently, and treat all repeated dev observations as
exploratory. See `DESIGN.md` for locked confirmation requirements.

The new cached integration runner was independently reviewed: it scores stream
records before updates, samples only earlier replay references, regenerates full
recursive contexts, preserves repeated selected positions and weights each source
loss by its selected-token multiplicity. The two integration-mask tests passed.
This verifies loss-selection plumbing, not actual live decoding correctness.

## Six-arm bounded GPU smoke (v2)

All six horizon × loss arms completed two training steps on the same two cached
training records (seed 0). All losses/gradient norms were finite. Response-token
weighted depth-4 top-1 accuracy over four fixed development records (129 response
positions) started at 0.1860:

| Training horizon | Uniform after | Reach after |
| --- | ---: | ---: |
| 1 | 0.1628 | 0.1628 |
| 2 | 0.4109 | 0.3953 |
| 4 | 0.3798 | 0.3643 |

Horizon-1 reach weights correctly equal uniform weights. In this tiny diagnostic,
reach did not outperform uniform at horizons 2 or 4. The table is teacher-forced
token accuracy, not prefix acceptance. No uncertainty estimate or quality claim
is supported by two steps, one seed and these selected short development records.
Per-run synchronized update-region totals were 0.543–0.623 s; pilot totals
including development scoring and batching were 1.238–1.445 s, excluding loading.
Timing is hardware/cache/warmup sensitive and does not measure generation.
Sources: `results/rollout_gpu_h{1,2,4}_{uniform,reach}_s0_steps2_v2.json`.

## Cached causal integration pilot

Source: `online_pilot.json`, seed 19, three math → three code → three disjoint
returning math records, nine rank-8 single-LoRA updates from T1k12, horizon 2.
This runner uses a different checkpoint/update parameterization from the full-head
six-arm smoke above; its numbers must not be compared across runners.

Token-weighted pre-update stream diagnostics over the same 1,025 response positions:

| Arm | Teacher-greedy top-1 | Uniform training-surrogate loss | Selected training loss tokens | Full context tokens |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 0.73561 | 1.066440 | 0 | 0 |
| Current only, matched tokens | 0.73756 | 1.066283 | 272 | 1,802 |
| Uniform replay mixture | 0.73463 | 1.066439 | 272 | 7,311 |
| Age-weighted replay mixture | 0.73854 | 1.066258 | 272 | 5,708 |

Each adaptive arm uses 16 current loss draws initially, then 32 total draws per
update: current-only allocates all to current, replay arms split 16/16. There are
nine optimizer steps each and persistent Adam state. Context preservation makes
compute unequal despite identical selected loss-token counts; replay visits many
more context tokens. Recorded update-region totals are 0.711 s, 0.975 s and
0.713 s respectively; totals including per-step stream/dev scoring are 1.070 s,
1.353 s and 1.146 s. These are cache diagnostic timings, exclude setup and final
evaluation, and are not serving throughput.

Changes are only a few token agreements in one short seed. This supports successful
causal/masked training plumbing, not a replay-quality improvement. The repeated
development diagnostics use only one math and one code prompt; they are exploratory
and offer no independent confirmation. Frozen and adaptive arms share the same
initial diagnostics. No controller/payback estimator was integrated in this run.

Run provenance is recorded in `online_pilot_provenance.json`. Uniform replay
processed 4.06× and age-weighted replay 3.17× the current-only context tokens.
The next design decision is to budget full context work and reuse/group contexts
before testing whether replay can improve throughput. Matching selected losses
alone hides this overhead. No further pilots are needed to establish that
implementation requirement; the next experiment should first fix its compute
comparison, then use the preregistered multi-seed heldout protocol.
