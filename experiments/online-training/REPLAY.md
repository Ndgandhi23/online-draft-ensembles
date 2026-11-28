# Causal replay integration

`replay.py` is a CPU-only reference sampler, not an integrated EAGLE trainer. Its default mixture draws 50% from a recent token FIFO and 50% from a token-uniform Algorithm-R reservoir. Both capacities count loss-token references. Sampling uses replacement; overlap between the two memories can yield duplicates. Optional exponential weighting uses stream-step age (`age_scale`), not wall-clock age. A missing component falls back to the other. Empty eligible memory reports the entire budget as a shortfall; every nonempty eligible memory returns exactly the requested loss-token count.

## Trainer lifecycle

For stream batch at step `t`:

1. Serve and evaluate the batch using the model available before its update. Log the pre-update metrics.
2. Call `sample(budget, before_step=t, model_version=current_version)`. Every returned reference has `step < t`, even if a caller mistakenly ingested a future batch. Only previously served records belong in replay storage.
3. Resolve references to stored frozen teacher anchors and token sequences. Restore sufficient causal context for each selected loss position. Recompute recursive draft features with the current draft. Train using explicit loss masks so exactly the requested replay positions contribute; repeated draws count repeatedly. Combine with the current batch according to the preregistered current/replay budget.
4. Ingest the just-served records after the update and advance the stream step. Record the version that actually produced any cached draft features, rather than assigning the new version to old features.
5. Checkpoint sampler `state_dict()`, stream cursor, record-to-anchor mapping, model, optimizer, and all trainer RNG states together. Restore the sampler with `from_state_dict()`; JSON round trips preserve its RNG state.

`TokenRef.offset` indexes the caller's eligible loss positions. In the metadata pilot these are response positions; their teacher-anchor index is cached `lo + offset`. Use a unique record occurrence ID, including repeated-stream occurrence if needed. The sampler retains references, so the caller must retain all referenced source data and verify that restored source identities match.

Existing `e11b_stream.py:run_arm` already scores before `arm.update`; `Single.update` already samples before inserting. Replace its sequence-count selection only after implementing the context restoration and masking above. Its current `train_on` replans whole sequences for a fixed number of steps, so appending sampled sequences alone does not honor exact replay loss-token budgets.

## Staleness and budget limits

Frozen teacher anchors do not become stale when draft parameters change. Keep `max_version_lag=None` for teacher-only replay. Cached recursive **draft** rollout features can become stale; regenerate those features on each update. Optional model-version lag eligibility is an exploratory diagnostic proxy for that phenomenon, not a measurement of feature drift or a justified primary filtering rule. Records from a future version are ineligible.

Equal sampled loss-token budgets do not imply equal FLOPs or wall time: causal context lengths, repeated contexts, padding, rollout depth, and optimizer steps differ. A real comparison must separately constrain or report these costs. Sampling statistics include requested and actual tokens, shortfall, unique and duplicated token positions, and multiplicity ESS `N² / sum(count²)`. This ESS describes replay duplication, not an estimate of gradient independence.

## Verification and bounded pilot

Run unit tests:

```bash
python3 -m unittest discover -s experiments/online-training -p test_replay.py -v
```

Run the local metadata pilot (uses existing cache only):

```bash
/common/home/djk255/miniforge3/envs/cudaPy/bin/python experiments/online-training/pilot_replay.py
```

`replay_pilot.json` records a seed-17 stream of eight cached math records, eight code records, then eight disjoint returning math records. It reads response lengths from `gsm_train11_meta.pt` and `code_train11_meta.pt`, with no feature tensors or model weights loaded. All three policies draw 512 replay tokens at each of the 23 nonempty steps, totaling **11,776** tokens each. Step zero explicitly reports a 512-token shortfall.

| Policy | Total replay tokens | Duplicate tokens | Mean per-step multiplicity ESS |
|---|---:|---:|---:|
| Uniform mixture | 11,776 | 2,526 | 350.87 |
| Age scale 4 | 11,776 | 3,254 | 306.79 |
| Age scale 16 | 11,776 | 2,669 | 341.89 |

Five unit tests pass, including chronological exclusion, bounded capacities, exact budgets, empty/zero cases, version filtering, and deterministic resume through continued reservoir insertions. The pilot validates causal sampling and budget accounting on real cached lengths. It measures no model adaptation, acceptance, tau, throughput, or training FLOPs and supports no claim of replay quality improvement.
