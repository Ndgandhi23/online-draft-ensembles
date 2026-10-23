# Experiment 5: generalist + self-discovered specialists, routed by verification loss, on broad data

Pre-registered 2026-10-23, before any E5 result.

## Why

| Finding | Source |
|---|---|
| Self-specialization pays only when experts are trained on **different data**. BTX specialists route perfectly on their own domains. | E2 |
| Every arm fine-tuned on narrow data loses 2–3 points on unseen MBPP. | E2 |
| BTX with oracle routing (specialists in-domain, the untouched generalist out-of-domain) gets the best of both. The learned router never falls back to the generalist, because it never saw out-of-domain data. | E2 |
| Loss-based request routing works without labels. | E4 |
| Fine-tuning and test data were too narrow; claims need broad data. | User |

**Hypothesis.** A generalist, plus specialists discovered without labels from broad data, plus label-free per-request routing by the loss on the first verified tokens, gives specialist gains where they apply. It falls back to the generalist elsewhere, so it does not pay the narrow-fine-tune generalization penalty. This is the "self-specialization for widespread coverage" intuition, with an explicit escape hatch.

## Data (broad cache, `01_cache.py --sets ...`)

- **Train:** `sharegpt_train` (3000 first-turn prompts). Val is `sharegpt_val` (300).
- **Held-out eval (8 sets):**
  - the EAGLE suite: `mtbench`, `humaneval`, `alpaca`, `cnndm`, `nq`;
  - our earlier sets: `gsm_test`, `spider`, `mbpp`.
- None of the eval prompts are used for training, clustering or tuning.

## Arms (FFN-only on cached features, like E2)

| Arm | What | Training steps | Serving compute |
|---|---|---|---|
| B0 | public EAGLE head (trained by the authors on ShareGPT, fp16 teacher) | 0 | 1× |
| D1b | dense FFN fine-tuned on sharegpt_train | S | 1× |
| D1b-long | D1b trained for 2S steps (equal-training-compute control for the specialists) | 2S | 1× |
| SPk (k = 1..K, K = 4) | specialists: start from D1b, fine-tune on cluster k only, with S·n_k/n steps (total S) | S + S | 1× each |
| **GS-loss** (ours) | candidates {B0, D1b, SP1..SPK}; per request, score the first m = 16 response positions under D1b (counted as D1b), compute T1 loss under every candidate on those positions, serve the rest with the lowest-loss candidate | 2S total | 1× plus routing overhead |
| GS-centroid | same candidates; route by nearest cluster centroid of the request embedding, with fallback to B0 when the distance exceeds the 95th percentile of train distances | 2S | 1× plus a small overhead |
| G-only-loss | candidates {B0, D1b} only, loss routing (isolates the value of fallback from the value of specialists) | S | 1× plus overhead |
| ORACLE-req | the per-request best candidate by full-request coverage@1 (upper bound) | 2S | — |

**Clustering.** The request embedding is the mean `ffn_in` over its first 16 response positions. Fit k-means with K = 4 on sharegpt_train embeddings. K is fixed in advance; K = 8 is a secondary run.

**S** is 6 epochs over sharegpt_train at bs 512, with lr and schedule as in E2.

## Metrics

- Coverage@1/2/4 per eval set, and the **macro average** over the 8 eval sets.
- Paired bootstrap over prompts, 95% CI.
- Routing distribution, eval-set × candidate, and the MI between the dataset label and the chosen candidate (do specialists match tasks without labels?).
- Routing overhead: (K+2) candidate forwards on m positions per request, as a fraction of the request's FFN compute.
- Training compute.

## Hypotheses and rules

| | Hypothesis | Rule |
|---|---|---|
| **H5.1** | Broad fine-tuning helps over EAGLE | D1b − B0 macro coverage@2 ≥ +0.5 points, CI > 0 |
| **H5.2** | Broad fine-tuning generalizes (the user's concern) | D1b is not worse than B0 by more than 0.5 points at N=2 on any eval set |
| **H5.3 (main)** | Generalist + specialists + loss routing wins at equal training compute | GS-loss − D1b-long macro coverage@2 ≥ +0.5 points with CI > 0, **and** GS-loss ≥ B0 − 0.5 on every eval set |
| **H5.4** | Specialization emerges without labels | dataset–candidate MI ≥ 0.3 bits on the eval sets, and the specialists, not B0 or D1b, are chosen on at least 30% of requests |

Secondary comparisons:
- GS-loss vs GS-centroid (is loss-based routing needed?);
- GS-loss vs G-only-loss (do specialists add anything beyond fallback?);
- the gap to ORACLE-req.

**Stated prior.**
- H5.1 passes: our 4-bit teacher's own responses differ from the fp16 ShareGPT data B0 was trained on.
- H5.2 is uncertain.
- H5.3 is a small effect, about +0.3–1.0 points.
- H5.4 is plausible for code, summarization and math.

## Limits

- Coverage is one step.
- FFN-only adaptation.
- Single-turn prompts.
- 4-bit teacher.
- Loss routing needs the first m verified tokens: those are drafted by D1b, and their scoring is counted under D1b.
