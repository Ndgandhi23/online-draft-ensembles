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

## Result (2026-10-23): H5.1–H5.3 FAIL, H5.4 PASS. The cause is overfitting, a flaw in my design.

Full tables are in `results/e5_report.txt`; the figure is `results/fig_e5.png`.

**Macro coverage@2 over the 8 held-out sets, difference vs B0 (95% CI):**

| Method | vs B0 |
|---|---|
| D1b | −0.66 [−0.77, −0.55] |
| D1b-long | −1.20 |
| GS-loss | −0.68 |
| G-only-loss | −0.43 |
| GS-centroid | −0.97 |
| ORACLE-req | +0.67 |

**Hypotheses:**
- **H5.1 fails.** D1b is below B0.
- **H5.2 fails.** D1b is more than 0.5 points below B0 on 5 of the 8 sets (CNN/DM −1.53, Alpaca −0.95, NQ −0.94, MT-Bench −0.89, GSM −0.76).
- **H5.3 fails.** GS-loss − D1b-long is +0.53, but only because D1b-long overfits more; GS-loss stays below B0.
- **H5.4 passes.**
  - Dataset–candidate MI is 0.92 bits, and 49% of requests go to specialists.
  - The code cluster's specialist takes HumanEval (98%) and MBPP (95%).
  - CNN/DM and NQ mostly fall back to B0.

**Root cause.** The training budget from E2 (6 epochs, lr 5e-5) was carried over without validation. On 3000 ShareGPT prompts it memorises the data: train cov@1 is 96.4%, val is 75.1%, against B0's 76.3. B0 itself was trained by the EAGLE authors on about 68k ShareGPT conversations, so it is a strong broad generalist.

**What holds up:**
- Specialization emerges without labels.
- Loss routing beats centroid routing by 0.29 points.
- The generalist fallback alone is the best non-oracle method.
- Per-request selection has headroom: the oracle is +0.67 over B0, though that bound is loose because the oracle selects on the same noisy hits it is scored on.

**Cost.** Loss routing with 6 candidates × 16 positions adds 85% FFN compute on these short responses, which is too much.

## Revision E5r (declared 2026-10-23, after E5, before any E5r result)

**Training changes:**
- D1b and every specialist are trained with **early stopping on sharegpt_val**: an lr grid of {1e-5, 3e-5}, at most 2 epochs, evaluating every 0.25 epoch and keeping the best.
- Specialists start from whichever of B0 and the best D1b scores higher on val.
- Each specialist is early-stopped on the members of its cluster in sharegpt_val, assigned by centroid. A specialist that does not beat its initialisation on its own val cluster is dropped (self-pruning).

**Routing changes:**
- Routing is tested with m ∈ {8, 16}.
- A cheaper "two-stage" router is added: a centroid shortlist of the top-2 specialists plus B0, followed by loss routing over only those.

**Rules:** H5.1–H5.4 are unchanged, except that D1b-long is replaced by the best single model on val.

**What a failure would mean:** if no fine-tuned model beats B0 on val, then broad fine-tuning cannot beat EAGLE's own training at this data scale. Specialists built from B0 plus the generalist fallback is then the only route left, and it is tested regardless.

## E5r result (2026-10-23): broad fine-tuning cannot beat EAGLE's own head at this scale

Full tables are in `results/e5r_report.txt`; the figure is `results/fig_e5r.png`.

**Early stopping:**
- The best broad fine-tune, D1b* (lr 1e-5, 1 epoch), scores val cov@1 76.08, below B0's 76.31. So INIT = B0.
- Only 2 of the 4 specialists built from B0 survive pruning (SP1, and SP4 for code), each at +0.23 on its own val cluster.

**Hypotheses:**

| Hypothesis | Verdict | Detail |
|---|---|---|
| H5.1 | FAIL | D1b* − B0 = +0.03 |
| H5.2 | PASS | no set below −0.5; worst is Alpaca at −0.32 |
| H5.3 | FAIL | the variant chosen on val, GS-centroid, is −0.05 vs B0 |
| H5.4 | FAIL for GS-centroid | specialist share 22%. The loss-routed variants would pass (MI 0.47–0.73 bits, share 36–50%) |

- Specialists add nothing beyond the fallback: GS-loss vs G-only is −0.01.
- ORACLE-req is +0.93 over B0, but that number is selection-biased.

**Conclusion.** The large narrow-domain gains in E2 and E3 were in-domain effects: fine-tuning on GSM/Spider and testing on GSM/Spider. On broad data, FFN-only fine-tuning on 3000 prompts cannot beat the public EAGLE head (trained by the EAGLE authors on about 68k conversations). Label-free specialization does emerge (code requests go to the code specialist), but the specialists are barely better than the generalist.

**Next steps:**
1. An honest split-half check of the per-request oracle. The candidate is selected on the first half of each request and scored on the second half.
2. **E6:** multi-step acceptance length (τ), the metric the EAGLE paper reports. One-step coverage is near its ceiling for B0, and errors compound with depth, which is where diversity might matter.

## Split-half check (2026-10-23): no real per-request routing headroom

The oracle is selection-biased because it picks the best candidate per request using the same tokens it is scored on. This check makes the choice on one half of each request and scores it on the other half. All figures are macro coverage@2 relative to B0.

| Selector | Gain vs B0 |
|---|---|
| ORACLE-req (biased) | +0.92 |
| Split-half, choice by coverage | −0.05 [−0.12, +0.02] |
| Split-half, choice by loss | +0.00 [−0.07, +0.08] |
| Choice made on the first 16 positions | −0.10 [−0.15, −0.05] |

- The choice made on one half matches the choice made on the other on only 30–37% of requests. Picking at random would match 25% of the time.
- So the oracle's apparent +0.9 is selection bias. Among these near-identical candidates, routing per request has nothing real to exploit. Full tables are in `results/e5r_splithalf.txt`.
