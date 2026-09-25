# Paper checklist: online draft ensembles for speculative decoding

Everything the paper needs, grouped by what it proves. Work top to bottom: the gates in section 1 decide whether the rest is worth building.

Status as of 2026-09-23. Numbers marked "measured" come from our Ens-EAGLE reproduction (Vicuna-7B-v1.3, 3 EAGLE heads, Appendix B.10 config, 100 rounds, GSM8K stream and GSM8K-to-Spider switch stream).

## The claim the paper must support

> Complementary draft training: drafts trained so each one covers the tokens the others get rejected on, combined through their predictions, speed up speculative decoding more than independently trained drafts or one strong single draft at equal compute. The same objective works online, where rejection feedback is free and it fixes the Ens-EAGLE collapse.

Headline: the offline method. Extension: the online version. Every item below either supports those sentences or rules out a way they could be wrong.

Novelty caution (updated after the 2026-09-23 prior-art sweep): SpecInfer (arXiv 2305.09781, ASPLOS 2024) already did a basic offline version, "collective boost-tuning": fine-tune small drafts one after another, each on the prompts the earlier ones got wrong, and merge their candidates into one tree. The claim can't be "first". It has to be: token-level instead of prompt-level, soft weighting instead of hard filtering, on modern draft heads, with an equal-compute comparison SpecInfer never ran. Also cite boosting, negative correlation learning, and token-level LM boosting (EnsemW2S, arXiv 2505.21959).

## 0. Offline gates (the headline; run before the online work)

| Gate | Question | Pass | Fail → |
|---|---|---|---|
| O1 | Train N drafts independently vs N drafts with the complementary objective, same target and data. Do the complementary drafts fail in more different places? | Lower rejection overlap and a higher perfect-routing ceiling than the independent cohort | The objective doesn't create useful diversity. Stop here. |
| O2 | Combined by prediction (routing, mixing or shared tree), does the complementary cohort beat the independent cohort? | Higher accepted length and tokens per second | The diversity isn't the kind that combining can use. |
| O3 | Does it beat one strong single draft given the cohort's total training compute? | Wins on wall-clock tokens per second | No full paper. Fall back to the workshop analysis (section 11). |

- [ ] Pick the draft architecture (EAGLE-3 preferred; EAGLE-1 if EAGLE-3 is too costly)
- [ ] Define the complementary objective precisely: how "rejected by the others" becomes a per-token weight, and whether it's sequential (boosting-style) or joint
- [ ] Independent-cohort baseline with the same N, data and steps
- [ ] Equal-compute single draft (N× the training steps)
- [ ] SpecInfer-style prompt-level boost-tuning (hard filtering of whole prompts) on the same drafts: the direct baseline for the token-level claim
- [ ] D²SD (arXiv 2606.04446): a second drafter aimed at the first one's rejection points, but only at inference, with no complementary training

## 1. Online gates (the extension)

These decide the online section. Each one can remove that section.

| Gate | Question | Pass | Fail → |
|---|---|---|---|
| G1 | Upstream's own Vicuna+GSM8K settings (learning rates 5e-4, 1e-3, 1e-1; 1 epoch/round): do the heads trade the lead? | The leading head changes across rounds, or per-head acceptance stays within a few points | Learning-rate diversity isn't enough. The paper must build diversity on purpose (section 4). |
| G2 | Offline replay on saved logs: what does combining predictions gain over weight averaging? | Clearly above the merged head, measured in acceptance on the same positions | Combining predictions doesn't help on learning-rate cohorts. Test on a diversified cohort before going further. |
| G3 | A diversified cohort (different data or divergences): what is the perfect-routing ceiling? | Well above the measured +6% | Critique 2 holds. Drop to the workshop version (section 11). |
| G4 | Equal-compute single draft vs the ensemble, on wall-clock tokens per second | Ensemble wins | No full paper. Workshop version only. |

- [ ] G1: Amarel jobs 61798528 (GSM8K) and 61798529 (switch) running since 2026-09-23. Read `rounds.csv` when done.
- [ ] G2: replay script over saved per-position arrays (rounds 1, 25, 50, 75, 99, both streams)
- [ ] G3: needs a trained diversified cohort (section 4)
- [ ] G4: needs the baselines in section 3

### Measured so far

| Quantity | Value | Source |
|---|---|---|
| Rounds where head 3 (highest learning rate) leads | 99 of 100, both streams | measured, B.10 run |
| Hedge weight on head 3 | 0.946 at round 1, 0.999 at round 2 | measured |
| Perfect per-position routing vs best head, round 99 GSM8K | 0.546 vs 0.517 (about +6%, 4–9% across rounds) | measured |
| Positions where head 3 fails and another head succeeds | 1.3–3.8% | measured |
| Acceptance at the domain switch | 0.471 → 0.011, all heads | measured |

## 2. Reading (full papers, not abstracts)

The prior-art checks so far used abstracts only. Before writing related work or claiming novelty, read these in full.

### Closest to the method

- [ ] SpecInfer (2305.09781, arXiv version 1 section 3.1, and the ASPLOS 2024 version): collective boost-tuning, the direct precedent
- [ ] D²SD (2606.04446): a second drafter covering the first one's likely rejection points

- [ ] OnlineSPEC / Ens-EAGLE (2603.12617): the baseline system
- [ ] TAPS (2603.27027): drafts trained on different data; routing vs weight averaging vs merged trees
- [ ] TABED (2601.20357): online-weighted ensemble of drafts, training-free
- [ ] TreeGraft (2608.26112): several drafters building one shared tree
- [ ] WhiFlash (2606.07710): per-token routing between different kinds of drafter

### Single-draft online training (the baselines to beat)

- [ ] Test-Time Speculation (2605.09329)
- [ ] Draft-OPD (2605.29343)
- [ ] Aurora (2602.06932)
- [ ] DVI (2510.05421)
- [ ] Online Speculative Decoding (2310.07177)

### Draft selection among fixed drafts

- [ ] Not-a-Bandit (2510.20064): scoring every draft without extra target calls
- [ ] MetaSD (2604.05417)
- [ ] BanditSpec (2505.15141)

### Verifying several drafts at once

- [ ] Towards Optimal Multi-draft Speculative Decoding (2502.18779)
- [ ] SpecHub (2411.05289)

### Online learning theory

- [ ] Ader, "Adaptive Online Learning in Dynamic Environments" (1810.10815): what Ens-EAGLE is built on
- [ ] "Efficient Methods for Non-stationary Online Learning" (2309.08911): one gradient per round
- [ ] "Follow the leader if you can, hedge if you must" (1301.0534): AdaHedge and FlipFlop

### Training losses built around acceptance (plug-ins, not contributions)

- [ ] VAT (2608.30135), Acceptance-Aware Training (2609.24150), LK Losses (2602.23881)

### Ensemble diversity in general machine learning (reviewers will raise these)

- [ ] Boosting: AdaBoost and gradient boosting, the "train on what the others get wrong" lineage
- [ ] Negative correlation learning (Liu and Yao): training ensemble members jointly to disagree
- [ ] D-BAT, "Agree to Disagree" (2202.04414): training models to disagree where it's useful (the PDF is already in `../student-multiplicity/student-knowledge-uncertainty/papers/`)

### Novelty re-check

- [ ] Re-run the arXiv and Semantic Scholar searches right before committing. The field moves monthly.
- [ ] Specifically search: online drafts trained to cover each other's failures; online drafts combined by prediction. Both were unclaimed on 2026-09-23.

## 3. Baselines

Every row runs on the same target, draft architecture, streams and hardware.

| # | Baseline | Why a reviewer needs it | Status |
|---|---|---|---|
| B1 | Frozen draft (no online training) | Floor | [ ] |
| B2 | Single online draft, tuned learning rate (upstream's best for Vicuna+GSM8K is 1e-2, 1 epoch) | The main competitor | [ ] |
| B3 | Single online draft with 3× the training steps | Equal-compute comparison (gate G4) | [ ] |
| B4 | Single draft with a learning-rate-free optimizer (Prodigy or Schedule-Free) | Tests whether an ensemble over learning rates is needed at all | [ ] |
| B5 | Ens-EAGLE, upstream script config (`pipeline_hedge.py`, temperature 1.2, grid 5e-4/1e-3/1e-1, 1 epoch) | What upstream actually runs | [ ] |
| B6 | Ens-EAGLE, paper B.10 config (`pipeline_ens.py`, ε = 10, grid 3e-5/6e-5/1.2e-4, 5 epochs) | What the paper describes | [x] done (both streams) |
| B7 | Ens-EAGLE, tuned: warm-up restart removed, grid that brackets the best rate | Shows we beat a fair version, not a broken one | [ ] |
| B8 | One strong single-draft online method from the literature (TTS or Draft-OPD) | Current state of the art for online drafts | [ ] |

## 4. Method components

Build each separately so the ablations (section 7) can remove them one at a time.

### Diversity: make the drafts fail in different places

- [ ] Option D1: each draft sees a different slice or domain of the stream
- [ ] Option D2: each draft trained with a different divergence (forward KL, reverse KL, JSD, TVD)
- [ ] Option D3: each draft upweights positions where the others are rejected (the unclaimed idea)
- [ ] Measure for each: perfect-routing ceiling, share of positions where each draft is closest, rejection overlap against a chance floor

### Combination: use predictions, not averaged weights

- [ ] Option C1: per-token routing (confidence-based; TAPS reports it beats entropy-based routing)
- [ ] Option C2: weighted mixture of the drafts' token distributions
- [ ] Option C3: all drafts contribute candidates to one shared tree
- [ ] Measure for each: acceptance length and the extra drafting time it adds

### Meta-learner: keep the weights from going all-or-nothing

- [ ] Replace Hedge on cumulative loss (ε = 10) with AdaHedge/FlipFlop, or a windowed/discounted loss
- [ ] Weight drafts by acceptance, not training loss (Not-a-Bandit shows every draft can be scored for free)
- [ ] Measure: weight entropy over rounds, and recovery after the domain switch

### Cost: close the 3× training gap

- [ ] Option K1: one-gradient-per-round update (theory assumes convex losses; test whether it holds for draft heads)
- [ ] Option K2: heads share most parameters (shared trunk, separate small parts)
- [ ] Option K3: fall back to one head while one draft dominates, as FlipFlop does
- [ ] Measure: GPU-seconds of training per round, per method

## 5. Experimental setups

| Axis | Minimum (workshop) | Full paper |
|---|---|---|
| Target model | Vicuna-7B-v1.3 | plus one current model (Qwen3-8B or Llama-3.1-8B) |
| Draft architecture | EAGLE-1 heads | plus EAGLE-3 (upstream ships `pipeline_eagle3_ens.py`, not yet tested) |
| Streams | GSM8K; GSM8K → Spider switch | plus code_search, finance (upstream's four), and one gradually drifting mixed stream |
| Seeds | 1 | 3, with spread reported |
| Decoding | greedy | greedy plus sampling at temperature 1 |

- [ ] Check `pipeline_eagle3_ens.py` runs before planning around it
- [ ] Build the gradually drifting stream (a realistic shift, not only a hard cut)
- [ ] Decide on seeds before running, not after

## 6. Metrics (report all of them for every method)

| Metric | Why |
|---|---|
| Wall-clock tokens per second | The number that matters. Acceptance alone doesn't reliably predict speedup (Aurora). |
| Mean accepted length per verification step | Standard in the literature |
| Training GPU-seconds per round | Equal-compute comparison |
| Drafting overhead per step | Cost of running several drafts |
| Per-draft acceptance per round | Shows whether the ensemble is doing anything |
| Meta-learner weight entropy per round | Shows whether weights collapse |
| Perfect-routing ceiling per round | Upper bound on any combination method |
| Recovery time after the domain switch | Rounds until acceptance returns to its pre-switch level |

## 7. Ablations

- [ ] Full method minus diversity (drafts differ only by learning rate)
- [ ] Full method minus prediction combination (back to weight averaging)
- [ ] Full method minus the new meta-learner (back to Hedge, ε = 10)
- [ ] Full method minus cost reduction (3× training)
- [ ] Number of drafts: 2, 3, 4
- [ ] Round size (chunk 40 vs smaller and larger)

## 8. Figures and tables

- [ ] Figure 1: per-draft acceptance over rounds for Ens-EAGLE (the collapse) next to the proposed method
- [ ] Figure 2: meta-learner weights over rounds, both methods, with the domain switch marked
- [ ] Figure 3: tokens per second vs training compute (the equal-compute frontier)
- [ ] Table 1: main results, all baselines × all streams, tokens per second and accepted length
- [ ] Table 2: ablations
- [ ] Table 3: routing ceiling and draft-disagreement statistics for each diversity option

## 9. Reproducibility

- [ ] Every run launched from a config file, not hand-typed flags
- [ ] Record git hash, config, GPU type and seed in every results folder
- [ ] Keep upstream code unmodified; all changes in our own files
- [ ] Release code and configs with the paper
- [ ] Note that upstream ships two ensemble versions and a learning-rate grid that differs from its paper; state which one each baseline uses

## 10. Compute and infrastructure

| Item | Status (2026-09-23) |
|---|---|
| TraceAI | Unusable. GPUs 0–3 dead; CUDA fails to start on the whole node. Needs an admin reset. |
| Amarel | Working. A100 40GB, L40S 48GB, RTX 3090 24GB. The measurement step may not fit on 24GB. |
| Disk | TraceAI `/common/users` quota ~100GB, 65GB used. Amarel `/scratch` separate. Each 100-round run peaks near 21GB. |
| Budget | A B.10 run took ~2.5 hours per 25 rounds on an A100 with measurement enabled. |

- [ ] Ask the TraceAI admin to reset the GPUs
- [ ] Add an A100/L40S-only constraint to the Amarel launcher if the 3090 runs out of memory
- [ ] Estimate total GPU-hours for sections 3–7 before starting them

## 11. Fallback: the workshop version

If gate G3 or G4 fails, the paper becomes an analysis of why online draft ensembles degenerate and when they can pay. It needs only:

- [ ] B5, B6, B7 (the three Ens-EAGLE configurations)
- [ ] B2 and B3 (single draft, normal and equal compute)
- [ ] Gates G1–G3 results, reported as findings
- [ ] Figures 1 and 2
- [ ] The two causes of collapse, stated with evidence: a learning-rate grid below the optimum with a warm-up that restarts every round, and Hedge on unbounded cumulative loss
- [ ] Cite AdaHedge/FlipFlop and Fixed Share for the fix. Don't claim it as new.

## 12. Writing

- [ ] One-sentence claim, fixed before writing (top of this file)
- [ ] Map each claim in the paper to the table or figure that supports it
- [ ] Related work in four parts: online draft training, draft selection, verifying several drafts, online learning theory
- [ ] Limitations section: one target family, the artificial switch stream if it's still the main shift, whatever the cost results show
- [ ] Pick a venue and deadline, then work backwards from it
