# Synthesis: draft diversity and self-specialization for EAGLE speculative decoding (experiments 1–8)

Last updated 2026-10-24 (through E10). Each experiment's pre-registered design and results are in `experiment*.md` and `roadmap.md`, and the numbers are in `results/`. Setup throughout:

- Vicuna-7B-v1.3 teacher in 4-bit; EAGLE-1 head; greedy decoding.
- 8 held-out eval sets: MT-Bench, HumanEval, Alpaca, CNN/DM, NQ, GSM8K, Spider, MBPP.
- Two metrics:
  - **coverage@N**: one-step top-N contains the teacher token;
  - **τ**: tokens accepted per cycle, from an exact tree simulator validated against the EAGLE-1 paper (MT-Bench 3.71 vs 3.94, HumanEval 4.28 vs 4.29, GSM8K 3.88 vs 4.00).

## The question

The user's intuition: drafts that **self-specialize** (MoE experts, an ensemble, routed adapters) should together cover more of the target's tokens than one draft's top-N, especially across many tasks and at uncertain positions.

## What we found

| # | Test | Result |
|---|---|---|
| 1 | MoEfied EAGLE FFN, K=3 forced-diverse routes vs dense top-N | Fail. Splitting the FFN costs per-pass quality; learned routes collapse to clones. |
| E0 | Do differently trained drafts miss different tokens (one step)? | No. Union gain ≤ 0.4 points; a perfect selector gains only 1–2. |
| E1 | More FFN capacity? | No gain (2× wide = B1). |
| E2 | Upcycled MoE and BTX on multi-domain data | Pooled routes = deep ensemble. Upcycled experts don't specialize (MI 0.01 bits). BTX specializes by domain, but specialists hurt unseen domains. |
| E3 | Drafts reading different teacher layers | They do decorrelate errors, but each is much weaker, so pooling loses. |
| E4 | Online self-specializing LoRA adapters (narrow streams) | Online helps +1.2 points of coverage; there is no forgetting at this scale, so multi-adapter = single adapter. |
| E4a | Confidence-aware combiner | Recovers ≤ 17% of oracle headroom; that headroom is selection noise. |
| E5/E5r | Broad data (ShareGPT): fine-tuning, label-free specialists, loss routing | Overfits at first. With early stopping it only ties EAGLE B0. Specialization emerges (code requests → code specialist) but brings ≈ 0. A split-half check shows per-request routing headroom is selection bias. |
| E6 | Exact τ simulator; complementarity by depth for near-clone drafts | Simulator validated. Near-clones show no complementarity at any depth. Acceptance decays 0.77 → 0.65 with depth. |
| **E7** | **Training-time test (TTT); winner-take-all (MCL) head pairs** | **TTT beats EAGLE B0: +0.055 τ (est. speedup 3.26 vs 3.22). MCL heads show the first real complementarity, growing with depth: +0.5 points at d=1 → +1.1 at d≥3, vs 0 for seeds.** A mixed tree still loses (weaker heads, 2× cost). |
| E8 | Depth-gated mixing; one-trunk LoRA-MoE MCL head | Gating adds ≤ +0.007 τ. One-trunk LoRA experts don't specialize. Complementarity of about 1 point is worth ≲ 0.02 τ. |

## Mechanism (why diversity mostly fails here)

1. **At depth 1, errors are fixed by the input.** Every draft reads the same teacher feature, so drafts miss the same tokens whatever their parameters, data or architecture (E0, E3, E5r, E6).
2. **At depth ≥ 2, errors become model-specific**, because each draft reads its own predicted features. Winner-take-all training then produces genuinely complementary heads (E7).
3. **But a single draft's own top-k already covers most of what a second draft adds.** In a fixed-size tree, about 1 point of extra coverage at depth is worth only about 0.01–0.02 τ. A second draft costs about 4 extra draft forwards (needing about +0.45 τ to break even), so multi-draft schemes cannot pay in this regime (E8).
4. **Gains from narrow fine-tuning were in-domain effects.** On broad data at 3000 prompts, nothing beats the authors' head except training-time test (E5r, E7).

## What does work

- **Training-time test on broad data:** +0.055 τ over EAGLE-1 B0, with no extra inference cost.
- The validated exact simulator, plus the broad cache, make every future idea cheap to test against EAGLE's published numbers.

## Data scale (E9): the diversity line is closed

At 4× more data (12k ShareGPT prompts):

- TTT improves further: +0.097 τ over B0, estimated speedup 3.30 vs 3.22.
- MCL complementarity does not grow: +1.24 vs +1.14 points at d=3.
- The best mixed tree still adds only +0.007 τ, at 2× draft cost.

Under the pre-registered rule, the multi-draft diversity line closes as a negative result, for the mechanism above.

## Former open variable (resolved by E9)

All specialization tests used ≤ 3000 broad prompts. Specialization could matter more with richer, more heterogeneous data. **E9** scales the ShareGPT training set about 4× and re-tests:
- T1 (TTT) scaling;
- MCL complementarity and depth-gated τ.

If complementarity does not at least double, the diversity line closes as a negative result with the mechanism above.

## E10: token-level boosting inside one draft fails

E10 upweights the tokens a TTT draft currently misses, a "cover what's missed" approach at 1× cost:

- With hard-miss weighting it only ties plain continued TTT; with focal weighting it loses (−0.014 and −0.025 τ against T1-long).
- It hurts most at depth.

**Best draft overall:** TTT with 12k prompts and 4 epochs in total, τ 3.904 vs B0 3.794 (+0.11; est. speedup 3.31 vs 3.22, +2.9%).

## E11: MoE as conditional computation under diverse data and shift (semi-online)

E11 used 7 regimes (math, sql, code, summarization, qa, multilingual, chat), a LoRA expert bank on T1-12k, and 1× serving compute.

- **Offline: no interference.**
  - One parameter-matched multitask LoRA ties per-regime experts (+0.005 τ).
  - Domain data itself is worth +0.13 macro τ over T1-12k (sql +0.38).
- **Semi-online: adaptation helps, but less than offline.**
  - A single online LoRA gains +0.054 over frozen.
  - Offline multitask gains +0.135, beating every online arm.
- **Expert banks.**
  - A regime-labelled bank beats the best single online head with replay by only +0.028, mostly on returning regimes.
  - Label-free Hedge selection over that bank nearly matches it.
  - Our prompt-embedding facility-location spawning plus Bayesian fallback did not help (≈ frozen).
- **Bootstrap-posterior novelty.** Detection of regime shifts is near chance (AUROC 0.55). Together with E12, ensemble disagreement on EAGLE heads gives no epistemic signal beyond confidence.

## Bottom line

In EAGLE-style tree drafting at matched compute:

- **What fails:**
  - Diversity among drafts, specialized or not.
  - Reweighting toward missed tokens.
- **What works:** better single-draft training at depth (training-time test) plus more data. That is known from HASS and EAGLE-3.
- **Why diversity fails:**
  - Depth-1 misses are fixed by the input every draft shares.
  - Depth-≥2 complementarity is real (about 1.2 points under winner-take-all) but is worth ≲0.02 τ in a 26-node tree.
- **Under shift (E11):** modular experts add at most about 0.03 τ over one adapted head at matched parameters. Getting the right *data* into one head (offline multitask) dominates.
