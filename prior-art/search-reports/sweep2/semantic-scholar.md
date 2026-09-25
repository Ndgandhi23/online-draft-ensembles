# Semantic Scholar prior-art report: multiple-choice drafts for speculative decoding

Source: Semantic Scholar only (bulk boolean search, title match, forward-citation snowballs). Full-text reads came from arxiv.org/html.

## Verdict

**Partly taken.** Semantic Scholar turned up no paper that trains several drafts, or several draft heads for the same position, with a joint objective of the "at least one covers the target" kind. That rules out coverage loss, oracle/min loss, winner-take-all (WTA, where only the best-matching draft gets the gradient) and multiple choice learning (MCL, the general method of training K predictors with a min-over-predictors loss). It also found no single drafter trained so that its top-k candidates jointly cover the target token.

Pieces of the idea already exist, each in a different paper:

- **Online multi-draft updates from verification feedback:** OnlineSPEC (2603.12617). It keeps several drafts but updates all of them and averages their weights with the Hedge algorithm. There is no winner-only update.
- **Mixture-likelihood training of multiple multi-token heads for speculative decoding (SD):** CP-decomposition multi-token prediction (MTP), 2410.17765. This is a soft, likelihood-based relative of relaxed WTA. The paper reports that one expert takes over and fixes it with a load-balancing loss.
- **WTA / MCL used on parallel block generation in a language model:** CONDOR (2609.06324). It is not used as an SD drafter.
- **Draft training aimed at acceptance, with one draft path:** VSD (2602.05774), EAL/WTV (2609.24150), LK losses (2602.23881).

Two quotes support the "open" reading. LK Losses (2602.23881) says: "In widely used tree-based speculative decoding methods, such as the EAGLE family, tree construction is typically implemented as a heuristic inference-time procedure on top of a pretrained drafter rather than through a different drafter training objective." In the MCL forward-citation snowballs, the only language-model papers citing SMCL, MCL-2012 or LoRA-MCL are LoRA-MCL itself, CONDOR and R-U-SURE. None of them is about SD.

## Query log

Bulk queries: 76 lines in the table below (2 hit HTTP 429 and were re-run), plus 2 title-match lookups (MCL-2012; Blockwise/Gloeckle IDs).

| Query | Hits |
|---|---|
| `+"speculative decoding" +("multiple drafts" \| "multiple draft models" \| "multi-draft")` | 46 |
| `+"speculative decoding" +("coverage" \| "hit rate" \| "recall")` | 17 |
| `+"speculative decoding" +("diverse" \| "diversity") +("draft" \| "drafter")` | 97 |
| `+"speculative decoding" +("draft tree" \| "token tree") +(training \| trained \| loss)` | 20 |
| `+"speculative decoding" +("mixture of drafters" \| "mixture of experts" \| "ensemble of drafts" \| "multiple drafters")` | 77 |
| `+"speculative decoding" +("oracle" \| "at least one")` | 15 |
| `+"speculative decoding" +("top-k" \| "top-k loss" \| "ranking loss")` | 20 |
| `+"speculative decoding" +("multiple heads" \| "draft heads" \| "multi-head")` | 19 |
| `+"speculative decoding" +("specialized drafters" \| "specialization" \| "specialize")` | 10 |
| `+"speculative decoding" +("online distillation" \| "online adaptation" \| "online learning")` | 11 |
| `+"speculative sampling" +("multiple drafts" \| "multi-draft" \| "diverse")` | 15 |
| `+"speculative decoding" +("acceptance length" \| "tree acceptance") +(objective \| loss)` | 11 |
| `+"speculative decoding" +("boosting" \| "boost")` | 44 |
| `+"speculative decoding" +("multi-hypothesis" \| "hypotheses")` | 3 |
| `+"speculative decoding" +("set-level" \| "listwise" \| "set prediction")` | 1 |
| `+"multi-token prediction" +("multiple choice" \| "winner-take-all" \| "oracle" \| "diverse")` | 16 |
| `+"multi-token prediction" +("heads" \| "head") +("speculative" \| "draft")` | 11 |
| `+"blockwise parallel decoding" ` | 4 |
| `+"parallel decoding" +("multiple choice learning" \| "winner-take-all" \| "multi-hypothesis")` | 1 |
| `+"multiple choice learning" +("language model" \| "LLM" \| "token" \| "text generation")` | 2 |
| `+"multiple choice learning" +(distillation \| "knowledge distillation")` | 2 |
| `+("winner-take-all" \| "winner-takes-all") +("language model" \| "LLM") +(heads \| ensemble \| hypotheses)` | 2 |
| `+"stochastic multiple choice learning"` | 5 |
| `+"multiple choice learning" +(ensemble \| heads) +(2023 \| transformer \| decoding)` | 1 |
| `+"oracle loss" +(ensemble \| heads \| hypotheses) +(language \| token)` | 0 |
| `+"assisted generation" +(draft \| assistant) +(multiple \| diverse \| ensemble)` | 2 |
| `+"lookahead decoding" +(multiple \| diverse)` | 5 |
| `+"speculative decoding" +("reinforcement" \| "reward") +("tree" )` | 8 |
| `+"speculative decoding" +("self-distillation" \| "knowledge distillation") +("multiple" \| "diverse" \| "tree")` | 9 |
| `+"speculative decoding" +("draft" ) +("candidate diversity" \| "diverse candidates" \| "candidate set")` | 5 |
| `+"speculative decoding" +("heterogeneous drafts" \| "multiple small models" \| "draft ensemble" \| "ensemble")` | 13 |
| `+"speculative decoding" +("routing" \| "router") +("draft" \| "drafter")` | 23 |
| `+"multiple choice learning" +("sequence" \| "autoregressive" \| "decoder")` | 6 |
| `+"speculative decoding" +("training-free" ) +("multi-draft" \| "multiple drafts")` | error (429) |
| `+"speculative decoding" +("mutual information" \| "complementary" \| "negatively correlated")` | 25 |
| `+"draft model" +("multiple choice" \| "winner-take-all" \| "coverage loss")` | 0 |
| `+"speculator" +("multiple" \| "heads") +("speculative")` | 219 |
| `+"speculative decoding" +("continual" \| "on-the-fly" \| "test-time training") +(draft)` | 19 |
| `+"speculative decoding" +("training-free") +("multi-draft" \| "multiple drafts")` | 8 |
| `+"speculative decoding" +("top-k accuracy" \| "top-k acceptance" \| "top-k hit")` | 1 |
| `+"speculative decoding" +("draft" ) +("tree-aware" \| "tree acceptance" \| "tree-based training" \| "tree loss")` | 1 |
| `+"speculative decoding" +("expected acceptance length") +(training \| loss \| objective)` | 4 |
| `+"speculative decoding" +("acceptance rate") +("loss function" \| "training objective" \| "differentiable")` | 2 |
| `+"speculative decoding" +("hard tokens" \| "difficult tokens" \| "token weighting" \| "reweighting")` | 5 |
| `+"speculative decoding" +("multiple draft heads" \| "parallel draft heads" \| "draft head ensemble")` | 1 |
| `+"speculative decoding" +("collapse" \| "redundant" \| "redundancy") +(draft \| drafts \| heads)` | 44 |
| `+"speculative decoding" +("verification feedback" \| "target feedback" \| "rejected tokens")` | 16 |
| `+"speculative decoding" +("adaptive drafter" \| "draft adaptation") +(online \| deployment)` | 6 |
| `+("drafter" \| "draft model") +("winner" \| "min-loss" \| "minimum loss" \| "best-of")` | 13507 |
| `+"multi-token prediction" +("ensemble" \| "mixture" \| "multiple hypotheses")` | 17 |
| `+"Medusa" +("heads") +("diverse" \| "diversity" \| "top-k" \| "coverage")` | 6 |
| `+("multiple choice learning" \| "winner-takes-all" \| "winner-take-all") +("transformer")` | 24 |
| `+("multi-hypothesis" \| "multiple hypotheses") +("language model" \| "token prediction" \| "next-token")` | 46 |
| `+"annealed" +("winner-takes-all" \| "winner-take-all" \| "multiple choice learning")` | 33 |
| `+"relaxed" +("winner-takes-all" \| "winner-take-all" \| "multiple choice learning")` | 20 |
| `+("mixture density" \| "mixture of softmaxes") +("speculative decoding" \| "draft")` | 5 |
| `+"speculative decoding" +("mixture of softmaxes" \| "multimodal distribution" \| "multi-modal" ) +(draft)` | 1 |
| `+"speculative decoding" +("candidate tokens" ) +("training" ) +("top" \| "multiple")` | 10 |
| `+"speculative decoding" +("recall@k" \| "top-k recall" \| "hit ratio")` | 0 |
| `+"multi-draft speculative"` | 10 |
| `+"tree-based speculative decoding" +(training \| trained)` | 3 |
| `+"speculative decoding" +("distribution" ) +("list" \| "listwise" \| "k candidates")` | 3 |
| `+"speculative" +("drafts") +("specialize" \| "specialized" \| "experts") +("tokens" \| "domains")` | 41 |
| `+"speculative decoding" +("negative correlation" \| "ensemble diversity" \| "diversity loss" \| "diversity regularization")` | 0 |
| `+"speculative decoding" +("multi-candidate" \| "multiple candidates") +("training" \| "train")` | 7 |
| `+"speculative decoding" +("hindsight" \| "min-over" \| "minimum over")` | 1 |
| `+"speculative" +("draft heads" \| "decoding heads") +("loss" ) +("top-k" \| "diverse" \| "ensemble")` | 0 |
| `+"multi-token prediction" +("mixture of experts" \| "tensor decomposition" \| "rank")` | 18 |
| `+"winner-take-all" +("diffusion language model" \| "parallel decoding" \| "block")` | 173 |
| `+"multiple choice learning" +("diffusion" \| "noise" \| "generative")` | 2 |
| `+"speculative decoding" +("draft" ) +("mode collapse" \| "diversity collapse" \| "homogeneous")` | 2 |
| `+"speculative decoding" +("complementary drafters" \| "complementary drafts" \| "draft diversity")` | 1 |
| `+"speculative decoding" +("multiple LoRA" \| "LoRA experts" \| "adapters") +(draft)` | 8 |
| `+"speculative decoding" +("pluralistic" \| "set of drafts" \| "draft set" \| "portfolio")` | 0 |
| `+"tree" +"speculative" +("draft training" \| "training the drafter") +("tree")` | error (429) |
| `+"speculative decoding" +("expected accepted length" \| "acceptance-aware" \| "acceptance length loss")` | 7 |
| (re-run) `+"speculative decoding" +("training-free") +("multi-draft" \| "multiple drafts")` | 8 |
| (re-run) `+"speculative decoding" +("draft tree" \| "tree drafting") +("training objective" \| "tree-aware training" \| "trained to")` | 5 |

### Forward-citation snowballs (S2 /citations, regex over title plus abstract)

For the SD papers the regex was `multiple choice|winner|oracle|coverage|top-k|set-level|divers|at least one|hypothes|specializ|ensemble of draft|multiple draft|multi-draft`. For the MCL papers it was `draft|speculat|multi-token|parallel decoding|language model|LLM|next-token|token`.

| Seed | Citing papers | Regex matches | Relevant finds |
|---|---|---|---|
| Medusa 2401.10774 | 935 | 237 | none new beyond the rows below |
| Hydra 2402.05109 | 117 | 30 | none new |
| GTO 2509.22134 | 9 | 4 | none new |
| Towards Optimal Multi-draft 2502.18779 | 20 | 10 | multi-draft verification only (no training) |
| SpecTr 2310.15141 | 161 | 49 | verification-side only |
| Jakiro 2502.06282 | 8 | 2 | none |
| SpecInfer 2305.09781 | 459 | 137 | none new |
| EAGLE 2401.15077 | 633 | 164 | LiLiCorr, Beyond Parallel Blindness, SpecBlock, JetSpec (all single-drafter) |
| SMCL 1606.07839 | 205 | 6 | CONDOR 2609.06324, LoRA-MCL, R-U-SURE 2303.00732 |
| MCL 2012 (S2 8e560d9c…) | 229 | 7 | CONDOR, LoRA-MCL, R-U-SURE |
| LoRA-MCL 2507.10419 | 2 | 1 | CONDOR |
| Annealed MCL 2407.15580 | 14 | 1 | LoRA-MCL |
| Gloeckle MTP 2404.19737 | 396 | 75 (strict regex) | CP-MTP 2410.17765; no MCL/WTA heads |
| Blockwise Parallel Decoding 1811.03115 (S2 5e04881e…) | 419 | 73 | Exploring BPD drafts 2404.09221; no set/oracle loss |

Note: the first Blockwise snowball returned 0 because a 500-row page failed. It was re-run with 100-row pages and returned 419.

## Candidates

### DIRECT

None found.

### PARTIAL

**2603.12617 — When Drafts Evolve: Speculative Decoding Meets Online Learning (OnlineSPEC), arXiv 2026.** Online draft updates from free verification feedback, including an "online ensemble" of several draft heads. Diversity comes only from different learning rates. Every draft is updated, and the heads are combined by Hedge weight averaging. There is no winner-only update and no coverage objective.

- Method: "we maintain multiple draft heads with different learning rates as base learners, and use Hedge algorithm (Freund & Schapire, 1997) as the meta learner to combine outputs."
- Appendix: "we maintain N=3 base learners (draft models) with geometrically spaced learning rates … All draft models can be updated in parallel within each iteration … The meta-learner is formed via an exponentially weighted sum of the base learners. The new weights of meta learner is updated as w_t = Σ_i p_t^i · w_t^i, where p_t^i ∝ exp(−ε Σ f_t(w…))"
- Takes: the online, feedback-driven, multi-draft setting.
- Leaves open: WTA/MCL routing, the coverage loss, and a shared tree over specialised drafts.

**2410.17765 — Faster Language Models with Better Multi-Token Prediction Using Tensor Decomposition, arXiv 2024.** A rank-r "mixture of experts" of multi-token heads trained by mixture log-likelihood and used for self-speculative decoding.

- Loss (Eq. 9): L = log Σ_α w_α Π_s P^(s)(x_{t+s} | x_{t:1}, α), computed with logsumexp.
- This is a soft joint objective across experts. Each expert's gradient is weighted by its posterior responsibility, which makes it a relative of relaxed WTA.
- "optimizing such loss directly leads to … one expert (i.e., rank-1 term in our case) dominates the others", which they fix with an auxiliary load-balancing loss.
- Differences from the idea: the target is joint likelihood, not coverage. At inference they sample from the mixture ("for each token we sample top-n candidates") rather than putting each expert into the tree.

**2602.05774 — Variational Speculative Decoding (VSD), arXiv 2026.** Motivated by multi-path tree decoding, but the objective is a per-path expected acceptance ELBO for one drafter, not an at-least-one-of-K term.

- Motivation: "while existing methods optimize single greedy trajectories, decoding involves verifying and ranking multiple sampled draft paths."
- Loss (Eq. 7): L_VSD = E_{q_ψ(z|x)}[log κ(x,z)] − KL(q_ψ(z|x) ‖ p_θ(z|x)).
- It uses an "oracle-filtered posterior": sampled paths whose utility is at least that of the greedy target path are kept. This is sample filtering, not a min over K drafts.

**2609.24150 — Acceptance-Aware Draft Model Training for Speculative Decoding, arXiv 2026.** An expected-accepted-length loss for greedy decoding and a window total-variation (WTV) loss for sampling, with an optional GRPO (group-relative reinforcement learning) stage.

- "For greedy verification, we derive an expected accepted length (EAL) loss that explicitly maximizes expected acceptance length."
- The loss is for one chain. Trees appear only at evaluation.

**2605.07243 — SpecBlock, arXiv 2026.** A co-trained "rank head" predicts where the target token sits in the drafter's distribution (buckets r=1, 2–4, 5–10, >10) and sets per-position branching width.

- It is aware of coverage, but the drafter loss is plain per-position cross-entropy: "L = Σ_k L^draft_k + L^rank."
- It motivates branching with: "the path is recovered only if at least one of several alternatives matches."

**2608.20530 — LiLiCorr, arXiv 2026.** A reranker over the top-K marginals of a block drafter. Top-K coverage is used only as a supervision mask, not as something to maximise.

- "The first is coverage: a slot is useful only when its ground-truth token is among the drafter's K candidates … Together these define the oracle prefix, the longest leading run of slots that each contain the ground-truth token among their K candidates."

**Known papers, re-checked in full text (none has a joint set objective):**

- **Jakiro 2502.06282:** MoE heads for "diversity of draft tokens". Diversity comes from architecture only.
- **TAPS 2603.27027:** separately trained specialists, a merged tree and confidence routing. "The merged tree increases proposal diversity at each verifier call because both specialists contribute candidate continuations."
- **MetaSD 2604.05417:** bandit selection among independently trained specialised drafters.
- **D²SD 2606.04446:** a second diffusion drafter. Grep found no oracle, WTA or coverage loss.
- **TreeGraft 2608.26112:** "oracle" appears only as a scheduling metric.

### ADJACENT

**2609.06324 — CONDOR: Coupled-Noise Distillation for One-Step Block Generation in Diffusion LMs, arXiv 2026.** This is the closest non-SD result: MCL/WTA over noise samples so a one-pass block generator "can specialize to different continuations". It cites MCL, SMCL and LoRA-MCL, and also the SD paper by Leviathan et al. It is not used as a drafter.

- Loss: "CE_j = Σ_{i∈A} −log f_θ(x*_i | c, z, ε^(j)), j* = argmin_j CE_j, L_wta = CE_{j*}/|A|."
- The appendix compares L_plain, L_iwae = −log(1/k Σ_j e^{−CE_j}), and L_wta = min_j CE_j.

**2507.10419 — LoRA-MCL, 2025 (known).** MCL / WTA over LoRA adapters for language modelling. Its only citing paper in S2 is CONDOR.

**2303.00732 — R-U-SURE?, 2023.** Cites MCL. Utility maximisation over random user intents for code suggestions. Not SD.

**2404.09221 — Exploring and Improving Drafts in Blockwise Parallel Decoding, 2024.** Analyses the token distributions of multiple prediction heads and refines drafts with n-gram or neural rescoring at inference. No set loss.

**2601.20357 — TABED, 2026.** A training-free ensemble of multiple drafts, weighted at test time "by leveraging deviations from past ground truths available in the SD setting". Inference-only.

**2602.23881 — LK Losses, 2026.** Direct acceptance-rate loss for one chain. Its useful quote: "tree construction is typically implemented as a heuristic inference-time procedure on top of a pretrained drafter rather than through a different drafter training objective."

**2506.05632 — List-Level Distribution Coupling, 2025.** Acceptance is "declared if any one of these samples is identical"; used for multi-draft verification. Theory and verification only, no training.

**Also seen:** 2608.30135 VAT, 2607.01893 Spec-AUF, 2605.29343 Draft-OPD, 2510.05421 DVI, 2602.05145 TIDE and 2605.27390 EvoSpec. All are single-drafter acceptance-aware or online training.

## Which parts are open (S2 evidence only)

| Component | Status |
|---|---|
| Coverage loss −log(1 − Π_k(1 − q_k(y*))) across K drafts or heads | Not found |
| Top-k coverage objective for one drafter | Not found |
| WTA / MCL / oracle loss for SD drafts or same-position heads | Not found. Nearest: CONDOR (non-SD) and the CP-MTP mixture likelihood |
| Online winner-only update from verification feedback | Not found. OnlineSPEC updates all drafts |
| Specialised drafts contributing to one shared tree | Taken for independently trained specialists (TAPS merged tree, TreeGraft) |
| Draft disagreement used to widen the tree or pick training tokens | Not found |
