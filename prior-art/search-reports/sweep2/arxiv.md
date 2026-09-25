# arXiv sweep: prior art for "multiple-choice drafts" in speculative decoding

Source: arXiv API only (export.arxiv.org/api/query), run 2026-09-23. 160 queries, 933 unique papers returned. Key queries were re-run sorted by submission date (newest first, max 100) to catch 2026 papers. Full text was read from arxiv.org/html/<id> (PDF when HTML was missing) for 33 papers. Scripts: `arxiv_q.py`, `fetch_ft.py`. Raw results: `arxiv_results.json`. Full texts: `ft/`.

## Verdict

- **Coverage loss (multiple drafts trained jointly so at least one hits):** not found on arXiv. No SD paper trains K drafts or K same-position heads with a coverage, oracle, winner-take-all (WTA) or multiple choice learning (MCL) loss. The quoted loss sections below confirm this for Medusa, Hydra, Jakiro, Gumiho, Clover-2, Falcon, EAGLE-3 and Gloeckle et al.'s multi-token prediction (MTP).
- **Single-draft, set-level objective:** partly taken. Three papers train ONE draft on an objective defined over its multiple candidates:
  - GTO: a smooth maximum over the tree's branches, with the update applied only along the longest accepted branch.
  - VSD: an EM procedure over sampled draft paths, using an "oracle-filtered posterior".
  - HASS: tests a Recall@k surrogate loss in an ablation, and it performs about the same as its Top-K loss.
- **Online version (update only the winning draft from verification feedback):** open. OnlineSPEC keeps several draft heads updated online, but every head gets the same loss (only the learning rates differ), and the heads are merged by Hedge weights. Hedge is a standard online algorithm that weights each learner by its past loss. No draft wins a token and gets the update alone.
- **Mixture/specialization failure mode:** already documented. The tensor-decomposition MTP paper trains r expert heads on the same future tokens with a mixture likelihood. It reports that "one expert ... dominates the others" and adds a load-balancing loss to stop it. That is the collapse the MCL idea is meant to avoid, observed in an SD-adjacent setting.
- **Inference (all drafts feed one shared tree):** taken on the inference side by TreeGraft, D²SD and MetaSD, all already known. None of them trains the drafts jointly.

## Candidates

Ratings follow the brief. "Venue" is arXiv unless the full text says otherwise; venues were not checked further.

### PARTIAL (strong): single draft, set-level or tree-level objective

**2509.22134, GTO: Bridging Draft Policy Misalignment: Group Tree Optimization for Speculative Decoding (arXiv 2025).** Already known. The full text is closer to the idea than the abstract suggests. The reward is a log-sum-exp (a smooth maximum) over the expected acceptance lengths of the tree's branches. An ablation compares it against a hard maximum and a mean. The policy-gradient update is applied only along the best (longest accepted) branch. This is relaxed-WTA over one draft's branches.

- Reward: "we aggregate the sequence-level expectations with a smooth max (log-sum-exp) ... $\mathbf{r}_{t}=\frac{1}{\eta}\log\sum_{i=1}^{N}\exp(\eta\,\mathbf{L}_{t,i})$ ... where the temperature $\eta>0$ interpolates between the maximum ($\eta\to\infty$) and the average ($\eta\to 0$) branch acceptance length."
- Update: "Let $\widehat{\mathbf{S}}_{i}$ be the longest accepted sequence in $\mathbf{T}_{i}$ under $\mathcal{T}$ ... We then optimize a PPO-style clipped surrogate ... $\mathcal{L}_{\mathrm{GTO}}=-\frac{1}{m}\sum_{i}\min(s_{i}\mathcal{A}_{i},\mathrm{clip}(s_{i},1-\epsilon,1+\epsilon)\mathcal{A}_{i})$", where $s_i$ is the likelihood ratio on $\widehat{\mathbf{S}}_{i}$.
- Ablation: "Sum dilutes signal by averaging weak branches, while Max is brittle and non-smooth, overfitting to a single path with poor gradient coverage."
- Why PARTIAL: one draft model and one tree. There is no set of drafts and no per-token coverage term.

**2602.05774, Variational Speculative Decoding: Rethinking Draft Training from Token Likelihood to Sequence Acceptance (arXiv 2026).** Trains one draft on many sampled draft paths with an ELBO on the probability that a path is accepted. ELBO is the evidence lower bound from variational inference. The E-step keeps only the paths an oracle accepts; the M-step fits the draft to those paths.

- Loss: "$\mathcal{L}_{\mathrm{VSD}}=\mathbb{E}_{q_{\psi}(\mathbf{z}\mid\mathbf{x})}[\log\kappa(\mathbf{x},\mathbf{z})]-\mathbb{D}_{\mathrm{KL}}(q_{\psi}(\mathbf{z}\mid\mathbf{x})\,\|\,p_{\theta}(\mathbf{z}\mid\mathbf{x}))$". Here $\kappa$ is the probability that the target accepts the whole path.
- E-step: "the draft policy serves as a proposal distribution, generating a batch of candidates that are assessed by a path-level validity oracle ... Rejected proposals are substituted with corrective samples drawn from the target policy."
- Why PARTIAL: the objective is an expectation over paths (every path is scored on its own), not an at-least-one or coverage term. It uses one draft.

**2408.15766, HASS: Learning Harmonized Representations for Speculative Sampling (arXiv v3, 2025).** Already known. The main loss is a Top-K distillation loss: cross-entropy weighted by the target's probabilities, summed over the target's top-K tokens. The ablation in Table 3 also trains the draft with a **Recall@k surrogate loss** (Patel et al., 2022). That is a single-draft top-k coverage objective, the "single draft" case the brief calls DIRECT. It is only an ablation, and it scores 4.87 against 4.92 for Top-K.

- Main loss: "$L_{\text{Top-K}}=-\sum_{x\in\hat{\Omega}}q(x)\log p(x)$". Here $\hat{\Omega}$ is the set of the K tokens the target ranks highest.
- Ablation: "Recall@k Surrogate Loss (Patel et al., 2022), where a smooth approximation of the recall metric is obtained and is differentiable for direct optimization." Table 3 reports a mean acceptance length of 4.87 for Recall@k and 4.92 for Top-K.
- Rating: DIRECT under the brief's single-draft clause, weakened because it is an ablation baseline and the HTML text does not give the exact form of the positive set. Recorded here as strong PARTIAL.

**2410.05165, AtSpeed: Efficient Inference for Large Language Model-based Generative Recommendation (arXiv 2024).** In SD for beam search, a step is accepted only if the draft's N beams contain all of the target's top-K sequences. The authors derive an alignment objective for that set-level acceptance. The loss they actually implement is a reverse KL divergence restricted to the top-K, plus a term that pushes the draft's probability mass onto its top-K.

- Acceptance rule: "the beam search step is accepted if $\mathcal{Y}_{p}\in\mathcal{Y}_{q}$."
- Loss: "which is essentially minimizing the RKLD over the top-K sequence probabilities and a density regularization term."
- Why PARTIAL: one draft, and the training objective is motivated by set-level acceptance. The domain is recommendation.

### PARTIAL: several drafts or heads, but no joint set-level objective

**2603.12617, OnlineSPEC: When Drafts Evolve: Speculative Decoding Meets Online Learning (arXiv 2026).** Uses verification feedback to update drafts online. "Ens-EAGLE" keeps N=3 draft heads with learning rates spaced geometrically. All heads are updated on the same loss, and Hedge weights their parameters into one combined draft.

- "we maintain multiple draft heads with different learning rates as base learners, and use Hedge algorithm (Freund & Schapire, 1997) as the meta learner to combine outputs."
- "All draft models can be updated in parallel within each iteration, incurring no additional training overhead compared to a single draft model update. The meta-learner is formed via an exponentially weighted sum of the base learners. The new weights of meta learner is updated as $\mathbf{w}_{t}=\sum_{i=1}^{3}p_{t}^{i}\cdot\mathbf{w}_{t}^{i}$."
- Why PARTIAL: the heads differ only in learning rate. There is no winner-only update and no coverage term, and the heads are merged into one set of parameters rather than contributing separate candidates to the tree.

**2410.17765, Faster Language Models with Better Multi-Token Prediction Using Tensor Decomposition (arXiv 2024).** Trains r expert heads that each predict the same n future tokens. They are trained jointly with a mixture log-likelihood (a log-sum-exp over experts), which amounts to soft responsibility weighting. The model is used for self-speculative decoding. Training collapses onto one expert, and the authors fix this with an MoE-style load-balancing loss.

- Loss: "$L\approx\log\sum_{\alpha=1}^{r}w_{\alpha}\prod_{s=1}^{n}P_{\theta}^{(s)}(x_{t+s}\mid x_{t:1},\alpha)$"
- Collapse: "optimizing such loss directly leads to the effects, similar to the ones observed in Mixture Of Experts (MoE) framework ... one expert (i.e., rank-1 term in our case) dominates the others, leading to worser likelihood."
- Why PARTIAL: this is a joint objective across same-position heads, but it is a mixture density (the likelihood of a weighted blend), not a coverage or WTA loss. Its goal is modeling the joint distribution over tokens, not candidate coverage.

**2502.06282, Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE (arXiv 2025).** Already known. Experts in a mixture-of-experts (MoE) layer produce diverse candidates at the same step. The loss is ordinary cross-entropy (CE) plus Smooth L1.

- "$L=L_{reg}^{\text{moe}}+w_{cls}^{\text{moe}}L_{cls}^{\text{moe}}+L_{reg}^{\text{const}}+w_{cls}^{\text{const}}L_{cls}^{\text{const}}$", with "$L_{cls}^{\text{moe}}=\text{Cross\_Entropy}(p_{i+2},q_{i+2})$."
- Why PARTIAL: diversity comes from the architecture only.

**Known multi-drafter papers (2608.26112 TreeGraft, 2604.05417 MetaSD, 2606.04446 D²SD, 2603.27027 TAPS).** Full text confirms that none trains drafts jointly.

- TreeGraft: "TreeGraft is drafter training-free and does not train additional draft heads."
- D²SD: uses a "second specially trained drafter" that re-drafts at rejection boundaries. The sections I read show no joint or set-level loss across the two drafters, but I did not read its training section in full.
- TAPS: uses specialists trained separately and finds that "Early proposal steps benefit more from coverage, while deeper accepted paths increasingly favor the better matched specialist."

**2408.08470, Context-Aware Assistant Selection for Improved Inference Acceleration with LLMs (arXiv 2024).** Chooses among several black-box drafts: "one can leverage multiple draft models to better cover the expertise of the target." It learns a selector and does not train the drafts.

### Checked, no set-level loss (loss quoted)

| id | Title | Loss found in full text |
|---|---|---|
| 2401.10774 | Medusa | "$\mathcal{L}_{\text{Medusa-1}}=\sum_{k=1}^{K}-\lambda_{k}\log p_{t}^{(k)}(y_{t+k+1})$"; Medusa-2: "$\mathcal{L}_{\text{LM}}+\lambda_{0}\mathcal{L}_{\text{Medusa-1}}$". One head per position, CE on each. |
| 2402.05109 | Hydra | "a teacher loss where each Hydra head's training loss is the" distillation loss against the base LLM, per head. |
| 2503.10135 | Gumiho | "$\mathcal{L}=w_{reg}\cdot\mathcal{L}_{reg}+w_{cls}\cdot\mathcal{L}_{cls}$" (EAGLE-style) |
| 2408.00264 | Clover-2 | CE plus a "regularization loss based on knowledge distillation" (L1 on hidden states) |
| 2412.12639 | Falcon | "$L=L_{\text{reg}}+\omega_{\text{dist}}L_{\text{dist}}$" (soft plus hard knowledge distillation) |
| 2404.19737 | Gloeckle et al., multi-token prediction | "$n$ independent heads ... $L_n=-\sum_t\sum_{i=1}^{n}\log P_\theta(x_{t+i}\mid z_{t:1})$". Heads predict different positions. |
| 2503.01840 / 2406.16858 | EAGLE-3 / EAGLE-2 | No top-k, coverage or oracle loss in the text |
| 2402.13485 | ProPD | Tree pruning at inference; no training loss of this kind |
| 2406.13170, 2502.16880, 2405.00263 | Amphista, CORAL, Clover | Per-position CE; Clover reports "top-k accuracy of each head" only as an evaluation metric |
| 1811.03115, 2404.09221 | Blockwise parallel decoding (BPD) and BPD drafts | Per-position heads; refinement happens at inference time |
| 2602.23881 | LK Losses | "$\mathcal{L}_{\text{LK}}^{\alpha}=-\log\sum_{x}\min(p(x),q(x))$". This is a single-path acceptance loss; its $1/\alpha$ gradient scaling is analogous to the coverage-loss weighting, but it is not set-level. |
| 2608.20530 | LiLiCorr | A reranker over the drafter's top-K, supervised only on the "oracle prefix, the longest leading run of slots that each contain the ground-truth token among their K candidates". Coverage acts as a mask, not a draft loss. |
| 2605.07243 | SpecBlock | A "co-trained rank head" predicts the branching width; its gradient is detached from the drafter |
| 2510.05421, 2605.29343 | DVI, Draft-OPD | Online or on-policy draft updates from accept/reject feedback, with one draft |

### ADJACENT: coverage or WTA outside SD

| id | Title | Note and quote |
|---|---|---|
| 2507.10419 | LoRA-MCL (known) | "leverages Multiple Choice Learning (MCL) and the winner-takes-all loss" for language modeling |
| 2605.11461 | GCPO: Breaking Winner-Takes-All (2026) | Group-level credit in RL with verifiers: "a rollout is rewarded by how much it contribut[es]" to the team. A set-level, coverage-like reward for LLM reasoning. |
| 1706.03475 | Confident MCL | "new loss, i.e., confident oracle loss" for deep ensembles |
| 1912.10982 | DMCL: Distillation Multiple Choice Learning | MCL combined with distillation among specialist networks |
| 2406.04706 | WTA learners are geometry-aware conditional density estimators | WTA hypotheses "quantize optimally the shape of the conditional distribution" |

## Query log

Hit counts are capped at max_results (50 or 100). Queries 1–33 cross SD terms with objective terms. Later rows cover models, MCL/WTA outside SD, paper titles, and date-sorted reruns.

| # | Query | Sort | Hits |
|---|---|---|---|
| 1 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multiple choice learning"` | rel | 0 |
| 2 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"winner-take-all"` | rel | 0 |
| 3 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"winner-takes-all"` | rel | 0 |
| 4 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"oracle loss"` | rel | 0 |
| 5 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multi-hypothesis"` | rel | 0 |
| 6 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"set-level"` | rel | 0 |
| 7 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:coverage` | rel | 12 |
| 8 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"top-k"` | rel | 21 |
| 9 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"at least one"` | rel | 2 |
| 10 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multiple drafts"` | rel | 30 |
| 11 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multi-draft"` | rel | 10 |
| 12 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multiple draft models"` | rel | 2 |
| 13 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"mixture of drafters"` | rel | 0 |
| 14 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multiple draft heads"` | rel | 0 |
| 15 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"draft heads"` | rel | 11 |
| 16 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"diverse"` | rel | 100 |
| 17 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"diversity"` | rel | 100 |
| 18 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"ensemble"` | rel | 9 |
| 19 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"specialized drafters"` | rel | 2 |
| 20 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"tree acceptance"` | rel | 1 |
| 21 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"acceptance length" AND abs:tree AND abs:training` | rel | 11 |
| 22 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"recall"` | rel | 3 |
| 23 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"hit rate"` | rel | 3 |
| 24 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"boost"` | rel | 32 |
| 25 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"specialize"` | rel | 41 |
| 26 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"mixture of experts"` | rel | 38 |
| 27 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"router"` | rel | 9 |
| 28 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"online" AND abs:"distillation"` | rel | 10 |
| 29 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"verification feedback"` | rel | 2 |
| 30 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"collectively"` | rel | 16 |
| 31 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"candidate" AND abs:"training objective"` | rel | 5 |
| 32 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"draft tree" AND abs:loss` | rel | 4 |
| 33 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"token tree" AND abs:train` | rel | 1 |
| 34 | `abs:"multiple choice learning" AND (abs:"language model" OR abs:LLM OR abs:token)` | rel | 2 |
| 35 | `abs:"winner-take-all" AND (abs:"language model" OR abs:LLM) AND abs:loss` | rel | 2 |
| 36 | `abs:"multi-token prediction" AND (abs:heads OR abs:head)` | rel | 29 |
| 37 | `abs:"blockwise parallel decoding"` | rel | 3 |
| 38 | `abs:"parallel decoding" AND abs:heads AND abs:"top-k"` | rel | 0 |
| 39 | `abs:"lookahead decoding"` | rel | 12 |
| 40 | `abs:"multiple choice learning" AND abs:distillation` | rel | 1 |
| 41 | `abs:"oracle loss" AND abs:ensemble` | rel | 1 |
| 42 | `abs:"top-k loss" AND abs:"language model"` | rel | 1 |
| 43 | `abs:"drafter" AND abs:"multiple"` | rel | 57 |
| 44 | `abs:speculator AND abs:heads` | rel | 50 |
| 45 | `abs:"proposal" AND abs:"speculative" AND abs:"coverage"` | rel | 16 |
| 46 | `ti:"multi-draft"` | rel | 7 |
| 47 | `ti:draft AND ti:ensemble` | rel | 1 |
| 48 | `ti:speculative AND ti:heads` | rel | 4 |
| 49 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multi-draft"` | date | 10 |
| 50 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"multiple drafts"` | date | 30 |
| 51 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"draft heads"` | date | 11 |
| 52 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"diverse"` | date | 100 |
| 53 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"ensemble"` | date | 9 |
| 54 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"specialized"` | date | 41 |
| 55 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"online"` | date | 51 |
| 56 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"tree"` | date | 100 |
| 57 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"top-k"` | date | 21 |
| 58 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"speculative inference" OR abs:"assisted generation") AND abs:"coverage"` | date | 12 |
| 59 | `abs:"multiple choice learning"` | date | 21 |
| 60 | `abs:"winner-take-all" OR abs:"winner-takes-all"` | date | 100 |
| 61 | `abs:"multi-token prediction"` | date | 100 |
| 62 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance" AND abs:"loss" AND abs:"top"` | rel | 1 |
| 63 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"any of"` | rel | 50 |
| 64 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multiple candidates" AND abs:train` | rel | 4 |
| 65 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multi-candidate"` | rel | 5 |
| 66 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"candidate set"` | rel | 4 |
| 67 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"complementary"` | rel | 21 |
| 68 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"jointly trained"` | rel | 2 |
| 69 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"joint training" AND abs:draft` | rel | 1 |
| 70 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"heads" AND abs:"same position"` | rel | 0 |
| 71 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"cooperative"` | rel | 5 |
| 72 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"collaborative" AND abs:drafters` | rel | 2 |
| 73 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"expected acceptance length" AND abs:objective` | rel | 4 |
| 74 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance rate" AND abs:"directly optimiz"` | rel | 0 |
| 75 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"tree" AND abs:"training objective"` | rel | 1 |
| 76 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"tree-aware"` | rel | 1 |
| 77 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"ranking loss"` | rel | 0 |
| 78 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"listwise"` | rel | 1 |
| 79 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"beam" AND abs:"draft" AND abs:train` | rel | 1 |
| 80 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"drafter" AND abs:"experts" AND abs:"routing"` | rel | 1 |
| 81 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"mixture" AND abs:"draft"` | rel | 25 |
| 82 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"boosting"` | rel | 32 |
| 83 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"residual" AND abs:"draft" AND abs:"errors"` | rel | 2 |
| 84 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"hard tokens"` | rel | 0 |
| 85 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"rejected tokens" AND abs:train` | rel | 5 |
| 86 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"verification" AND abs:"feedback" AND abs:"online"` | rel | 4 |
| 87 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"collapse"` | rel | 13 |
| 88 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"redundant"  AND abs:heads` | rel | 1 |
| 89 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"sibling"` | rel | 1 |
| 90 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"tree" AND abs:"recall"` | rel | 0 |
| 91 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"width" AND abs:"training"` | rel | 5 |
| 92 | `ti:Clover-2` | rel | 10 |
| 93 | `ti:ProPD` | rel | 1 |
| 94 | `ti:EAGLE-3` | rel | 1 |
| 95 | `ti:EAGLE-2` | rel | 4 |
| 96 | `abs:HASS AND abs:speculative` | rel | 5 |
| 97 | `ti:"Harmonized Speculative Sampling"` | rel | 0 |
| 98 | `abs:"multiple choice learning" AND (abs:"large language" OR abs:"autoregressive" OR abs:"next-token")` | rel | 1 |
| 99 | `abs:"winner-takes-all" AND abs:"language model"` | rel | 20 |
| 100 | `abs:"annealed winner-takes-all" OR abs:"relaxed winner-take-all"` | rel | 2 |
| 101 | `abs:"multiple choice learning" AND abs:"ensemble"` | rel | 5 |
| 102 | `abs:"oracle" AND abs:"multiple heads" AND abs:"language"` | rel | 0 |
| 103 | `abs:"multi-token prediction" AND abs:"top-k"` | rel | 3 |
| 104 | `abs:"multi-token prediction" AND abs:"multiple hypotheses"` | rel | 0 |
| 105 | `abs:"multi-head" AND abs:"draft" AND abs:"diversity"` | rel | 1 |
| 106 | `abs:"speculative" AND abs:"hydra" ` | rel | 7 |
| 107 | `abs:"draft model" AND abs:"coverage"` | rel | 4 |
| 108 | `abs:"drafters" AND abs:"specialize"` | rel | 13 |
| 109 | `abs:"multiple draft" AND abs:"specializ"` | rel | 0 |
| 110 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"loss"` | date | 47 |
| 111 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"drafters"` | date | 100 |
| 112 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"heads"` | date | 70 |
| 113 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"candidates"` | date | 100 |
| 114 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"training"` | date | 100 |
| 115 | `abs:"multiple choice learning" AND abs:"language"` | rel | 2 |
| 116 | `abs:"multiple hypotheses" AND abs:"next token"` | rel | 0 |
| 117 | `abs:"winner-takes-all" AND abs:"distillation"` | rel | 1 |
| 118 | `abs:"winner-take-all" AND abs:"distillation"` | rel | 1 |
| 119 | `abs:"multiple choice learning" AND abs:"specializ"` | rel | 0 |
| 120 | `abs:"top-k accuracy" AND abs:"loss" AND abs:"language model"` | rel | 2 |
| 121 | `abs:"oracle" AND abs:"ensemble" AND abs:"language model" AND abs:"specializ"` | rel | 0 |
| 122 | `abs:"hindsight" AND abs:"multiple" AND abs:"heads"` | rel | 2 |
| 123 | `abs:"mixture of softmaxes" AND abs:"decoding"` | rel | 2 |
| 124 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"Medusa" AND abs:"heads" AND abs:"diverse"` | rel | 0 |
| 125 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multiple heads" AND abs:"same"` | rel | 0 |
| 126 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multi-head" AND abs:"drafting"` | rel | 3 |
| 127 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"hypothes"` | rel | 0 |
| 128 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"expected acceptance length"` | rel | 9 |
| 129 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance" AND abs:"differentiable"` | rel | 4 |
| 130 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"tree" AND abs:"reward"` | rel | 4 |
| 131 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"reinforcement learning" AND abs:"draft" AND abs:"tree"` | rel | 4 |
| 132 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"policy gradient" AND abs:"draft"` | rel | 2 |
| 133 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multiple" AND abs:"small models" AND abs:"trained"` | rel | 0 |
| 134 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"boost-tuning" ` | rel | 0 |
| 135 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"heterogeneous drafters"` | rel | 1 |
| 136 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"draft pool"` | rel | 0 |
| 137 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"pool of drafters"` | rel | 0 |
| 138 | `abs:"assisted generation" AND abs:"multiple"` | rel | 15 |
| 139 | `abs:"parallel decoding" AND abs:"heads" AND abs:"loss"` | rel | 0 |
| 140 | `(abs:"speculative decoding" OR abs:"multi-token prediction") AND abs:"mixture"` | date | 59 |
| 141 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multiple drafters"` | date | 1 |
| 142 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"tree"` | rel | 100 |
| 143 | `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance"  AND abs:"objective"` | date | 26 |
| 144 | `abs:"multiple choice learning" OR abs:"winner-takes-all" OR abs:"winner-take-all"` | rel | 100 |
| 145 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"pass@k"` | rel | 2 |
| 146 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"cover"` | rel | 8 |
| 147 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"complementary" AND abs:"train"` | rel | 7 |
| 148 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"multi-draft" AND abs:"train"` | rel | 1 |
| 149 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"drafts" AND abs:"jointly"` | rel | 34 |
| 150 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"heads" AND abs:"diversity"` | rel | 8 |
| 151 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"candidates" AND abs:"diversity" AND abs:"loss"` | rel | 1 |
| 152 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"posterior" AND abs:"accepted"` | rel | 1 |
| 153 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"specialist"` | rel | 3 |
| 154 | `(abs:"speculative decoding" OR abs:"speculative sampling" OR abs:"draft model" OR abs:drafter) AND abs:"router" AND abs:"drafters"` | rel | 3 |
| 155 | `ti:"multiple choice" AND (ti:decoding OR ti:draft OR ti:speculative)` | rel | 0 |
| 156 | `abs:"multiple choice learning" AND abs:"speculative"` | rel | 0 |
| 157 | `all:"winner-takes-all" AND all:"speculative decoding"` | rel | 0 |
| 158 | `all:"multiple choice learning" AND all:"draft"` | rel | 0 |
| 159 | `all:"coverage loss" AND all:"draft"` | rel | 1 |
| 160 | `abs:"set-valued" AND abs:"language model" AND abs:"loss"` | rel | 0 |
