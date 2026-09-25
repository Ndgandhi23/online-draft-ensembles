# Web sweep: multiple-choice drafts for speculative decoding

Sources: WebSearch and WebFetch only, run on 2026-09-23. About 50 searches and about 35 full-text fetches (arxiv.org/html or abs pages, plus docs pages).

## Verdict

- **No DIRECT hit was found in this sweep.** No paper, repo, or blog found here trains K drafts or K same-position heads with a coverage loss (−log(1 − Π(1 − q_k))), a winner-take-all/MCL/oracle loss, or an online update that goes only to the winning draft.
- **Closest to the single-draft clause of DIRECT: GTO (2509.22134, already known).** Its reward takes a log-sum-exp "smooth max" over the branches of one draft tree. That is a relaxed max-over-candidates objective for a single drafter. By the brief's own wording it is borderline DIRECT for "one draft whose candidates jointly cover the target". It is still only a soft max over expected path lengths, not a coverage loss, and it uses one model.
- **Specialization without a joint objective is well covered.** SpecInfer boost-tuning, TAPS, task-clustered LoRA drafters, D²SD, and DBLast all do some version of it. The ones that combine drafts at inference use merged trees or grafted trees.
- **Still open, as far as this sweep can tell:** (a) a token-level coverage or WTA loss across K drafts or heads; (b) the online, winner-only update from verification feedback; (c) using disagreement between drafts to widen the tree or to pick which tokens to train on.

## Query log

"Hits" counts the results that bear on the idea. Almost every query returned 9–10 results.

| # | Query | Relevant hits |
|---|---|---|
| 1 | "multiple choice learning" speculative decoding draft | 0 (OnlineSpec, CTC-drafter) |
| 2 | winner-take-all draft heads speculative decoding | 0 |
| 3 | "oracle loss" medusa heads multiple hypotheses | 0 (Medusa CE only) |
| 4 | top-k coverage loss draft model speculative decoding training | 3 (LK losses, Spec-AUF, GTO) |
| 5 | set-level loss draft tree … "at least one" candidate accepted | 3 (Acceptance-Aware 2609.24150, VAT 2608.30135, AngelSpec) |
| 6 | diverse draft heads same position speculative decoding diversity loss | 3 (Jakiro, DBLast, JetSpec) |
| 7 | multi-hypothesis multi-token prediction heads winner-takes-all | 0 (Gloeckle MTP) |
| 8 | mixture of drafters speculative decoding router specialization | 2 (MetaSD, bandit drafters) |
| 9 | "tree acceptance" training objective … expected accepted length token tree | 3 (GTO, VSD, Acceptance-Aware) |
| 10 | "multiple drafts" jointly trained complementary speculative decoding boosting | 1 (TAPS) |
| 11 | DBLast dependent block drafting categorical latent | 1 (DBLast) |
| 12 | "top-k" draft candidates recall training loss … "hit rate" drafter | 3 (Carryover, DFlash 2 selector, D²SD) |
| 13 | site:openreview.net SD multiple draft heads WTA OR MCL | 0 |
| 14 | site:openreview.net draft model "coverage" loss tree | 0 (vocab-trimming coverage only) |
| 15 | site:aclanthology.org SD multiple draft heads diversity objective | 1 (MetaSD Findings-ACL 2026) |
| 16 | "blockwise parallel decoding" multiple hypotheses oracle | 1 (oracle top-k block efficiency, inference-only) |
| 17 | "stochastic multiple choice learning" language model tokens | 1 (LoRA-MCL) |
| 18 | "annealed/relaxed winner-takes-all" language generation drafts | 0 (aMCL, motion forecasting only) |
| 19 | SD "ensemble of drafters" trained "specialize" diversity collapse | 2 (TAPS, MetaSD) |
| 20 | draft model loss "probability that at least one" draft token accepted | 0 (multi-draft verification theory only) |
| 21 | multi-draft speculative sampling learned drafts "diverse" training objective OT | 0 (verification-side only) |
| 22 | "draft heads" "same position" multiple candidates Medusa top-k | 0 |
| 23 | Gumiho heads training loss | 1 (read) |
| 24 | Clover-2 training loss | 1 (read) |
| 25 | JetSpec parallel tree drafting training objective sibling | 1 (JetSpec, SFT/KL) |
| 26 | draft tree training loss "sibling" "listwise"/"ranking loss" top-k | 2 (ViSpec ListMLE, GTO) |
| 27 | SD multiple draft heads per position mixture latent modes | 1 (DBLast) |
| 28 | online SD multiple draft models "only the" best draft updated | 1 (OnlineSpec) |
| 29 | "hindsight" OR "min-of-K" loss drafter SD | 0 (Not-a-Bandit selection only) |
| 30 | Snowflake Arctic speculator multiple heads training loss | 0 |
| 31 | "multiple choice learning" LLM next-token hypotheses heads | 1 (LoRA-MCL) |
| 32 | "winner-takes-all" "speculative decoding" | 0 |
| 33 | "multiple choice learning" "multi-token prediction" | 0 |
| 34 | draft trained to maximize tree acceptance top-k "noisy-or"/"1 − prod" | 0 |
| 35 | LiLiCorr parallel drafts | 1 (inference-time reranker) |
| 36 | Block Diffusion Draft Trees (DDTree) training | 0 (inference-only) |
| 37 | tree-aware training block diffusion drafter top-k DDTree 2026 | 2 (GRIFFIN top-K mask, D-PACE/PARD-2 weighting) |
| 38 | drafter "recall@k" loss top-k hit tree budget | 1 (BudgetDraft, multi-view budgets) |
| 39 | multi-head drafter orthogonal/decorrelation/repulsive loss | 0 |
| 40 | site:openreview.net "draft tree" training expected acceptance length ICLR 2026 | 1 (GTO) |
| 41 | "collective boost-tuning" SpecInfer follow-up | 1 (Smurfs SC'25, majority vote) |
| 42 | "multiple draft models" boosting/AdaBoost SD | 1 (EnsemW2S, known) |
| 43 | Collective and Adaptive SD (SC'25) multiple drafters | 1 (Smurfs) |
| 44 | JetSpec / DominoTree / DDTree follow-ups | 0 |
| 45 | "multi-draft" SD "diverse drafts" learned "draft diversity" loss 2026 | 1 (List-level coupling 2506.05632, verification-only) |
| 46 | site:github.com speculators "winner"/"min loss" heads | 0 |
| 47 | SD "hypotheses" drafter "multiple choice"/MCL 2026 | 0 |
| 48 | "set-valued"/"set prediction" drafter SD conformal coverage | 0 |
| 49 | "coverage" objective "draft tree" training "top-k" | 0 |
| 50 | Hydra++ teacher distillation objective | 0 (no equation given) |
| 51 | site:openreview.net withdrawn SD multiple heads diversity ICLR 2025 | 1 (In-batch Ensemble Drafting / TABED) |
| 52 | ES-FoMo 2025 SD multiple drafters diverse heads | 0 |
| 53 | draft head trained on "second"/residual candidate | 0 |
| 54 | complementary drafters trained on rejected tokens | 1 (Carryover Drafting, not a second drafter) |
| 55 | "multi-hypothesis" SD / multiple hypotheses drafter tree | 1 (TreeGraft, known) |
| 56 | MCL distillation LLM WTA 2025/2026 | 0 |
| 57 | Mixture Models for Diverse MT hard-EM | 1 (Shen et al. 2019) |
| 58 | Together/Fireworks/Baseten speculator multi-head loss | 0 |
| 59 | NVIDIA Model Optimizer Medusa/EAGLE loss "parallel draft" | 0 (CE only) |
| 60 | draft "determinantal"/"contrastive" sibling diversity loss | 2 (Jakiro contrastive features, GRIFFIN) |
| 61 | draft objective "pass@k"/"best-of-k" SD | 0 |
| 62 | "same future position" multiple MTP heads ensemble | 0 (Nemotron-3 shared MTP heads) |

## Candidates

### DIRECT

None found.

### Borderline DIRECT (single-draft clause) / strong PARTIAL

#### GTO: Group Tree Optimization

- **ID:** arXiv 2509.22134
- **Venue and year:** ICLR 2026 (per papernotes)
- **Rating:** borderline DIRECT for the single-draft clause, otherwise strong PARTIAL. Already known.
- **What it does:** builds draft trees during training with the decode-time policy. Its reward is a log-sum-exp (smooth max) over the per-branch expected acceptance lengths of one drafter's tree. It is optimized with a PPO-style clipped ratio.
- **Loss (verbatim, method section):**
  - Per-branch acceptance: "𝐋t,i=∑j=1li 𝒫(𝐱̄t+j,i|𝐱1:t,𝐱̄t+1:t+j−1,i)" (Eq. 3)
  - Reward: "𝐫t=ℛ(𝐓t;η)=1/η log(∑i=1N exp(η𝐋t,i))" (Eq. 5)
  - Rationale: "we aggregate the sequence-level expectations with a smooth max (log-sum-exp), balancing differentiability with a focus on the strongest sequences"
  - Training loss: "ℒGTO=−1/m ∑i∈G(k) min(si·𝒜i, clip(si, 1−ε, 1+ε)·𝒜i)" (Eq. 12)
- **Why not fully DIRECT:** it uses one drafter. The set-level part is a soft max over path lengths, not a probability that the target token is covered. There is no WTA assignment across drafters.

### PARTIAL

#### Jakiro: MoE decoupled multi-head

- **ID:** arXiv 2502.06282 (2025). Already known.
- **What it does:** K activated MoE experts produce the candidates for one tree layer.
- **Loss:** each expert is supervised independently with regression plus cross-entropy. The combined loss is "L=L_reg^moe + w_cls^moe L_cls^moe + L_reg^const + w_cls^const L_cls^const".
- **Why PARTIAL:** diversity comes from the architecture, not from a joint objective.

#### D²SD: dual diffusion draft models

- **ID:** arXiv 2606.04446 (2026). Already known.
- **What it does:** adds a second drafter (the VP-Drafter) to break "error homogeneity". Branches from both drafters are verified together.
- **Loss (verbatim):** "ℒVP = −∑w_k log p_k(t_k⋆) / ∑w_k". The two drafters are trained separately, with no combined loss.
- **Motivating quote:** "all K+1 branches share one drafter forward and therefore the same per-position categorical p_k. At confident positions every sample collapses to the kept argmax…"
- **Why PARTIAL:** it states the same collapse motivation as the idea, but gets diversity from architecture and masking only.

#### DBLast: dependent block drafting

- **ID:** arXiv 2608.05448 (2026). **New in this sweep.**
- **What it does:** adds K category heads, a latent "continuation mode" per block. Each category is described as "a coherent continuation mode".
- **Loss (verbatim):** the baseline is the marginal mixture NLL, "ℒ_NLL^dep = −log ∑_z=1^K q(z|y)∏ᵢ qᵢ(xᵢ⋆|y,z)". The proposed loss is the acceptance surrogate "ℒ = −𝒥ₐₗ".
- **Why PARTIAL:** these are K hypotheses inside one drafter, trained with a mixture-marginal loss, not a min or WTA. At inference it samples one category, so it does not build a multi-draft tree.

#### TAPS: task-aware proposal distributions

- **ID:** arXiv 2603.27027 (2026). Already known.
- **What it does:** trains specialist drafters separately ("one trained on 70k MathInstruct examples and one trained on 70k ShareGPT examples") and merges their trees at inference: "Merge the two trees under a shared root by concatenating nodes and remapping indices".
- **Why PARTIAL:** matches the inference half of the idea, with no joint objective.

#### SpecInfer collective boost-tuning

- **ID:** arXiv 2305.09781 v1. Already known.
- **What it does:** trains draft models (SSMs) one after another on the samples the earlier ones missed, then merges them into one token tree.
- **Quote (via search snippet):** "fine-tunes one SSM at a time to the fullest and marks all prompt samples where the SSM and LLM generate identical subsequent tokens … uses all remaining samples … to fine-tune the next SSM".
- **Why PARTIAL:** it is sequential and prompt-level, not joint and not token-level.

#### Task-clustered heterogeneous drafters

- **ID:** arXiv 2505.08600 (2025). **New in this sweep.**
- **Venue:** "Automatic Task Detection and Heterogeneous LLM Speculative Decoding".
- **What it does:** clusters the data, trains one LoRA drafter per cluster, and routes between them.
- **Quote:** "Based on the same base draft model, we train task-specific draft models for different downstream tasks … Each draft model is fine-tuned using the Low-Rank Adaptation (LoRA)."
- **Why PARTIAL:** the data partition is fixed in advance, not a WTA assignment.

#### OnlineSpec: online ensemble

- **ID:** arXiv 2603.12617, ICML 2026. **New relative to the known list.**
- **What it does:** keeps N drafts, all updated on the same feedback with different step sizes, and combines them with Hedge weights.
- **Quotes:** "each base learner w_t^i is updated independently via OGD: w_{t+1}^i = Π_W[w_t^i − η_i ∇f_t(w_t^i)]". Combination: "combines the outputs of base learners through weighted averaging … w_t = Σ p_t^i · w_t^i".
- **Why PARTIAL:** multiple drafts are updated online from verification feedback, but every draft gets every update. It has no winner-only update and no shared tree. This is the exact contrast to the online part of the idea.

#### GRIFFIN

- **ID:** arXiv 2502.11018 (2025). **New.**
- **What it does:** masks the loss using top-K coverage of earlier positions: "a draft token 𝐱̄ₜ to be predictable if the ground-truth token 𝐱ₜ appears within its top-k predictions"; "ℒ_M^(n) = [1/∑𝐦ₜ] ∑ 𝐦ₜ ℓ(…)".
- **Why PARTIAL:** it is tree-aware (top-K), but the per-position loss is standard. It is not a coverage loss.

#### VSD: Variational Speculative Decoding

- **ID:** arXiv 2602.05774 (2026). **New.**
- **What it does:** samples S draft paths, filters them with an acceptance oracle, and fits the drafter to the surviving paths (EM).
- **Quote:** "κ(x,z) := ∏ᵢ αᵢ(x,z<ᵢ)". Its "path-level validity oracle" scores each path on its own.
- **Why PARTIAL:** it uses many candidates, but the objective is per path, not "any of K".

### ADJACENT or ruled out

These were checked in full text or the abstract.

| ID | Year / venue | Title | Rating | Note and quote |
|---|---|---|---|---|
| 2507.10419 | ICML 2026 | LoRA-MCL | ADJACENT (known) | "leverages Multiple Choice Learning (MCL) and the winner-takes-all loss"; no SD |
| 1902.07816 | ICML 2019 | Mixture Models for Diverse MT (Shen et al.) | ADJACENT | Hard-EM (WTA-like) mixture of decoders; "often only one component gets trained" (collapse) |
| 2407.15580 | NeurIPS 2024 | Annealed MCL | ADJACENT | Annealed WTA; not LM/SD |
| DFlash 2 (NVIDIA NeMo docs) | 2026 | DFlash 2 selector loss | ADJACENT | "a cross-entropy over the position's top-k candidates, scored against the ground-truth predecessor"; a path-selector loss, not coverage |
| 2509.15235 (ViSpec, via NeMo ListMLE docs) | 2025 | ListMLE ranking term | ADJACENT | Ranks the target's top-k order; single drafter, no set coverage |
| 2609.24150 | 2026 | Acceptance-Aware Draft Training | ruled out | EAL/WTV/GRPO on one chain; no multi-candidate loss |
| 2608.30135 | 2026 | Verification-Aware Training | ruled out | "ℒ = Σ ŵₖ(ℓₖˢᵒᶠᵗ + ℓₖʰᵃʳᵈ) + β·ℒVH"; single path |
| 2602.23881 | ICML 2026 | LK Losses | ruled out | "−log ∑ min(p,q)"; chain only; tree listed as future work |
| 2609.14717 | 2026 | Carryover Drafting | ruled out | Reports Recall@k as a metric; baseline CE loss |
| 2606.18394 | 2026 | JetSpec | ruled out | SFT / forward-KL; tree built at inference |
| 2604.12989 | 2026 | DDTree | ruled out | Inference-only tree from marginals |
| 2608.20530 | 2026 | LiLiCorr | ruled out | Inference-time candidate-lattice reranker |
| 2608.26112 | 2026 | TreeGraft (known) | ruled out | "drafter training-free" |
| 2601.20357 | 2026 | TABED | ruled out | Training-free test-time ensemble of drafts |
| 2506.05632 | 2025 | List-level distribution coupling | ruled out | "accept is declared if any one of these samples is identical"; verification-side only |
| 2409.10644 | 2024 | Improving Multi-candidate SD | ruled out | Inference-only |
| SC'25 Smurfs | 2025 | Collective & Adaptive SD | ruled out | Majority vote over multiple drafters at inference |

## Training-loss sections read (item 4 of the task)

None of these losses is set-level.

| Method | Loss (verbatim or near-verbatim from the method section) | Set-level? |
|---|---|---|
| Medusa-1/2 (2401.10774) | "ℒ_Medusa-1 = ∑_{k=1}^K −λ_k log p_t^(k)(y_{t+k+1})", λ_k = 0.8^k; "ℒ_Medusa-2 = ℒ_LM + λ_0 ℒ_Medusa-1" | No; each head is independent |
| Hydra / Hydra++ (2402.05109) | "draft heads are trained to predict the base model's distribution for a given token instead of the true token" (no equation) | No |
| Jakiro (2502.06282) | L_reg + w·L_cls, one pair per expert branch | No |
| GTO (2509.22134) | Smooth-max tree reward (Eq. 5), PPO-clip loss (Eq. 12) | Soft max over branches of one drafter's tree (closest) |
| Gumiho (2503.10135) | No explicit equation in the main text; full tree attention combines the top-s tokens from each parallel MLP head | No |
| Clover-2 (2408.00264) | "L=∑_{i}(L_cls_i + w_reg·L_reg_i)·decay^i" | No |
| ProPD (2402.13485) | Inference-only (dynamic tree pruning) | n/a |
| Falcon (2412.12639) | "L=Lreg+ωdist Ldist", "Ldist=αLsoft+(1−α)Lhard" | No |
| Sequoia (2402.12374) | Inference-only (dynamic-programming tree construction) | n/a |
| MTP, Gloeckle et al. (2404.19737) | "Ln=−∑t log Pθ(xt+n:t+1∣zt:1)" with "n independent output heads"; each head has a different offset | No |
| Amphista (2406.13170) | "ℒ = λ₁ℒ_alignment + λ₂ℒ_lm" | No |
| Kangaroo (2404.18911) | "𝒜∗=argmin ∑t∑n −ℳnb(xt) log ℳns(xt)" | No |
| LK losses, VAT, Acceptance-Aware, DBLast, VSD | See the candidates above | No (per path, or mixture-marginal) |

## Industry repos and blogs

vLLM speculators, NVIDIA Model Optimizer / NeMo (Medusa, EAGLE, DFlash, DFlash 2, ListMLE), Snowflake Arctic MLP/LSTM speculators, and TorchSpec / SpecForge all use per-head CE/KL losses, sometimes with decay weights. The only candidate-set term found is DFlash 2's selector CE over the top-k candidates. None uses WTA, oracle, or coverage losses.

## Limits of this sweep

- Web search does not index every withdrawn OpenReview submission. No withdrawn paper matching the idea surfaced.
- Hydra++ and Gumiho give no explicit loss equation in the main text read.
