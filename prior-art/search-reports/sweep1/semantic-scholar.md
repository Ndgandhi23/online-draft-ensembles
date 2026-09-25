# Semantic Scholar prior-art search: complementary draft training

## Bottom line

I found no DIRECT hit in Semantic Scholar. No abstract describes training several drafts or draft heads so that each one covers the positions where the others get rejected, whether by boosting, residual training on rejected tokens, negative correlation or a diversity loss across drafts. The closest papers split into three groups:

- **Diversity by architecture, not by failure-targeted training:** Jakiro uses mixture-of-experts heads (small sub-networks picked by a learned router) for decorrelated tree candidates.
- **A second drafter placed where the first is likely to fail:** D^2SD re-drafts at a predicted rejection boundary. The abstract does not say the second drafter is trained on the first drafter's errors.
- **Boosting-style chains of LLMs outside speculative decoding:** LLMBoost and EnsemW2S.

Coverage was 35 bulk boolean queries and 13 forward-citation snowballs, which scanned about 2,100 citing papers after regex filtering. It found only abstracts; full texts were not read.

## Query log

Source: Semantic Scholar only. "s2-bulk" is the bulk boolean search. "s2-citations-filter" is a forward-citation snowball on the seed paper, filtered by a regex over title plus abstract, and its hit count reads "matches of total citing".

| # | Source | Query / seed + filter | Hits |
|---|---|---|---|
| 1 | s2-bulk | `+"speculative decoding" +(complementary \| boosting \| "negative correlation")` | 69 |
| 2 | s2-bulk | `+"speculative decoding" +(diverse \| diversity) +(drafts \| drafters \| "draft models" \| "draft heads")` | 97 |
| 3 | s2-bulk | `+"speculative decoding" +("multiple draft models" \| "multiple drafters" \| "multiple draft heads" \| "ensemble of drafters" \| "ensemble of draft")` | 40 |
| 4 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("mixture of experts" \| "mixture-of-experts" \| MoE) +(draft \| drafter)` | 23 |
| 5 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(residual \| cascade \| cascaded) +(drafter \| draft)` | 31 |
| 6 | s2-bulk | `+"cascade speculative drafting"` | 1 |
| 7 | s2-bulk | `+("speculative decoding" \| "assisted generation") +(specialized \| specialised) +(drafters \| "draft models" \| assistants)` | 22 |
| 8 | s2-bulk | `+("multi-draft" \| "multiple drafts") +(training \| trained \| distillation) +"speculative"` | 16 |
| 9 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("draft tree" \| "token tree" \| "tree drafting") +(diversity \| diverse \| complementary)` | 15 |
| 10 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("hard tokens" \| "difficult tokens" \| "rejected tokens" \| "rejection") +(drafter \| "draft model" \| "draft head") +(second \| auxiliary \| additional \| another)` | 23 |
| 11 | s2-bulk | `+("speculative decoding" \| "speculative sampling" \| "assisted generation") +(ensemble \| ensembling) +(drafters \| "draft models" \| "draft heads" \| speculators)` | 6 |
| 12 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(heads) +(diversity \| diverse \| "mutually" \| complementary \| decorrelat)` | 14 |
| 13 | s2-bulk | `+(speculator \| speculators) +(complementary \| diverse \| multiple \| ensemble) +(LLM \| "language model")` | 51 |
| 14 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(router \| routing) +(drafters \| "draft models" \| experts)` | 34 |
| 15 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("proposal models" \| "proposal distributions" \| "assistant models") +(multiple \| diverse \| complementary)` | 4 |
| 16 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(boosting \| boosted \| AdaBoost \| "gradient boosting")` | 45 |
| 17 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("multi-token prediction" \| "draft heads") +(diversity \| complementary \| "each head")` | 2 |
| 18 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("multiple candidates" \| "multi-candidate" \| "candidate diversity") +(training \| loss)` | 8 |
| 19 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("negative correlation" \| "diversity loss" \| "diversity regularization" \| decorrelation)` | 0 |
| 20 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(heterogeneous \| "multi-level" \| hierarchical) +(drafters \| "draft models")` | 56 |
| 21 | s2-bulk | `+"knowledge distillation" +(boosting \| "gradient boosting" \| AdaBoost) +("multiple students" \| "student ensemble" \| students) +("language model" \| LLM)` | 25 |
| 22 | s2-bulk | `+("learning to defer" \| "learning-to-defer" \| deferral) +(token \| "token-level") +("language model" \| LLM) +(small \| large)` | 44 |
| 23 | s2-bulk | `+("token-level" \| "per-token") +(routing \| router \| collaboration) +("small language model" \| "small model") +("large language model" \| "large model")` | 18 |
| 24 | s2-bulk | `+"Co-LLM"` | 4 |
| 25 | s2-bulk | `+("co-distillation" \| "collaborative distillation" \| "online distillation") +(diverse \| complementary \| diversity) +("language model" \| LLM) +students` | 2 |
| 26 | s2-bulk | `+(boosting) +("language models" \| LLM) +(residual \| "hard examples" \| "weak learners") +(distillation \| ensemble)` | 10 |
| 27 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("mixture of drafters" \| "mixture-of-drafters" \| "draft experts" \| "drafter experts" \| "expert drafters")` | 3 |
| 28 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(coverage) +(drafters \| "draft models" \| "multiple drafts" \| "draft heads")` | 8 |
| 29 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(collaborative \| cooperative \| jointly) +(drafters \| "draft models" \| "small models") +(train \| training \| trained)` | 21 |
| 30 | s2-bulk | `+"knowledge distillation" +(boosting \| "boosted") +(ensemble \| students)` | 374 |
| 31 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("where the draft" \| "draft fails" \| "draft errors" \| "draft mistakes" \| "misaligned tokens")` | 16 |
| 32 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +(clustering \| partition \| "domain experts") +(drafters \| "draft models")` | 19 |
| 33 | s2-citations-filter | `arXiv:2310.08461 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 66 of 175 |
| 34 | s2-citations-filter | `arXiv:2312.11462 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 0 of 0 |
| 35 | s2-citations-filter | `arXiv:2502.18779 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 10 of 20 |
| 36 | s2-citations-filter | `arXiv:2603.27027 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 0 of 0 |
| 37 | s2-citations-filter | `arXiv:2604.05417 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 1 of 1 |
| 38 | s2-citations-filter | `arXiv:2310.15141 /divers\|complement\|boost(ing\|ed) (distill\|train\|draft)\|ensemble\|multiple draft\|multi-draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 61 of 161 |
| 39 | s2-citations-filter | `arXiv:2401.10774 /divers(e\|ity) (draft\|head\|candidate)\|complementar\|boosting\|ensembl\|multiple (draft\|drafter\|head)\|drafters\|residual\|speciali[sz]ed (draft\|head)\|mixture of (draft\|expert)\|negative correlation\|each head/` | 150 of 935 |
| 40 | s2-citations-filter | `arXiv:2401.15077 /divers(e\|ity) (draft\|head\|candidate)\|complementar\|boosting\|ensembl\|multiple (draft\|drafter\|head)\|drafters\|residual\|speciali[sz]ed (draft\|head)\|mixture of (draft\|expert)\|negative correlation\|each head/` | 120 of 633 |
| 41 | s2-citations-filter | `e30666ed82670463aa47686e744f0c6f2a0e083d /divers\|complement\|boost\|ensembl\|multiple draft\|drafters\|cascade\|residual\|speciali\|mixture/` | 39 of 105 |
| 42 | s2-citations-filter | `arXiv:2502.06282 /divers\|complement\|boost\|ensembl\|multiple draft\|drafters\|residual\|speciali\|mixture\|expert\|second draft\|weak/` | 2 of 8 |
| 43 | s2-citations-filter | `arXiv:2606.04446 /divers\|complement\|boost\|ensembl\|multiple draft\|drafters\|residual\|speciali\|mixture\|expert\|second draft\|weak/` | 0 of 0 |
| 44 | s2-citations-filter | `arXiv:2505.21959 /divers\|complement\|boost\|ensembl\|multiple draft\|drafters\|residual\|speciali\|mixture\|expert\|second draft\|weak/` | 7 of 10 |
| 45 | s2-citations-filter | `arXiv:2408.08470 /divers\|complement\|boost\|ensembl\|multiple draft\|drafters\|residual\|speciali\|mixture\|expert\|second draft\|weak/` | 3 of 6 |
| 46 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("complementary drafters" \| "complementary draft" \| "complementary heads" \| "complement each other")` | 0 |
| 47 | s2-bulk | `+("token-level" \| "per-token") +(boosting \| "weak experts" \| "weak learners") +("language model" \| "language models" \| LLM)` | 75 |
| 48 | s2-bulk | `+("speculative decoding" \| "speculative sampling") +("second drafter" \| "two drafters" \| "dual drafters" \| "dual draft" \| "auxiliary drafter" \| "backup drafter")` | 14 |

## Candidates

The ratings mean:

- **DIRECT:** failure-targeted training of complementary drafts for speculative decoding.
- **PARTIAL:** deliberate diversity or specialization across drafts or heads for speculative decoding, but not trained on each other's failures.
- **ADJACENT:** complementary or boosted small models used outside speculative decoding.

Papers on the already-known list are left out unless the search turned up something new about them.

### DIRECT

None found.

### PARTIAL

#### Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE

- **Source:** arXiv:2502.06282, arXiv preprint, 2025.
- **What it does:** Replaces the single draft representation with mixture-of-experts heads, so that the candidates at each tree step come from independent experts and are less correlated.
- **Quote:** "the candidates at the same step are derived from the same representation, limiting diversity and reducing overall effectiveness. To address this, we propose Jakiro, leveraging Mixture of Experts (MoE), where independent experts generate diverse predictions, effectively decoupling correlations among candidates."
- **Why PARTIAL:** The diversity comes from the architecture and routing. The abstract describes no objective that trains an expert on another expert's rejected tokens.

#### D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models

- **Source:** arXiv:2606.04446, arXiv preprint, 2026.
- **What it does:** A first diffusion drafter proposes a block with confidence scores that locate the most likely rejection boundary. A second drafter then re-anchors at those prefixes and proposes alternative continuations, which feed one shared prefix tree that is verified jointly.
- **Quote:** "the first diffusion drafter generates a block along with per-position confidence scores that are used to identify the most likely rejection boundary and select the top-K prefix ranges for recovery; the second variable-prefix diffusion drafter re-anchors at each selected prefix and proposes alternative continuations in one batched pass"
- **Why PARTIAL:** This is the nearest structural match to "a second draft covers where the first fails". The abstract does not say whether the second drafter is trained on the first drafter's rejections. **Read the full paper.**

#### CoSine: Collaborative Speculative Inference for Efficient LLM Inference Serving

- **Source:** arXiv:2503.10325, arXiv preprint, 2025.
- **What it does:** Routes each request to specialized drafters and fuses the cooperating drafters' tokens by confidence.
- **Quote:** "CoSine routes inference requests to specialized drafters based on their expertise and incorporates a confidence-based token fusion mechanism to synthesize outputs from cooperating drafters"
- **Why PARTIAL:** The specialization is by expertise or domain, not by failure.

#### Automatic Task Detection and Heterogeneous LLM Speculative Decoding

- **Source:** arXiv:2505.08600, arXiv preprint, 2025.
- **What it does:** Automatically splits tasks into sub-tasks, aligns one draft per sub-task on that sub-task's data, and routes each prompt to a draft with a classifier.
- **Quote:** "automatically categorizes downstream tasks into different sub-tasks and assigns them to a set of heterogeneous draft models. Each draft model is aligned with the target model using task-specific data"
- **Why PARTIAL:** The drafts are partitioned by data, as in TAPS, and are not trained on each other's errors.

#### POSS: Position Specialist Generates Better Draft for Speculative Decoding

- **Source:** arXiv:2506.03566, arXiv preprint, 2025.
- **What it does:** Uses several draft layers, each specialized to particular draft positions.
- **Quote:** "multiple position-specialized draft layers to generate tokens at assigned position(s)... each specialist only needs to focus on handling a certain level of draft model feature deviation."
- **Why PARTIAL:** The specialization is split by position ahead of time, not by where the other drafts fail.

#### Context-Aware Assistant Selection for Improved Inference Acceleration with LLMs

- **Source:** arXiv:2408.08470, EMNLP 2024.
- **What it does:** Frames the choice among multiple black-box drafts as a contextual bandit (an online learner that picks one option per context and learns from the reward) and trains the selection policy offline.
- **Quote:** "one can leverage multiple draft models to better cover the expertise of the target, but when multiple black-box draft models are available, selecting an assistant without details about its construction can be difficult."
- **Why PARTIAL:** It states the coverage motivation, but only selects among existing drafts and does not train them. This is the precursor of MetaSD and Not-a-Bandit.

#### Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters

- **Source:** arXiv:2406.16758, EMNLP 2024.
- **What it does:** Trains language-specific drafts.
- **Quote:** "language-specific draft models, optimized through a targeted pretrain-and-finetune strategy"
- **Why PARTIAL, weak:** The drafts are specialized by data and not combined through their predictions.

#### Gumiho: A Hybrid Architecture to Prioritize Early Tokens in Speculative Decoding

- **Source:** arXiv:2503.10135, ICML 2025.
- **What it does:** Uses heterogeneous heads: serial Transformer heads for early tokens and parallel MLP heads for later tokens.
- **Quote:** "we employ a sophisticated Transformer architecture for the early draft heads in a serial configuration... For later tokens, we utilize multiple lightweight MLP heads operating in parallel"
- **Why PARTIAL, weak:** The heads are heterogeneous by architecture, not by complementarity.

#### ResDecode: Accelerating LLM Inference via Residual Decoding Heads

- **Source:** Big Data Mining and Analytics, 2025, DOI 10.26599/bdma.2024.9020074.
- **What it does:** Unknown.
- **Abstract:** Semantic Scholar has no abstract for it.
- **Why listed:** The title suggests residual heads in the Medusa style. It is unverified and worth one look, because "residual" could mean heads that fit what the earlier heads left over.

#### A Unified Framework for Speculative Decoding with Multiple Drafters as a Bandit

- **Source:** Semantic Scholar CorpusId 280982970, no year.
- **Abstract:** Semantic Scholar has no abstract for it.
- **Why listed:** Probably the OpenReview version of MetaSD (arXiv:2604.05417, already known). Its title indicates it selects among drafters rather than training them.

### Near-misses that are not multi-draft complementarity

These are listed so the gaps are clear:

- **ReTrace** (arXiv:2608.29748, 2026) and **Carryover Drafting** (arXiv:2609.14717, 2026) reuse rejected suffixes or rejected hidden states from the previous round inside one drafter. Carryover quote: "recycles rejected target hidden states as temporary KV context". It uses the rejected tokens, but has no second draft.
- **Make Every Draft Count** (arXiv:2602.21224, 2026) turns discarded drafts into reusable tokens within one drafter.
- **LiLiCorr** (arXiv:2608.20530, 2026) co-trains a scorer that correlates the per-position marginals of a single parallel drafter.
- **ResiSpec** (arXiv:2608.24411, 2026) reshapes the verification proposal after early candidates are rejected ("Residual Drift"). It changes verification only, with no training of drafts.
- **Acceptance-Aware Draft Model Training** (arXiv:2609.24150, 2026) trains one draft on an acceptance-length loss.
- **FastEagle** (arXiv:2509.20416, 2025) is a cascade of layers inside one drafter.
- **Cascade Speculative Drafting** (arXiv:2312.11462, NeurIPS) cascades drafts of different sizes. Its abstract and its forward citations show no failure-targeted training.
- **CoSpec: Beyond the Target** (arXiv:2605.24793, 2026) uses reinforcement learning to arbitrate between draft and target tokens. It covers one draft only.
- **DIVERSED** (arXiv:2604.07622, 2026) uses an "ensemble-based verifier that blends the draft and target model distributions". The ensemble is on the verifier side.
- **Blockwise-parallel draft refinement** (arXiv:2404.09221, 2024) analyzes multiple prediction heads and refines their drafts with n-gram or neural language models.

### ADJACENT

#### LLMBoost: Make Large Language Models Stronger with Boosting

- **Source:** arXiv:2512.22309, arXiv preprint, 2025.
- **What it does:** Chain-trains LLMs so that each successor corrects its predecessor's mispredictions, using the predecessor's hidden states, with near-parallel inference.
- **Quote:** "a chain training paradigm progressively fine-tunes connected models with an error-suppression objective, ensuring that each model rectifies the mispredictions of its predecessor with minimal additional computation."
- **Relevance:** The closest boosting analogue. It targets accuracy, not speculative decoding.

#### EnsemW2S: Enhancing Weak-to-Strong Generalization with LLM Ensembles

- **Source:** arXiv:2505.21959, ACL.
- **What it does:** Builds an AdaBoost-like, token-level ensemble of weak models in which each iteration addresses the previous iterations' shortcomings.
- **Quote:** "employs a token-level ensemble strategy that iteratively combines multiple weak experts, systematically addressing the shortcomings identified in preceding iterations."
- **Relevance:** Boosting of small LMs at the token level, but toward a weak-to-strong goal rather than speculative decoding.

#### Co-LLM: Learning to Decode Collaboratively with Multiple Language Models

- **Source:** arXiv:2403.03870, ACL 2024.
- **What it does:** Uses a latent variable to learn, token by token, when a base model defers to an assistant model.
- **Quote:** "We model the decision of which LLM generates the next token as a latent variable... the base LLM automatically learns when to generate itself and when to call on one of the 'assistant' language models"

#### R2R: Small-Large Model Token Routing

- **Source:** arXiv:2505.21600, NeurIPS 2025.
- **What it does:** Trains a router that sends only the path-divergent tokens to the large model.
- **Quote:** "selectively utilizes LLMs only for these critical, path-divergent tokens... identifies divergent tokens and generates token-level routing labels to train the lightweight router."

#### Online Knowledge Distillation with Diverse Peers (OKDDip)

- **Source:** arXiv:1912.00350, AAAI 2020.
- **What it does:** Trains several student networks as peers, with aggregation weights chosen to keep the peers diverse.
- **Quote:** "Learning from distinct target distributions helps to boost peer diversity for effectiveness of group-based distillation."
- **Relevance:** Diversity among multiple students during distillation, outside language models and outside speculative decoding.

#### Other adjacent papers

- **Language Model Cascades: Token-level uncertainty and beyond** (arXiv:2404.10136, ICLR 2024): learned deferral rules for small-to-large LM cascades that use token-level uncertainty.
- **Faster Cascades via Speculative Decoding** (arXiv:2405.19261, ICLR 2025): implements a cascade's deferral rule through speculative execution.
- **Boosted Prompt Ensembles for LLMs** (arXiv:2304.05970, 2023): boosting at the level of prompts. Quote: "chosen in a stepwise fashion to be 'hard' examples on which the previous step's ensemble is uncertain".
- **Collaborative decoding via speculation, CoS** (arXiv:2502.01662, ICML 2025): speeds up multi-model collaborative decoding. Uses no training.
- **Speculate, then Collaborate, CoSD** (arXiv:2502.08020, ICML 2025): a rule decides when an assistant model improves the draft. Uses no training.
- **Big Little Decoder, BiLD** (arXiv:2302.07863, NeurIPS 2023): fallback and rollback policies between a small and a large model.
- **SpecEM** (arXiv:2412.07380, NeurIPS 2024): LLM ensembling in the speculative-decoding style with multiplicative weights. Uses no training.

## What this search did not cover

- **Full texts:** Not read. D^2SD, Jakiro, ResDecode and CoSine are the ones whose method sections could turn out closer than their abstracts suggest.
- **Snowball coverage:** Snowballs for TAPS and D^2SD returned no citing papers, and the Cascade Speculative Drafting snowball returned none through its arXiv id. Cascade Speculative Drafting was re-run through its Semantic Scholar paper id. Very recent work, from 2026-08 and 2026-09, is thinly indexed.
