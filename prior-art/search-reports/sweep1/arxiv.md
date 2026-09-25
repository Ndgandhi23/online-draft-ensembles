# arXiv prior-art search: complementary draft training for speculative decoding

Source: arXiv API only (export.arxiv.org), 87 queries run 2026-09-23, 3.5 s between requests. Already-known papers from the brief are excluded from the candidate list below.

## Verdict

Nothing DIRECT was found. No arXiv paper found here trains several drafts or draft heads so that each one covers the tokens or positions where the others get rejected (boosting, residual-on-rejections, negative correlation, or a cross-draft diversity loss). The closest are:

- D^2SD (2606.04446): a second drafter used exactly at the first drafter's likely rejection points, but trained on randomly sampled prefix lengths, not on the first drafter's failures.
- Jakiro (2502.06282): MoE experts inside one draft head, meant to give less correlated tree candidates. Diversity comes from the architecture, not from a failure-targeted or diversity loss.
- Partitioned specialists (TaskSpec 2505.08600, PosS 2506.03566, multilingual drafters 2406.16758): split up by task, language or position, not by where other drafts fail.

## Query log

| Query | Sort | Total hits | Returned |
|---|---|---|---|
| `abs:"speculative decoding" AND abs:complementary AND abs:draft` | relevance | 16 | 16 |
| `abs:"speculative decoding" AND (abs:diverse OR abs:diversity) AND (abs:drafters OR abs:"draft models" OR abs:"draft heads")` | relevance | 60 | 50 |
| `abs:"speculative decoding" AND (abs:boosting OR abs:boosted)` | relevance | 31 | 31 |
| `abs:"speculative decoding" AND abs:ensemble AND abs:draft` | relevance | 5 | 5 |
| `abs:"speculative decoding" AND abs:"negative correlation"` | relevance | 0 | 0 |
| `abs:"speculative decoding" AND abs:residual AND abs:drafter` | relevance | 10 | 10 |
| `abs:"speculative decoding" AND (abs:"multiple drafters" OR abs:"multiple draft models" OR abs:"multiple drafts")` | relevance | 31 | 31 |
| `abs:"speculative decoding" AND (abs:specialized OR abs:specialist) AND (abs:drafters OR abs:"draft models")` | relevance | 25 | 25 |
| `abs:"speculative decoding" AND abs:"mixture of experts" AND abs:draft` | relevance | 18 | 18 |
| `abs:"speculative decoding" AND abs:heterogeneous AND abs:draft` | relevance | 22 | 22 |
| `abs:"speculative decoding" AND abs:cascade` | relevance | 18 | 18 |
| `abs:"hierarchical drafting" OR abs:"hierarchical speculative"` | relevance | 5 | 5 |
| `abs:"speculative sampling" AND (abs:drafters OR abs:"multiple draft")` | relevance | 5 | 5 |
| `abs:"assisted generation" AND (abs:"assistant models" OR abs:multiple)` | relevance | 15 | 15 |
| `abs:"draft-then-verify" AND (abs:multiple OR abs:diverse)` | relevance | 16 | 16 |
| `abs:"multi-draft" AND (abs:train OR abs:training)` | relevance | 1 | 1 |
| `abs:"draft tree" AND (abs:diverse OR abs:diversity)` | relevance | 6 | 6 |
| `abs:"rejected tokens" AND abs:draft` | relevance | 11 | 11 |
| `abs:"speculative decoding" AND abs:"draft heads" AND (abs:diversity OR abs:diverse OR abs:complementary)` | relevance | 0 | 0 |
| `abs:speculator AND (abs:multiple OR abs:ensemble OR abs:diverse)` | relevance | 959 | 50 |
| `abs:"speculative decoding" AND abs:router AND abs:drafters` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"domain-specific" AND abs:drafter` | relevance | 1 | 1 |
| `abs:"speculative decoding" AND (abs:diverse OR abs:diversity OR abs:complementary) AND (abs:drafters OR abs:"draft models" OR abs:"draft heads")` | date desc | 69 | 69 |
| `abs:"speculative decoding" AND (abs:"multiple drafters" OR abs:"multiple draft models" OR abs:"multiple drafts" OR abs:"multi-drafter" OR abs:"multi-draft")` | date desc | 36 | 36 |
| `abs:"speculative decoding" AND (abs:ensemble OR abs:boosting OR abs:mixture) AND (abs:draft OR abs:drafter OR abs:drafters)` | date desc | 52 | 52 |
| `abs:"speculative decoding" AND (abs:cascade OR abs:cascaded OR abs:hierarchical) AND abs:draft` | date desc | 28 | 28 |
| `abs:"speculative decoding" AND abs:"draft heads"` | relevance | 11 | 11 |
| `abs:"speculative decoding" AND abs:heads AND (abs:diversity OR abs:diverse OR abs:independent OR abs:decoupled)` | relevance | 14 | 14 |
| `abs:"speculative" AND abs:drafter AND (abs:"where the" AND abs:fails)` | relevance | 3 | 3 |
| `abs:"speculative decoding" AND (abs:"hard tokens" OR abs:"difficult tokens") AND abs:draft` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"mixture of drafters"` | relevance | 0 | 0 |
| `abs:"speculative decoding" AND (abs:"expert drafters" OR abs:"draft experts" OR abs:"multiple experts")` | relevance | 3 | 3 |
| `abs:"speculative decoding" AND abs:"multi-head" AND abs:draft` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"multiple candidate" AND abs:train` | relevance | 4 | 4 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance" AND abs:"multiple" AND abs:"draft models" AND abs:training` | relevance | 21 | 21 |
| `abs:"speculative decoding" AND abs:"second draft"` | relevance | 0 | 0 |
| `abs:"speculative decoding" AND abs:"error" AND abs:"previous" AND abs:drafter` | relevance | 1 | 1 |
| `abs:"speculative decoding" AND abs:"collaborative" AND abs:drafters` | relevance | 2 | 2 |
| `abs:boosting AND abs:distillation AND (abs:students OR abs:multiple) AND (cat:cs.CL OR cat:cs.LG)` | relevance | 143 | 50 |
| `abs:"learning to defer" AND abs:token AND abs:"language model"` | relevance | 0 | 0 |
| `abs:"collaborative decoding" AND abs:"small model"` | relevance | 2 | 2 |
| `abs:"token-level" AND abs:routing AND abs:"small" AND abs:"large" AND abs:"language model"` | relevance | 13 | 13 |
| `abs:"co-llm" OR ti:"learning to decode collaboratively"` | relevance | 2 | 2 |
| `abs:"negative correlation learning" AND (abs:distillation OR abs:"language model")` | relevance | 0 | 0 |
| `abs:"multiple students" AND abs:distillation AND abs:diversity AND (cat:cs.CL OR cat:cs.LG)` | relevance | 7 | 7 |
| `abs:"boosted" AND abs:"knowledge distillation" AND (cat:cs.CL OR cat:cs.LG)` | relevance | 153 | 50 |
| `abs:"residual" AND abs:"students" AND abs:teacher AND abs:ensemble AND abs:distillation` | relevance | 2 | 2 |
| `abs:"small language models" AND abs:ensemble AND abs:complementary AND abs:"large language model"` | relevance | 1 | 1 |
| `abs:"speculative" AND (abs:"small models" OR abs:"small language models") AND abs:complementary` | relevance | 1 | 1 |
| `abs:"multi-token prediction" AND (abs:diversity OR abs:diverse) AND abs:heads` | relevance | 7 | 7 |
| `abs:"speculative decoding" AND abs:"tree" AND abs:"diversity"` | relevance | 23 | 23 |
| `abs:"speculative decoding" AND abs:"coverage" AND (abs:draft OR abs:drafter)` | relevance | 8 | 8 |
| `abs:"speculative decoding" AND (abs:"deferral" OR abs:defer) ` | relevance | 6 | 6 |
| `abs:"speculative decoding" AND abs:"specialized drafters"` | date desc | 2 | 2 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND (abs:"diversity loss" OR abs:"diversity-aware" OR abs:"diversity regularization" OR abs:"diversity-promoting")` | relevance | 0 | 0 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:orthogonal AND abs:draft` | relevance | 11 | 11 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"multiple" AND abs:"small models"` | relevance | 5 | 5 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"jointly train"` | relevance | 2 | 2 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"failure" AND abs:drafter` | relevance | 3 | 3 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND abs:"acceptance" AND abs:"multi-draft"` | date desc | 10 | 10 |
| `abs:"draft" AND abs:"verify" AND abs:boosting` | relevance | 18 | 18 |
| `abs:"speculative decoding" AND abs:"mixture" AND abs:"drafts"` | relevance | 25 | 25 |
| `abs:"speculative decoding" AND (abs:routing OR abs:router) AND (abs:drafter OR abs:drafters OR abs:"draft models")` | date desc | 16 | 16 |
| `abs:"speculative decoding" AND abs:"multiple" AND abs:"draft heads"` | date desc | 3 | 3 |
| `ti:boosting AND (ti:"language model" OR ti:LLM OR ti:"language models") AND (abs:weak AND abs:learners)` | relevance | 1 | 1 |
| `abs:"weak-to-strong" AND abs:boosting AND abs:"language model"` | relevance | 3 | 3 |
| `abs:"ensemble" AND abs:"small language models" AND abs:"match" AND abs:"large"` | relevance | 3 | 3 |
| `abs:"proxy" AND abs:"residual" AND abs:"small model" AND abs:"large model" AND abs:decoding` | relevance | 0 | 0 |
| `abs:drafters AND (abs:complementary OR abs:complement)` | relevance | 8 | 8 |
| `abs:drafter AND abs:rejection AND (abs:second OR abs:recovery OR abs:correction) AND abs:speculative` | relevance | 5 | 5 |
| `abs:"speculative decoding" AND (abs:"correction head" OR abs:"corrector" OR abs:"error correction") AND abs:draft` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"mixture of attentions"` | relevance | 1 | 1 |
| `abs:"speculative decoding" AND (abs:"multiple drafters" OR abs:"drafter pool" OR abs:"pool of drafters" OR abs:"drafter ensemble" OR abs:"ensemble of drafters" OR abs:"ensemble of draft")` | date desc | 2 | 2 |
| `abs:"speculative decoding" AND abs:"draft" AND (abs:"specialize" OR abs:"specialization")` | date desc | 27 | 27 |
| `(ti:speculative OR ti:drafting) AND (ti:ensemble OR ti:boosting OR ti:complementary OR ti:diverse OR ti:mixture OR ti:collaborative OR ti:multi-drafter OR ti:drafters)` | date desc | 57 | 57 |
| `abs:"speculative decoding" AND abs:"expert" AND abs:"drafter" AND abs:"gating"` | relevance | 0 | 0 |
| `abs:"parallel drafting" AND abs:"multiple" AND abs:"drafters"` | relevance | 9 | 9 |
| `abs:"speculative decoding" AND abs:"tokens" AND abs:"underrepresented" OR (abs:"speculative decoding" AND abs:"long tail" AND abs:drafter)` | relevance | 2 | 2 |
| `(abs:"multi-draft" OR abs:"multiple drafts" OR abs:"multi-candidate") AND (abs:learn OR abs:learned OR abs:trained) AND (abs:diverse OR abs:diversity)` | relevance | 15 | 15 |
| `(abs:speculative) AND (abs:adaboost OR abs:"gradient boosting" OR abs:"boosting-style" OR abs:"boosting-inspired")` | relevance | 6 | 6 |
| `abs:"speculative decoding" AND (abs:"hard examples" OR abs:"hard samples" OR abs:"reweight" OR abs:"reweighting") AND abs:draft` | relevance | 3 | 3 |
| `abs:"speculative decoding" AND abs:"residual" AND abs:"draft model" AND abs:train` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"multiple" AND abs:"EAGLE" AND (abs:ensemble OR abs:combine OR abs:combining)` | relevance | 2 | 2 |
| `abs:"speculative decoding" AND abs:"disagree" AND (abs:drafters OR abs:"draft models")` | relevance | 1 | 1 |
| `abs:"speculative decoding" AND abs:"domain" AND abs:"drafters" AND abs:"router"` | date desc | 0 | 0 |
| `abs:"multiple" AND abs:"draft" AND abs:"negative correlation"` | relevance | 0 | 0 |
| `(abs:"speculative decoding" OR abs:"speculative sampling") AND (abs:complementary OR abs:diverse) AND abs:"draft"` | date desc | 98 | 98 |

## Candidates

### DIRECT

None found.

### PARTIAL

| arXiv id | Date | Title | What it does |
|---|---|---|---|
| 2606.04446 | 2026-06-03 | D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models | A second, structurally different drafter proposes alternatives at the first drafter's predicted rejection boundary. The two drafters' candidates share one prefix tree that the target verifies. |
| 2502.06282 | 2025-02-10 | Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE | Uses MoE experts in the draft head so that same-depth tree candidates come from different experts, which reduces their correlation. |
| 2505.08600 | 2025-05-13 | Automatic Task Detection and Heterogeneous LLM Speculative Decoding (TaskSpec) | Clusters the data into tasks, fine-tunes one draft per cluster, and routes each prompt with a classifier. |
| 2506.03566 | 2025-06-04 | POSS: Position Specialist Generates Better Draft for Speculative Decoding | Uses several draft layers, each trained for its assigned draft position(s). |
| 2406.16758 | 2024-06-24 | Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters | Trains a separate draft model for each language. |

Quotes:

- **2606.04446 (D^2SD)**, abstract: "the first diffusion drafter generates a block along with per-position confidence scores that are used to identify the most likely rejection boundary and select the top-K prefix ranges for recovery; the second variable-prefix diffusion drafter re-anchors at each selected prefix and proposes alternative continuations in one batched pass; the resulting shared-prefix candidates are jointly verified via cascade attention."
  - Method (training is not failure-targeted): "For each training example we sample a prefix length from a truncated geometric prior (6) with biasing toward shorter prefixes." It also says: "we introduce a structurally distinct VP-Drafter (Variable-Prefix Drafter) trained to produce continuations from any prefix length within the block."
  - Motivation: "Resampling the same drafter thus cannot inject information it does not already carry; closing the remaining gap requires a model with a different inductive bias."
  - Why only PARTIAL: the two drafters work together at inference, targeted at the first drafter's rejection points, but the second drafter is never trained on the first one's rejections.
- **2502.06282 (Jakiro)**, abstract: "the candidates at the same step are derived from the same representation, limiting diversity ... we propose Jakiro, leveraging Mixture of Experts (MoE), where independent experts generate diverse predictions, effectively decoupling correlations among candidates."
  - Method: "We use a combined loss function to train the autoregressive draft model." The loss is Smooth-L1 on features plus cross-entropy, plus a contrastive term between two expert heads.
  - Why only PARTIAL: there is no diversity or complementarity loss across experts, and no failure-targeted training.
- **2505.08600 (TaskSpec)**, method: "Based on the clustered task-customized dataset, we trained a set of heterogeneous draft models, each specialized in handling a class of downstream tasks." Also: "an online lightweight prompt classifier to dynamically route prompts to the appropriate draft model." The drafts are partitioned by data cluster, not by each other's failures.
- **2506.03566 (POSS)**, method: "Each position specialist is trained for predicting tokens at its assigned position(s), and only needs to handle an expected level of feature deviation at that position." The specialists are partitioned by position, and each one is chained on the previous specialist's features: "A specialist is trained on the position using the previous step specialist feature." Each specialist is conditioned on the previous one's outputs, but is not weighted toward the previous one's rejections.
- **2406.16758**, abstract: "language-specific draft models, optimized through a targeted pretrain-and-finetune strategy, substantially brings a speedup." The drafts are partitioned by language.

### Weaker PARTIAL or near-miss (multiple drafts or heads, no deliberate complementarity)

| arXiv id | Date | Title | Note |
|---|---|---|---|
| 2510.19705 | 2025-10-22 | Fast Inference via Hierarchical Speculative Decoding | Stacks existing drafts into a verify-chain: "stacks these draft models into a hierarchy, where each model proposes tokens, and the next larger model verifies them". There is no joint or complementary training. |
| 2510.12966 | 2025-10-14 | 3-Model Speculative Decoding (PyramidSD) | Adds an "intermediate qualifier model between the draft and target". It is a cascade, not complementary training. |
| 2312.11462 | 2023-12-18 | Cascade Speculative Drafting | Vertical and horizontal cascades of drafters, with no complementary training. |
| 2402.05109 | 2024-02-07 | Hydra: Sequentially-Dependent Draft Heads | Draft heads conditioned on earlier heads' tokens. The objective is accuracy, not complementarity. |
| 2406.13170 | 2024-06-19 | Amphista | "bi-directional attention to enable interaction between different drafting heads". The objective is accuracy. |
| 2505.07680 | 2025-05-12 | SpecRouter | Routes over chains of existing models, with no draft training. |
| 2609.21704 | 2026-09-18 | SpecQuant | Routes queries across quantized variants. Training-free. |

### ADJACENT (outside SD, or single-draft failure-focused)

| arXiv id | Date | Title | What it does | Quote |
|---|---|---|---|---|
| 2403.03870 | 2024-03-06 | Learning to Decode Collaboratively with Multiple Language Models (Co-LLM) | Latent-variable token-level deferral between a base LLM and assistant models | "the base LLM automatically learns when to generate itself and when to call on one of the 'assistant' language models to generate, all without direct supervision" |
| 2410.23274 | 2024-10-30 | Multi-student Diffusion Distillation | Several students each distilled on a subset of the conditioning data | "Each student generator is responsible for a subset of the conditioning data, thereby obtaining higher generation quality for the same capacity." |
| 2010.00795 | 2020-10-02 | Online KD via Multi-branch Diversity Enhancement | Explicit diversity loss across student models | "we use the Classifier Diversification(CD) loss function to strengthen the differences between the student models and deliver a better ensemble result" |
| 1912.00350 | 2019-12-01 | Online Knowledge Distillation with Diverse Peers (OKDDip) | Peers with distinct aggregation targets, to keep them diverse | "Learning from distinct target distributions helps to boost peer diversity for effectiveness of group-based distillation." |
| 2605.29343 | 2026-05-28 | Draft-OPD: On-Policy Distillation for Speculative Draft Models | One drafter, retrained on its own rejection positions (failure-focused, but not multi-draft) | "replays drafting from the verification-exposed error positions ... focusing training on the draft-induced errors that limit speculative acceptance" |
| 2505.21600 | 2025-05-27 | R2R: Small-Large Model Token Routing | Router trained on SLM/LLM divergent tokens | "selectively utilizes LLMs only for these critical, path-divergent tokens" |
| 2502.01976 | 2025-02-04 | CITER | RL-trained token-level router between an SLM and an LLM | "routes non-critical tokens to an SLM for efficiency and routes critical tokens to an LLM" |
| 2601.05167 | 2026-01-08 | RelayLLM | SLM learns via GRPO to invoke the LLM for critical tokens | "dynamically invokes the LLM only for critical tokens via a special command" |
| 2605.24793 | 2026-05-24 | Beyond the Target: CoSpec | RL arbitration between draft and target tokens | "trains an arbitration policy via reinforcement learning to decide whether to accept tokens from the draft or target model" |
| 2502.08020 | 2025-02-11 | Speculate, then Collaborate (CoSD) | Training-free draft and assistant fusion using a rule or decision tree | "an easy-to-learn rule or decision tree to decide when to invoke an assistant model to improve these drafts" |

## What was searched (vocabulary)

- **Framing of the task:** speculative decoding, speculative sampling, assisted generation, draft-then-verify.
- **Draft vocabulary:** complementary, complement, diverse, diversity, diversity loss or regularization, boosting, boosted, AdaBoost, gradient boosting, residual, cascade, cascaded, hierarchical, negative correlation, specialized, specialist, specialization, mixture of experts, mixture of drafters, mixture of attentions, ensemble, ensemble of drafters, drafter pool, heterogeneous, multiple drafters, multi-drafter, multi-draft plus training, draft heads plus diversity, multi-head, router or routing plus drafters, rejected tokens, second draft, correction or recovery drafter, hard tokens, reweighting, disagree, coverage, orthogonal, jointly train, long tail.
- **Adjacent:** boosting plus distillation plus students, learning to defer, collaborative decoding, token-level routing, Co-LLM, negative correlation learning, multiple students plus diversity, boosted KD, ensembles of small LMs.

The key queries were also re-run sorted by submission date (max 100) to catch papers through September 2026.
