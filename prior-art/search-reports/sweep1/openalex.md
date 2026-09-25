# OpenAlex prior-art search: complementary draft training

## Verdict

OpenAlex found no DIRECT hit. No indexed abstract describes training several drafts or draft heads with an objective that makes each one cover the others' rejections (boosting, residual, or negative-correlation training). The closest hits are PARTIAL:

- **D^2SD**: a second drafter recovers where the first drafter is likely to be rejected, but only at inference time.
- **Jakiro**: mixture-of-experts (MoE) draft experts built to give diverse candidates, but the diversity comes from architecture, not from targeting failures.
- **Draft routing (DASD, specialized drafters)**: drafts split by domain or language, then routed.

SpecInfer's "collective boost-tuning" was not checked here (see the coverage gaps).

## Coverage and limitations

- **Keyword queries:** 30 (22 relevance-ranked `search=` queries and 8 `title_and_abstract.search` conjunctions).
- **Citation snowballs:** 72 term-filtered `cites:` queries finished before the OpenAlex budget ran out. The API returned HTTP 429 with `x-ratelimit-remaining: 0` and `retry-after: 1586s`. As a result:
  - The snowballs of Chen et al. 2023 (only "divers" ran) and of Cascade Speculative Drafting (unfiltered count only) are incomplete.
  - EAGLE-3 was not snowballed at all.
  - SpecInfer (2305.09781) was never snowballed, so extensions of its "collective boost-tuning" are **not checked by this source**.
  - The dedicated ADJACENT queries (boosting distillation, negative correlation plus distillation, learning to defer) were **not run**. The ADJACENT hits below came up incidentally in the SD keyword queries.
- **Weak citation graph:** OpenAlex's forward-citation data for arXiv SD papers is very sparse. Leviathan et al. 2022 has 34 citing works in OpenAlex, Medusa 13, EAGLE 6, and DistillSpec 4. So snowballing through OpenAlex has low recall, and an empty snowball does **not** show that no follow-up exists.

## Query log

### Keyword queries

| Query | Hit count |
|---|---|
| search: complementary draft models speculative decoding | 2304 |
| search: diverse drafters speculative decoding | 4119 |
| search: multiple draft models speculative decoding training | 3736 |
| search: boosting draft model speculative decoding | 1577 |
| search: ensemble of draft models speculative decoding | 961 |
| search: mixture of experts drafter speculative decoding | 971 |
| search: specialized drafters speculative decoding routing | 922 |
| search: cascade speculative drafting | 8684 |
| search: multi-draft speculative sampling training draft | 13112 |
| search: draft tree diversity speculative decoding | 1159 |
| search: negative correlation draft speculative | 26250 |
| search: residual draft model rejected tokens speculative decoding | 339 |
| search: multiple speculators speculative decoding | 4385 |
| search: assistant models assisted generation multiple | 212890 |
| search: draft heads diversity speculative decoding | 1438 |
| search: heterogeneous drafters speculative decoding | 2000 |
| search: draft model selection speculative decoding | 4012 |
| search: mixture of draft models speculative | 13455 |
| search: collaborative drafting speculative decoding | 2290 |
| search: domain-specific draft models speculative decoding | 3905 |
| search: parallel drafts multiple candidates speculative sampling diversity | 3104 |
| search: proposal model diversity speculative sampling | 16402 |
| T&A: "speculative decoding" AND complementary | 48 |
| T&A: "speculative decoding" AND diversity | 35 |
| T&A: "speculative decoding" AND ensemble | 23 |
| T&A: "speculative decoding" AND boosting | 81 |
| T&A: "speculative decoding" AND drafters | 1053 |
| T&A: "speculative decoding" AND "mixture of experts" | 126 |
| T&A: "speculative sampling" AND "multiple drafts" | 92 |
| T&A: "speculative decoding" AND specialized | 74 |

The `search=` counts are relevance-ranked totals and mostly noise. For each query, only the top 50 results were screened by title.

### Snowballs

Each filter is `cites:W` plus `title_and_abstract.search` for one of these terms: divers, complement, boost, ensemble, drafters, cascade, residual, speciali, multiple draft, mixture.

| Seed (W-id) | Total citing works | Term-filtered hits (sum) |
|---|---|---|
| DistillSpec W4387635845 | 4 | 1 |
| Medusa W4391124766 | 13 | 6 |
| SpecTr arXiv W4387929784 | 4 | 2 |
| SpecTr NeurIPS W7133208942 | 8 | 5 |
| EAGLE W4391335474 | 6 | 7 |
| Leviathan 2022 W4310561894 | 34 | 6 |
| Chen 2023 W4319166707 | 28 | 0 (only "divers" ran) |
| Cascade Spec. Drafting W4389974792 | 2 | not run (budget) |
| CS Drafting NeurIPS W4415796693, EAGLE-3 W7196954301, SpecInfer | not run | not run |

There were 16 unique term-filtered snowball hits: OPT-Tree, BiTA, SMART, Masker, SpecPIM, a self-verification length policy, adaptive block sizing, and others. None is DIRECT or PARTIAL. All are single-draft tree, length, or verification methods.

## Candidates

### D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models

W7163719798, arXiv, 2026.

**Rating: PARTIAL.** It is the closest structural match. A second drafter is deployed specifically at the first drafter's likely rejection points, and both drafters' candidates share one prefix tree. However, the abstract does not describe training the second drafter on the first one's failures.

> "the first diffusion drafter generates a block along with per-position confidence scores that are used to identify the most likely rejection boundary and select the top-K prefix ranges for recovery; the second variable-prefix diffusion drafter re-anchors at each selected prefix and proposes alternative continuations in one batched pass; the resulting shared-prefix candidates are jointly verified via cascade attention."

### Jakiro: Boosting Speculative Decoding with Decoupled Multi-Head via MoE

arXiv 2502.06282 (W4407358710), 2025. There is also a 2026 version (W7166821574).

**Rating: PARTIAL.** Independent MoE experts inside one drafter produce decorrelated tree candidates. The diversity is architectural, not failure-targeted.

> "the candidates at the same step are derived from the same representation, limiting diversity ... we propose Jakiro, leveraging Mixture of Experts (MoE), where independent experts generate diverse predictions, effectively decoupling correlations among candidates."

### Distributed Adaptive Speculative Decoding (DASD)

DOI 10.1109/isdfs69419.2026.11459120, ISDFS 2026.

**Rating: PARTIAL.** A learned router picks among several drafts. The drafts are not trained to complement each other.

> "context-aware draft model selection using a lightweight routing network that dynamically chooses optimal draft models based on input characteristics"

### Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters

EMNLP 2024 (DOI 10.18653/v1/2024.emnlp-main.602).

**Rating: PARTIAL, weak.** It trains a separate drafter per language by data partition. There is no complementarity objective.

> "language-specific draft models, optimized through a targeted pretrain-and-finetune strategy, substantially brings a speedup"

### AdaSpec: Adaptive Multilingual Speculative Decoding

AAAI 2026 (DOI 10.1609/aaai.v40i36.40307).

**Rating: PARTIAL, weak.** It uses per-language drafters that adapt at decoding time.

> "a multilingual speculative decoding framework that dynamically adapts both the drafter and vocabulary at decoding time ... enabling training of drafters for low-resource languages."

### CAS-Spec: Cascade Adaptive Self-Speculative Decoding

NeurIPS 2025 (DOI 10.52202/085713-2182).

**Rating: PARTIAL, weak.** It routes among a hierarchy of drafts, but the drafts are training-free.

> "Cascading a hierarchy of draft models promises further acceleration and flexibility, but the high cost of training multiple models has limited its practical application. ... Dynamic Tree Cascade (DyTC) algorithm that adaptively routes the multi-level draft models"

### Recursive Speculative Decoding

arXiv 2402.14160, 2024.

**Rating: PARTIAL, weak.** It makes one draft's tree more diverse by sampling without replacement, at inference only.

> "samples draft tokens without replacement and maximizes the diversity of the tree"

### Multi-Drafter Speculative Decoding with Alignment Feedback (MetaSD)

ACL Findings 2026 (DOI 10.18653/v1/2026.findings-acl.1629).

**Rating: PARTIAL.** Already known. It does bandit selection over heterogeneous drafters.

### TABED: Test-Time Adaptive Ensemble Drafting

2601.20357. Already known; confirmed present in OpenAlex.

### Learning to Decode Collaboratively with Multiple Language Models (Co-LLM)

ACL 2024 (DOI 10.18653/v1/2024.acl-long.701), arXiv 2403.03870.

**Rating: ADJACENT.** It learns token-level deferral between a base model and assistant models. There is no speculative decoding, and the models are not trained to be complementary.

> "We model the decision of which LLM generates the next token as a latent variable. By optimizing the marginal likelihood ... the base LLM automatically learns when to generate itself and when to call on one of the 'assistant' language models"

### Speculate, then Collaborate (CoSD)

arXiv 2502.08020, 2025.

**Rating: ADJACENT.** A draft model plus a learned rule decides when to invoke an assistant, in order to fuse complementary knowledge. There is no training of complementary drafts.

> "CoSD employs a draft model to generate initial sequences and an easy-to-learn rule or decision tree to decide when to invoke an assistant model to improve these drafts."

### Fast and Slow Generating (FS-GEN)

W4399837065 (arXiv DOI in OpenAlex), 2024.

**Rating: ADJACENT.** It analyzes how often a large and a small model need to collaborate.

> "only a small proportion of collaborative interactions (approximately less than 20% in most instances) are necessary across various methods."

### DIVERSED: Dynamic Ensemble Verification

arXiv 2604.07622, 2026.

**Rating: ADJACENT.** The ensemble is at the verifier (a draft/target blend). There are not multiple drafts.

> "learns an ensemble-based verifier that blends the draft and target model distributions"

### Screened and rejected

These were screened and are not relevant because each is a single-draft method: Hydra, Clover, FastEagle (a layer cascade inside one drafter), Cascade Speculative Drafting (a training-free cascade), HiSpec, DuoDecoding, the Multi-Candidate SD papers, LiLiCorr, VSD, Acceptance-Aware Draft Training, Steering Pretrained Drafters, FlexSpec, SpecQuant, and ECHO.
