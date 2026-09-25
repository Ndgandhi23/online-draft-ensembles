# OpenAlex sweep: multiple-choice drafts for speculative decoding

## Verdict

OpenAlex turned up no DIRECT hit. No indexed work trains a set of drafts, or several draft heads for the same position, with a set-level loss: no coverage loss, oracle/MCL loss, winner-take-all (WTA) loss or "at least one correct" loss. I found no single draft trained with a top-k coverage objective either. The multi-draft speculative-decoding (SD) papers OpenAlex surfaced fall into three groups:

- **Drafts specialized from outside the loss.** OSD routes each query to a draft by topic or language. OnlineSPEC's drafts differ only in learning rate.
- **No training of the drafts at all.** These papers choose among drafts (MetaSD, Not-a-Bandit, TABED) or change how verification works (SpecHub, UniVer, ResiSpec, list-level coupling).
- **One shared tree built from several drafts.** TreeGraft does this, but it does not train the drafts jointly.

MCL/WTA only shows up outside SD, in vision, trajectory prediction, acoustic modeling, VQA distillation and diverse NLG.

Coverage caveat: OpenAlex has very few citation links for 2024–2026 arXiv papers. Leviathan et al. 2023 shows only 34 citing works, and Medusa only 13. Forward snowballs (lists of papers that cite a seed paper) on SD seeds are therefore close to useless. The keyword queries carry most of this sweep.

## Run notes

- **Rate limiting.** OpenAlex's search cluster was throttled ("Anonymous search is temporarily rate-limited while the search cluster is under elevated load"). I honored Retry-After, waiting at least 60 s and retrying up to 3 times. About 125 requests went out in total, 429 responses included.
- **Queries not run.** None. Every planned query and snowball ran. `"winner-take-all" speculative decoding` failed once after 3 retries; I re-ran it successfully later.
- **Extra step.** I pulled the complete citing sets of 7 SD/MTP seeds using the non-search `cites:` filter and checked them locally (next section). Nothing relevant came up.

## Query log

TA = `filter=title_and_abstract.search:`. A snowball is `filter=cites:<seed>,title_and_abstract.search:<term>`. Seeds: MCL 2012 = W2148985659, sMCL 2016 = W2467684189, Medusa = W4391124766, MTP (Gloeckle 2024) = W4396821494.

### Snowballs

| Query | Hits |
|---|---|
| snowball MCL2012 x speculative | 0 |
| snowball MCL2012 x draft | 0 |
| snowball MCL2012 x decoding | 13 (trajectory / motion / NLG; none SD) |
| snowball MCL2012 x language model | 6 |
| snowball sMCL x speculative | 0 |
| snowball sMCL x draft | 0 |
| snowball sMCL x decoding | 3 |
| snowball sMCL x language model | 2 |
| snowball Medusa x speculative | 4 |
| snowball Medusa x draft | 3 |
| snowball Medusa x decoding | 4 |
| snowball Medusa x language model | 9 |
| snowball MTP x speculative | 0 |
| snowball MTP x draft | 0 |
| snowball MTP x decoding | 1 |
| snowball MTP x language model | 7 |
| cites sMCL, all (no term filter) | 30 |
| cites MCL2012, all (first 50 of 159 shown) | 159 |

### Full citing sets checked locally

| Seed | Citing works in OpenAlex |
|---|---|
| Leviathan 2211.17192 | 34 |
| Chen 2302.01318 | 28 |
| SpecInfer 2305.09781 | 4 |
| EAGLE 2401.15077 | 6 |
| Blockwise 1811.03115 | 7 |
| Medusa 2401.10774 | 13 |
| MTP 2404.19737 | 9 |

None of these citing works is relevant.

### Keyword queries (40)

| Query | Hits |
|---|---|
| TA: "multiple choice learning" speculative | 0 |
| TA: "multiple choice learning" draft | 0 |
| TA: "multiple choice learning" "language model" | 3 (Bi-MCQ, irrelevant) |
| TA: "multiple choice learning" distillation | 4 |
| TA: "multiple choice learning" "multi-token prediction" | 0 |
| TA: "multiple choice learning" decoding | 2 |
| TA: "multiple choice learning" transformer | 2 |
| TA: "multiple choice learning" "large language" | 0 |
| TA: "stochastic multiple choice learning" | 7 |
| TA: "winner-take-all" speculative decoding | 1 (irrelevant) |
| TA: "winner-takes-all" "language model" | 55 (none relevant) |
| TA: "winner-take-all" "language model" heads | 4 |
| TA: "winner-take-all" distillation hypotheses | 0 |
| TA: "winner-takes-all" distillation | 4 |
| TA: "relaxed winner-take-all" | 2 |
| TA: "annealed winner-take-all" | 2 |
| TA: "parallel decoding" "winner-take-all" | 1 |
| TA: "oracle loss" "language model" | 2 |
| TA: "oracle loss" draft | 0 |
| TA: "multi-hypothesis" "language model" winner | 2 |
| TA: "multiple drafts" speculative decoding training | 21 |
| TA: "multi-draft" speculative decoding | 20 |
| TA: speculative decoding "multiple draft models" | 5 |
| TA: "mixture of drafters" | 12 (all off-topic) |
| TA: "draft heads" speculative decoding diversity | 0 |
| TA: ensemble "draft heads" speculative decoding | 0 |
| TA: "mixture of experts" drafter speculative decoding heads | 7 |
| TA: speculative decoding coverage loss | 3 |
| TA: speculative decoding "top-k" loss draft training | 2 |
| TA: speculative decoding draft "top-k" coverage | 0 |
| TA: "draft tree" training objective acceptance | 0 |
| TA: "multi-candidate" speculative draft training | 0 |
| TA: speculative decoding "diverse drafts" | 3 |
| TA: speculator ensemble specialization speculative decoding | 0 |
| TA: "at least one" draft speculative decoding loss | 0 |
| TA: "set-level" loss speculative decoding | 0 |
| TA: speculative decoding boosting drafts | 51 |
| TA: "multi-token prediction" "multiple heads" oracle | 0 |
| TA: "multi-token prediction" "speculative decoding" heads loss | 2 |
| TA: "blockwise parallel decoding" heads diversity | 0 |

## DIRECT candidates

None found.

## PARTIAL candidates

### Online Speculative Decoding (OSD)

- **ID:** arXiv 2310.07177 (W4387596095). ICML 2024, arXiv 2023.
- **Rating:** PARTIAL. It uses several drafts that specialize, but the specialization comes from outside the loss (query clustering). There is no joint or set-level objective, and routing is per query, not per token or per tree.
- **What it does:** It keeps distilling drafts online from target feedback. In one variant it trains one draft per topic or language and routes each query to that draft.
- **Full-text quote:** "each draft model is specialized to handle a specific topic. Upon receiving a new request, the query is first classified using some classification models to determine its relevant topic. Subsequently, the query is directed to the appropriate draft model". Also: "we perform routing at the query level rather than at the token level."

### OnlineSPEC / "When Drafts Evolve: Speculative Decoding Meets Online Learning"

- **ID:** arXiv 2603.12617 (W7136242041). 2026.
- **Rating:** PARTIAL. It has several drafts and trains them online from verification feedback. The drafts differ only in learning rate. Each is trained on the same per-draft loss, and a Hedge meta-learner merges their weights into one draft. There is no coverage, oracle or winner-only objective, and no shared multi-draft tree.
- **What it does (Ens-EAGLE):** It keeps N=3 EAGLE draft heads with geometrically spaced learning rates and combines them with Hedge.
- **Method quote (Sec. 3.3):** "we maintain multiple draft heads with different learning rates as base learners, and use Hedge algorithm (Freund & Schapire, 1997) as the meta learner to combine outputs."
- **Method quote (App.):** "All draft models can be updated in parallel within each iteration, incurring no additional training overhead compared to a single draft model update. The meta-learner is formed via an exponentially weighted sum of the base learners. The new weights of meta learner is updated as w_t = Σ_i p_t^i · w_t^i, where p_t^i ∝ exp(−ε Σ_s f_t(w_s^i))".

This is the nearest match to the "online, verification-feedback, multiple drafts" part of the idea. However, every draft gets the gradient on every token, so nothing is trained winner-only, and the drafts are averaged rather than pooled into one tree.

## Below PARTIAL: SD work that surfaced but does not train drafts jointly for coverage

Several of these are already on the brief's known list. They are listed here only to confirm OpenAlex found them.

| Paper | ID | What it does | Quote |
|---|---|---|---|
| MetaSD, "Multi-Drafter SD with Alignment Feedback" | 2604.05417; W7152933355 | Chooses among heterogeneous drafters with a bandit; drafters are not co-trained | "framing drafter selection as a multi-armed bandit problem" |
| TreeGraft | 2608.26112; W7204578379 | Drafters of different costs build one shared draft tree; a stronger drafter rescores | "drafters of different costs jointly construct a shared draft tree" (no joint training objective in abstract) |
| TABED | 2601.20357; W7126106137 | Ensembles several drafts at test time, weighted by past deviations; training-free | "dynamically ensembles multiple drafts obtained via batch inference by leveraging deviations from past ground truths ... while remaining training-free" |
| Not-a-Bandit | 2510.20064; W4416245062 | Online drafter selection; scores all drafts without extra target calls | "competes with the best draft model in hindsight for each query" |
| Jakiro | 2502.06282; W4407358710 | MoE experts produce same-step candidates; diversity comes from architecture | "independent experts generate diverse predictions, effectively decoupling correlations among candidates" |
| SpecBlock | 2605.07243; W7160969047 | Block drafter with a rank head that sets per-position tree width | Loss is per-position CE plus rank-bucket CE: "L = Σ_k L^draft_k + L^rank"; "The rank head is supervised with cross-entropy against this label". No set-level candidate loss |
| Towards Optimal Multi-draft SD / SpecHub / UniVer / ResiSpec / List-level coupling | 2502.18779, 2411.05289, 2605.04543, 2608.24411, NeurIPS 2025 (10.52202/085713-0197) | Verification / sampling theory for several candidates; no draft training | ResiSpec: "reforms the proposal distribution during verification" |
| DASD | 10.1109/isdfs69419.2026.11459120 | A routing network picks one draft model per input | "context-aware draft model selection using a lightweight routing network" |
| SLED | 10.1145/3769102.3770608 | Edge devices with diverse drafts share one verifier server (a systems paper) | "draft multiple candidate tokens locally using diverse draft models" |

## ADJACENT: MCL/WTA outside SD

| Paper | ID | Year / venue | What it does | Quote |
|---|---|---|---|---|
| Learning to Specialize with Knowledge Distillation for VQA | W2889796598 | 2018 (NeurIPS 2018, from memory; OpenAlex lists SNU repository) | MCL plus distillation; non-assigned models imitate their base model | "learn specialized models with knowledge distillation under a multiple choice learning (MCL) framework, where training examples are assigned dynamically to a subset of models for updating network parameters" |
| DMCL: Distillation Multiple Choice Learning | arXiv 1912.10982 | 2019 arXiv; 2021 version in OpenAlex (venue not listed) | MCL ensemble of modality networks with cooperative distillation | "a novel Distillation Multiple Choice Learning framework for multimodal data, where different modality networks learn in a cooperative setting" |
| Stochastic MCL for Acoustic Modeling | 10.1109/ijcnn.2018.8489454 | IJCNN 2018 | sMCL on a speech ensemble that predicts senones (a token-level classification task, close to LM output heads) | "all submodels are jointly trained to cooperatively optimize the loss objective by a Stochastic Multiple Choice Learning approach" |
| Confident Multiple Choice Learning | W2963154279 | ICML 2017 | Confident oracle loss to reduce MCL overconfidence | "new loss, i.e., confident oracle loss" |
| Towards Oracle Knowledge Distillation with NAS | 10.1609/aaai.v34i04.5866 | AAAI 2020 | Student imitates the ensemble teacher's oracle | "an oracle knowledge distillation loss ... where a student network is learned to imitate oracle performance of the teacher" |
| Mixture Content Selection for Diverse Sequence Generation | 10.18653/v1/d19-1308 | EMNLP 2019 | Diverse seq2seq; cites MCL (no abstract in OpenAlex) | — |
| End-to-End Content and Plan Selection for Data-to-Text | 10.18653/v1/w18-6505 | INLG 2018 | Diverse ensembling (MCL-style) for NLG | "a training method based on diverse ensembling to encourage models to learn distinct sentence templates" |
| Annealed WTA for Motion Forecasting | arXiv 2409.11172 | 2024 | Annealed WTA loss for multi-hypothesis prediction | "Multiple Choice Learning (MCL) architectures and Winner-Takes-All (WTA) training objectives" |

## Summary for the parent agent

- **DIRECT:** none in OpenAlex.
- **PARTIAL:** two papers.
  - OSD (2310.07177) has topic-specialized drafts, routed per query, with no joint loss.
  - OnlineSPEC (2603.12617, Ens-EAGLE) trains 3 draft heads online from verification feedback. They differ only in learning rate, all are updated on every token, and they are Hedge-averaged into one draft.
- **Top ADJACENT:**
  - MCL+KD for VQA (Mun et al. 2018)
  - DMCL (1912.10982)
  - sMCL for acoustic modeling (IJCNN 2018)
  - Confident MCL (ICML 2017)
  - Oracle KD (AAAI 2020)
- **Open according to OpenAlex:**
  - the joint coverage loss −log(1 − Π_k(1 − q_k(y*))) over several drafts or heads
  - per-token winner-take-all or MCL training of drafts
  - winner-only online updates from verification feedback
  - pooling specialized MCL drafts into one shared tree
- **Partly taken:** several drafts updated online from verification feedback (OnlineSPEC, OSD), several drafts in one shared tree (TreeGraft), and diverse same-step candidates from architecture (Jakiro).
- **Caveat:** OpenAlex covers 2025–2026 arXiv SD papers poorly, especially their citations. This negative result is weak evidence on its own.
