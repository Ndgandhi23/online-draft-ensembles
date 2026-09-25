# Prior-art web search: complementary draft training for speculative decoding

Search date: 2026-09-23. Tools: WebSearch and WebFetch only (arxiv.org abs/html/pdf pages fetched to read papers; PDFs converted locally with pdftotext when WebFetch could not parse them).

## Verdict

The core idea is already published. SpecInfer (Miao et al., arXiv 2305.09781, v1 May 2023; ASPLOS 2024) trains a pool of small draft models ("SSMs") one after another. Each new draft is fine-tuned only on the prompts where the drafts before it failed to match the LLM. The drafts' candidates are then merged into one token tree that the LLM verifies in a single pass. That is boosting-style, failure-targeted draft training followed by combination in a shared draft tree, done offline. This is the proposed idea almost exactly.

What SpecInfer does not do, and what is still open as far as this search found:

- It works at the prompt level, not the token level.
- It uses hard filtering, not weighted boosting or negative correlation.
- It uses standalone small LMs (OPT-125M, LLaMA-160M), not EAGLE-style feature-conditioned draft heads.
- It does not compare against one stronger draft at equal compute. It compares only against a single pre-trained SSM.
- It has no learned per-token router and no mixing of distributions.
- In later versions the boost-tuning is a side feature. The ASPLOS version defers its description to the arXiv version.

## Query log

| # | Query | What came back |
|---|---|---|
| 1 | complementary draft models speculative decoding trained on rejected tokens of another draft | Draft-OPD (2605.29343), Acceptance-Aware training (2609.24150), GRIFFIN. All train a single draft. |
| 2 | boosting draft models speculative decoding | SpecDec++, "Designing Draft Models". "Boosting" here means speedup, not the ensemble method. |
| 3 | diverse drafters ensemble speculative decoding multiple draft models trained jointly | MetaSD, OnlineSPEC, DIVERSED (2604.07622), Specialized Drafters (EMNLP 2024), ENLSP MetaSD workshop version |
| 4 | mixture of experts drafter speculative decoding routing specialized draft models | DraftExpert (2607.24434), MoE-target self-speculation papers. Not relevant. |
| 5 | "negative correlation" draft heads speculative decoding diversity | Jakiro (2502.06282), LiLiCorr (2608.20530), DBLast, Hydra |
| 6 | residual drafter trained on errors of first drafter speculative decoding cascade | D²SD (2606.04446), Carryover Drafting (2609.14717), FastEagle (2509.20416), ReDrafter, Faster Cascades |
| 7 | "multiple draft heads" diversity loss speculative decoding tree candidates | Jakiro, TreeGraft, MoE-Spec, DARTree |
| 8 | second draft model trained where first draft is rejected speculative decoding complementary | D²SD, Carryover, Variational SD, Spec-AUF |
| 9 | site:openreview.net multiple drafters speculative decoding complementary | MetaSD (ENLSP / OpenReview), multi-draft OT, TriSpec, QSpec |
| 10 | site:openreview.net ensemble of draft models speculative decoding diversity | In-batch Ensemble Drafting (ICLR 2025 workshop), OSD, CAS-Spec, OmniDraft |
| 11 | site:aclanthology.org multiple drafters speculative decoding 2025 | MetaSD (Findings ACL 2026), MASSV, Mamba Drafters |
| 12 | "Speculative Decoding and Specialized Drafters" routing specialized drafters | MetaSD, WhiFlash, VIA-SD |
| 13 | specialized drafters trained on different domains router … mixture of drafters | TAPS, domain draft best practices (2503.07807), Osprey |
| 14 | "mixture of drafters" speculative decoding | Mixture of Attentions (2410.03804). No paper uses the exact phrase. |
| 15 | "draft ensemble" OR "ensemble of drafters" … training objective | Ens-EAGLE (known), Draft-OPD, FastEagle, VSD |
| 16 | … drafters "cover" each other's failures heterogeneous drafters | HeteroSpec, MetaSD. No new hit. |
| 17 | multi-draft speculative sampling train drafts to be diverse "diversity" training objective | Multi-draft canonical decomposition (2410.18234), multilingual specialized drafters |
| 18 | hard token reweighting draft model training where draft is rejected "boosting" | VSD, Draft-OPD, "Draft, Verify & Improve". All single-draft. |
| 19 | speculator ensemble "assisted generation" multiple assistant models combine | Speculative Ensemble (2502.01662), HF universal assisted generation |
| 20 | In-batch Ensemble Drafting … | IbED (ICLR 2025 workshop), the precursor of TABED |
| 21 | … drafts "trained sequentially" each drafter focuses on tokens previous drafter mispredicts | Hydra, CTC drafter. No sequential-boosting hit. |
| 22 | decorrelated draft heads … multiple EAGLE heads diverse candidates | Jakiro, KOALA (2408.08146), P-EAGLE |
| 23 | "multi-drafter" OR "multiple drafters" joint training "complementary" 2026 | TreeGraft, TAPS, CORAL, MetaSD |
| 24 | "set-level" loss … "at least one" draft accepted training | Acceptance-aware EAL/WTV losses, LK losses. Single draft. |
| 25 | github multiple draft models speculative decoding ensemble boosting drafters | NeMo draft co-training PR, Learning-to-Draft repo. The search summary also mentioned "an ensemble of small drafters to construct token trees", which led to SpecInfer. |
| 26 | SpecInfer "collective boost-tuning" small speculative models adaptive boosting | SpecInfer arXiv / CMU / OpenReview copies. **DIRECT hit.** |
| 27 | "boost-tuning" speculative models follow-up multiple SSMs | Only SpecInfer. No follow-up that reuses boost-tuning was found. |
| 28 | ES-FoMo workshop speculative decoding multiple draft models diverse drafters | Mamba drafters, MetaSD |
| 29 | ENLSP workshop 2024 2025 … drafters ensemble complementary training | MetaSD bandit (ENLSP 2024), online draft co-training (2609.07108) |
| 30 | Co-LLM learning to decode collaboratively token-level deferral | Co-LLM (ACL 2024), CITER |
| 31 | boosting knowledge distillation multiple students trained on teacher residuals | Multi-teacher KD papers. Nothing on multiple students. |
| 32 | "Residual Knowledge Distillation" assistant learns residual error | RKD (2002.09168) |
| 33 | gradient boosting language models ensemble small LMs sequentially trained on errors | LLMBoost (2512.22309), BoostLLM (2605.06117) |
| 34 | … multiple small models "each specializing" … learned router trained jointly drafters | CITER, SpecRouter (2505.07680), R2R |
| 35 | site:openreview.net draft heads "diversity" … tree coverage loss ICLR 2026 | Learning-to-Draft, SSD, vocabulary trimming. No hit. |
| 36 | Snowflake Arctic speculator multiple speculators blog | Arctic LSTM + suffix hybrid (a heuristic combination, not trained to be complementary) |
| 37 | "multiple draft models" … "trained to" disagree OR complement | HedgeSpec, LTD, SpecHub. No hit. |
| 38 | speculative decoding "ensemble distillation" drafters diverse students | AdaSPEC, DIVERSED, SpecKD |
| 39 | HedgeSpec … | HedgeSpec: full-information online drafter selection. No training. |
| 40 | training draft model for multi-draft speculative sampling objective … diverse proposals | EAL/WTV losses, Global Resolution (ICLR 2026) |
| 41 | "draft" "speculative decoding" "AdaBoost" OR "boosted" drafters | TABED-AdaBoost weighting (known; it weights drafts but does not train them) |
| 42 | … two drafters "complementary" trained residual "second drafter" rejected positions 2026 | Carryover, SpecDiff-2, Spec-AUF |
| 43 | github.com … "multiple drafters" OR "multi-drafter" OR "draft ensemble" implementation | vLLM/SGLang issues, CTC-drafter. No complementary-training repo found. |
| 44 | "collectively boost-tuned" OR "boost-tuned" drafters speculative | No follow-up beyond SpecInfer |
| 45 | … "hard examples" second draft model data filtering … pool of draft models | AdaSPEC (2510.19779). It filters hard tokens for one draft. |
| 46 | site:openreview.net "draft models" "complementary" … NeurIPS 2025 withdrawn | Speculative Verification, DiffuSpec (withdrawn), PyramidSD. No hit. |

## Candidates

### DIRECT

#### SpecInfer: collective boost-tuning

- **Source:** arXiv 2305.09781 (v1 16 May 2023, v2 Aug 2023, v4 Apr 2024); ASPLOS 2024. https://arxiv.org/abs/2305.09781v1
- **Authors:** Miao, Oliaro, Zhang, Cheng, Wang, Wong, Chen, Arfeen, Abhyankar, Jia (CMU)
- **What it does:** It fine-tunes a pool of small drafts one after another. Each new draft is trained only on the prompt samples that the earlier drafts got wrong. The drafts' outputs are then merged into one token tree, and the LLM verifies the whole tree in parallel.
- **Quote from v1, §3.1:** "SpecInfer first fine-tunes one SSM at a time to the fullest and marks all prompt samples where the SSM and LLM generate identical subsequent tokens. Next, SpecInfer filters all marked prompt samples and uses all remaining samples in the corpus to fine-tune the next SSM to the fullest. By repeating this process for every SSM in the pool, SpecInfer obtains a diverse set of SSMs whose aggregated output largely overlaps with the LLM's output on the training corpus."
- **Quote on offline training:** "In our evaluation, we perform collective boost-tuning offline on publicly available datasets."
- **Quote on results (v1, §6.4):** "we fine-tuned four SSMs over the OpenWebText Corpus using collective boost-tuning on top of the pre-trained OPT-125M and LLaMA-160M models … show an overall improvement of 26.4% and 24.8% respectively compared to using only a single pre-trained SSM."
- **Figure 2 caption (v1):** "When using a single SSM … 2.6 tokens on average … By collectively boost-tuning three SSMs, the average number of verified tokens per LLM decoding step is improved to 7.2."
- **ASPLOS version (v4), "Merge-based token tree construction":** it keeps the same procedure and adds: "in addition to boosting, there are several other ensemble learning methods (e.g., voting, bagging, and stacking) … that can be used to combine the outputs from multiple SSMs, and we leave the exploration as future work." The v4 abstract no longer mentions boost-tuning, and the evaluation defers to the arXiv version ("we describe how SpecInfer collectively boost-tunes multiple SSMs in [28]").
- **Limits relative to the idea:**
  - Samples are filtered per prompt, not reweighted per token.
  - The drafts are separate small LMs, not EAGLE-style heads.
  - There is no equal-compute comparison against one larger or stronger draft.
  - There is no router and no mixing of distributions. The only combination is merging into one token tree.

### PARTIAL

#### D²SD: dual diffusion draft models

- **Source:** arXiv 2606.04446, Jun 2026 (Zhang et al.)
- **What it does:** A second, structurally different drafter (the VP-Drafter) proposes alternative branches at the positions where the first drafter (DFlash) is predicted to fail. The motivation is stated explicitly as the "error homogeneity" of branches sampled from one drafter.
- **Why only PARTIAL:** complementarity comes from the second drafter's architecture, its variable-prefix training and where it is placed at inference. It is not trained on DFlash's rejections. The VP-Drafter samples prefix lengths from a geometric prior and uses a distance-decayed cross-entropy loss.
- **Quote:** "rather than reuse DFlash for the second branch, we introduce a structurally distinct VP-Drafter (Variable-Prefix Drafter) trained to produce continuations from any prefix length within the block … giving the cascade a different inductive bias from the first draft."
- **Quote:** "effective branching requires more than just increasing the sample count; it requires statistically informed recovery at likely rejection points using a model with a distinct inductive bias."
- **Ablation:** reusing DFlash as the second drafter gives α 6.53 and a 4.69× speedup. Full D²SD adds a further +1.09 α.

#### Jakiro: decoupled multi-head drafting via MoE

- **Source:** arXiv 2502.06282, Feb 2025
- **What it does:** It uses mixture-of-experts heads in an EAGLE-style drafter so that same-depth tree candidates come from different experts.
- **Why only PARTIAL:** diversity is built into the architecture. There is no diversity loss.
- **Quote (from the search summary of the paper):** "candidates at the same step are derived from the same representation, limiting diversity … Jakiro leverages Mixture of Experts (MoE), where independent experts generate diverse predictions, effectively decoupling correlations among candidates."
- **Training (fetched method summary):** a combined Smooth-L1 plus cross-entropy loss, with no expert-specific or diversity term.

#### Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters

- **Source:** arXiv 2406.16758; EMNLP 2024 (Yi, Kim, Jeung, Chang, Yun)
- **What it does:** It trains one drafter per language and uses them for different inputs.
- **Why only PARTIAL:** the drafts differ because of their training data. They are not trained on each other's failures.
- **Quote:** "language-specific draft models, optimized through a targeted pretrain-and-finetune strategy, substantially brings a speedup in inference time."

#### In-batch Ensemble Drafting (IbED)

- **Source:** OpenReview 8o7131Lm83; ICLR 2025 workshop. The precursor of the known TABED.
- **What it does:** It mixes the distributions of several drafting input variants (for example multimodal and text-only) of one shared draft model.
- **Why only PARTIAL:** there is no complementary training.
- **Quote:** "combines probability distributions from multiple drafting methods via batch inference during the SD draft phase."

### Checked and not a hit

- **Carryover Drafting** (2609.14717, Sep 2026): one drafter learns to use rejected hidden states. The fetched summary says it is "not multiple drafters". At most ADJACENT.
- **Draft-OPD** (2605.29343) and **Acceptance-Aware training** (2609.24150): single-draft training that treats rejected tokens separately. ADJACENT at most.
- **AdaSPEC** (2510.19779): the opposite of the idea. It removes hard tokens from training for a single draft.
- **LiLiCorr** (2608.20530): one drafter plus a learned correlation scorer. Not multiple drafts.
- **HedgeSpec** and **Speculative Ensemble** (2502.01662): selection or ensembling at inference only. No complementary training.
- **FastEagle** (2509.20416): cascaded layers inside one drafter, with multi-level supervision. Not complementary.
- **Snowflake Arctic** LSTM + suffix hybrid: a heuristic combination of an LSTM speculator and suffix decoding. Not trained to be complementary.

### ADJACENT (outside speculative decoding, or single-draft)

#### Residual Knowledge Distillation

- **Source:** arXiv 2002.09168, 2020
- **What it does:** A student imitates the teacher, and an assistant model learns the residual between them (S + A ≈ T).
- **Quote (from the search summary):** "the assistant learns the residual error between them."

#### Co-LLM: Learning to Decode Collaboratively with Multiple Language Models

- **Source:** arXiv 2403.03870; ACL 2024
- **What it does:** It learns token-level deferral between models as a latent variable.
- **Quote (from the search summary):** "the base LLM automatically learns when to generate itself and when to call on one of the assistant language models."

#### LLMBoost and BoostLLM

- **Sources:** LLMBoost arXiv 2512.22309; BoostLLM arXiv 2605.06117
- **What they do:** Boosting applied to LLMs. BoostLLM trains adapters in sequence to correct residual errors, stage by stage.
- **Quote (from the search summary):** "trains sequential PEFT adapters as weak learners that correct residual errors stage-wise."

#### CITER

- **Source:** arXiv 2502.01976
- **What it does:** Token-level routing between a small and a large model.
- **Quote (from the search summary):** "a small model handles 'easy' tokens … large model is invoked only for 'hard' tokens."

#### Draft-OPD

- **Source:** arXiv 2605.29343
- **What it does:** Single-draft training that treats rejected proposals separately.
- **Quote:** "rejected tokens focus learning on draft-induced errors that limit speculative acceptance."

## Item 6: named methods checked for complementary training

None of these trains drafts or heads to be complementary.

| Method | What was found | Key quote |
|---|---|---|
| Hydra (2402.05109) | No. Every head is trained on the same self-distillation objective. Heads depend on earlier heads at inference only. | "we train on a self-distillation objective where the draft heads are trained to predict the base model's distribution" |
| Medusa-2 (2401.10774) | No. It uses a weighted sum of per-head cross-entropy losses (λ_k = 0.8^k) plus the backbone LM loss, with no term linking heads. | "ℒMedusa-2=ℒLM+λ0ℒMedusa-1" |
| Cascade Speculative Drafting (2312.11462) | No. The drafts are not trained at all: FLAN-T5 small/base plus a bigram model. | "we do not perform fine-tuning for CS Drafting, and the generation is conducted in a zero-shot manner." |
| ReDrafter (2403.09919) | No. It is one RNN drafter with shared weights across positions, trained by distillation. Diversity comes from beam search. | "Since the parameters of the draft heads are shared, the number of parameters remains constant" |
| Faster Cascades via SD (2405.19261) | No. It uses fixed pre-trained model pairs and adds a deferral rule at inference. | "We also do not claim to develop a new state-of-the-art method for fast LM inference." |
| Staged Speculative Decoding (2308.04623) | No. The drafts are a 40M GPT-2 trained on the same data and a Katz trigram model built from that draft's samples. Neither is trained on the other's failures. | "a small (40M) parameter GPT-2 draft model trained on the same, and a Katz backoff trigram model … as the draft2 model." |
| Clover (2405.00263) | No. It uses standard next-token training with the target model frozen. | "Both models are trained with all weights frozen in the target model." |
| Gumiho (2503.10135) | No. Serial and parallel heads are trained jointly on ShareGPT, with no inter-head objective. | "Target LLMs are fixed during training, with only the draft heads being trained." |
| HASS (2408.15766) | No. It is one draft trained with Top-K distillation and context alignment. | "HASS accelerates the decoding stage without adding inference overhead through harmonized objective distillation and harmonized context alignment." |
| Mixture of Attentions (2410.03804) | No. It is one draft; "mixture" refers to the attention design. | "a more grounded architecture for small models by introducing a Mixture of Attentions for SD" |
| Falcon (2412.12639) | No. It is one semi-autoregressive drafter trained with Coupled Sequential Glancing Distillation. | "fortifies inter-token dependencies within the same block" |
| EAGLE-3 (2503.01840) | No. It is one draft trained with training-time test and multi-layer feature fusion. | "replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test" |

## What was not found

Nothing found does any of the following:

- token-level boosting or AdaBoost weighting of later drafts on the tokens that earlier drafts get rejected on;
- a negative-correlation or diversity loss across separately trained draft models or EAGLE-style heads;
- a complementary cohort compared against one stronger draft at equal compute.

No GitHub repository or blog (vLLM, SGLang, NVIDIA, Snowflake, Hugging Face) describing trained complementary draft ensembles was found. OpenReview (including withdrawn submissions), ACL Anthology, ENLSP and ES-FoMo searches turned up only selection- or routing-based multi-drafter work (MetaSD, IbED) beyond what is listed above.
