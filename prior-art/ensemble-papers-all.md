# Ensemble speculative decoding papers

Compiled 2026-10-24. Covers papers that use more than one draft for speculative decoding.

Speculative decoding speeds up a large model (the target): a small draft guesses the next few tokens and the target checks them all in one pass, keeping the ones it agrees with.

## Sources

- Two literature sweeps on 2026-09-23 over Semantic Scholar, OpenAlex, arXiv and the web: over 500 queries, citation checks and full-text reads of method sections.
- A refresh on 2026-10-24:
  - papers citing SpecInfer (505), OSD (136), Ens-EAGLE, Minions, TAPS and TreeGraft
  - 10 Semantic Scholar searches from 2025 on, such as "multi-drafter speculative decoding", "ensemble drafters speculative decoding" and "online ensemble speculative decoding"
  - 17 papers not in the September sweeps were added, judged from abstracts

Papers that use one draft with several heads are listed in their own section, since they are one model rather than an ensemble. Papers that train a single draft with an objective over its candidate set are left out.

In the Checked column:
- "full text" means the method section was read
- "abstract" means only the abstract or a search summary was read

## Online ensembles

"Online" means something changes while the system is serving or training, learning from the target's feedback.

| Paper | arXiv/venue/year | What is online | How many drafts train online | How they're combined |
|---|---|---|---|---|
| OnlineSPEC, Ens-EAGLE | 2603.12617; ICML 2026 | All 3 EAGLE heads train on the target's verification feedback | 3, differing only in learning rate | Hedge weights, served as a weight-averaged head |
| OSD, Online Speculative Decoding, multi-draft variant | 2310.07177; ICML 2024 | Each draft trains on live queries of its own topic or language | One per topic, each updated only on its own topic | A classifier routes each whole query to one draft |
| SpecActor, Fastest-of-N | 2511.16193; 2025 | Draft choice adapts during RL rollouts | Not described in the abstract | Selection that changes as training goes |
| Context-Aware Assistant Selection | 2408.08470; EMNLP 2024 | The selector learns online, as a contextual bandit | 0; the drafts are fixed | One draft per context |
| BanditSpec | 2505.15141; 2025 | A bandit learns online which SD setting to use | 0 | Selection |
| Not-a-Bandit | 2510.20064; 2025 | Online selection with full information from the target's logits | 0 | Selection |
| HedgeSpec | not given | "Full-information online drafter selection. No training." | 0 | Selection |
| MetaSD | 2604.05417; Findings of ACL 2026 | Bandit selection online | 0; drafts fine-tuned offline per task | One draft per step |
| TABED | 2601.20357; EACL 2026 | Draft weights adapt at test time from past mismatches | 0 | Weighted combination |

Only two papers train several drafts online:
- Ens-EAGLE trains all heads on every token.
- OSD trains each draft only on its own topic.

The rest learn online which fixed draft to use.

## Training several drafts

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| SpecInfer, "collective boost-tuning" | 2305.09781; ASPLOS 2024 | Fine-tunes a pool of small drafts one after another. Each new draft trains only on the prompts the earlier drafts got wrong. | Training order plus hard filtering of whole prompt samples: "filters all marked prompt samples and uses all remaining samples in the corpus to fine-tune the next SSM" | Candidates merged into one token tree and verified in one pass | full text |
| Multilingual specialized drafters | 2406.16758; EMNLP 2024 | One draft per language, "optimized through a targeted pretrain-and-finetune strategy" | Training data (language) | Used for different inputs; not combined through their predictions | abstract |
| AdaSpec (multilingual) | AAAI 2026 | Per-language drafters that adapt "both the drafter and vocabulary at decoding time" | Training data (language) | Chosen at decoding time | abstract |
| TAPS | 2603.27027; 2026 | Trains specialists separately: "one trained on 70k MathInstruct examples and one trained on 70k ShareGPT examples" | Training data (domain) | Merged trees and confidence routing | full text |
| MetaSD drafters | 2604.05417; Findings of ACL 2026 | Drafters "fine-tuned on separate task-specific datasets" | Training data (task) | Bandit selection | full text |
| Minions | 2402.15678; 2024 | Distills each small draft on a separate dataset (dialogue, chatbot, finance) | Training data (domain) | Majority-voted speculator | full text |
| Smurfs, "Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding" | SC 2025 | Successor to Minions; "harnesses multiple SSMs to collaboratively predict LLM outputs in multi-task scenarios" | Not described in what was read | Majority vote over the drafts | abstract (search summary) |
| TaskSpec, "Automatic Task Detection and Heterogeneous LLM Speculative Decoding" | 2505.08600; 2025 | Clusters the data into tasks and fine-tunes one LoRA draft per cluster. LoRA is a small add-on adapter trained instead of the full model. | Training data (automatic task clusters) | "an online lightweight prompt classifier to dynamically route prompts to the appropriate draft model" | full text |
| OSD, Online Speculative Decoding | 2310.07177; ICML 2024 | Trains drafts online from the target's feedback; one variant keeps one draft per topic or language: "each draft model is specialized to handle a specific topic" | Training data (topic or language), assigned from outside the loss | Whole queries routed to one draft ("routing at the query level rather than at the token level"); reports a 0.1 to 0.2 gain in token acceptance rate | full text |
| OnlineSPEC, Ens-EAGLE variant | 2603.12617; ICML 2026 | Keeps N=3 EAGLE draft heads, all trained online on the target's verification feedback | Learning rate only ("geometrically spaced learning rates"); every head gets the same loss | Hedge, an online algorithm that weights each learner by its past loss, averages the heads' parameters into one served head | full text |
| D²SD, VP-Drafter | 2606.04446; 2026 | Trains a second, "structurally distinct" diffusion drafter to continue from any prefix length | Architecture and a random prefix-length training scheme ("a truncated geometric prior"), not the first drafter's failures | Shared prefix tree | full text |
| CoSine | 2503.10325; 2025 | Routes requests to "specialized drafters based on their expertise" | Expertise or domain | Routing plus confidence-based token fusion | abstract |

## Picking one draft per request or token

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| Context-Aware Assistant Selection | 2408.08470; EMNLP 2024 | Treats the choice among black-box drafts as a contextual bandit (an online learner that picks one option per context and learns from the reward) | Given: existing black-box drafts. Motivation: "leverage multiple draft models to better cover the expertise of the target" | One draft selected per context; the policy is trained offline | abstract |
| MetaSD | 2604.05417; Findings of ACL 2026 (earlier ENLSP 2024 workshop version) | Bandit selection among heterogeneous drafters | Task-specific fine-tuning | One drafter selected by a bandit | full text |
| BanditSpec | 2505.15141; 2025 | A bandit over SD settings | Not described in the sources | Bandit selection | abstract |
| Not-a-Bandit | 2510.20064; 2025 | Scores every drafter from the target's logits at no extra target cost, so selection has full information | Domain-expert drafters | Selection | abstract |
| HedgeSpec | not given | "Full-information online drafter selection. No training." | Not described | Online selection | abstract |
| DASD, Distributed Adaptive Speculative Decoding | ISDFS 2026 | "a lightweight routing network that dynamically chooses optimal draft models based on input characteristics" | Not trained to differ | Learned router | abstract |
| SpecQuant | 2609.21704; 2026 | Routes queries across quantized variants of a model. Training-free. | Quantization level | Routing | abstract |
| OSD, routing part | 2310.07177; ICML 2024 | Sends each query to the draft for its topic or language | Topic or language data | Query-level routing | full text |
| TaskSpec, router part | 2505.08600; 2025 | Classifier routes each prompt to its task's draft | Task clusters | Prompt-level routing | full text |
| TAPS, routing part | 2603.27027; 2026 | Confidence-based routing between specialists; confidence beats entropy as a routing signal | Domain data | Per-request routing | full text |
| SPIN | 2503.15921; 2025 | Serving system with several heterogeneous small drafts and a learned selector | Different existing small models | Learned per-request selection | abstract |
| D-PROMISE, "Task Profiling and Draft Model Selection" | 2026 | Picks a task-specialized draft per request from records of each draft's skill per task type | Task specialization | Per-request selection by task profile | abstract |
| MemSpec | 2608.10362; 2026 | Draft selection on memory-limited edge devices, keeping likely drafts loaded ahead of time | Different existing drafts | Predicted selection plus memory management | abstract |
| S2D, Sorted Speculative Decoding | 2407.01955; 2024 | Nested sub-models of one network serve as drafts for several targets | Depth of a nested model | Pick a sub-model per target | abstract |
| SpecActor, Fastest-of-N speculation | 2511.16193; 2025 | During RL rollouts, picks and combines draft methods as rollout progresses | Different draft methods | Selection that changes during training | abstract |

## Combining several drafts' guesses

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| SpecInfer, merge-based tree | 2305.09781; ASPLOS 2024 | Merges the drafts' candidates into one token tree | Boost-tuning | Merged token tree; a learned scheduler picks which drafts run | full text |
| In-batch Ensemble Drafting (IbED) | ICLR 2025 workshop (OpenReview 8o7131Lm83) | "combines probability distributions from multiple drafting methods via batch inference during the SD draft phase" | Input variants (for example multimodal vs text-only) of one shared draft model | Mixed probability distributions | abstract |
| TABED, Test-Time Adaptive Ensemble Drafting | 2601.20357; EACL 2026 | Successor to IbED for vision-language models. Training-free. | Different drafting inputs | Weights drafts at test time "by leveraging deviations from past ground truths"; an AdaBoost-style weighting is mentioned | abstract |
| TreeGraft | 2608.26112; 2026 | Two drafters build one tree. "TreeGraft is drafter training-free and does not train additional draft heads." | Different existing drafters | Grafted shared tree | full text |
| TAPS, merged tree | 2603.27027; 2026 | "Merge the two trees under a shared root by concatenating nodes and remapping indices" | Domain data | Merged tree; the sources report it gives the highest acceptance of TAPS's combination methods, and that averaging checkpoints does badly | full text |
| D²SD | 2606.04446; 2026 | The first diffusion drafter's confidence scores locate "the most likely rejection boundary"; the second drafter proposes alternatives there | Architecture, to break the "error homogeneity" of one drafter | "shared-prefix candidates are jointly verified via cascade attention" | full text |
| WhiFlash | 2606.07710; 2026 | An entropy-based token-level router between an autoregressive and a diffusion drafter | Architecture | Per-token routing | abstract |
| CoSine | 2503.10325; 2025 | Routes to specialized drafters, then fuses tokens | Expertise or domain | "confidence-based token fusion mechanism" | abstract |
| Minions | 2402.15678; 2024 | Several distilled small drafts | Separate datasets | Majority-voted speculator | full text |
| Smurfs | SC 2025 | Several small drafts | Not described in what was read | Majority voting | abstract (search summary) |
| Snowflake Arctic hybrid | industry blog | An LSTM speculator combined with suffix decoding | Different method types | Heuristic combination, "not trained to be complementary" | abstract |
| HyCo | 2610.21436; 2026 | On a phone: the server model's multi-token head builds a deep chain, one small LM pass adds alternative branches | Different draft types | One shared tree | abstract |
| DSI, Distributed Speculative Inference | 2405.14105; 2024 | Runs several drafters in parallel across devices; provably faster than ordinary SD | Any given drafters | Speculation parallelism | abstract |
| SLED | 2506.09397; 2025 | Edge devices each draft with their own small model; one server verifies | Different models per device | Shared verifier; one request per device | abstract |
| GoodSpeed | 2512.09963; 2025 | Several heterogeneous draft servers share one verifier, scheduled for fair throughput | Different draft servers | Scheduling, not merging | abstract |

## Chains of drafts of increasing size

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| Cascade Speculative Drafting | 2312.11462; NeurIPS | Vertical and horizontal cascades of drafters; "we do not perform fine-tuning for CS Drafting" | Size: FLAN-T5 small and base plus a bigram model | Cascade | full text |
| Staged Speculative Decoding | 2308.04623; 2023 | A 40M GPT-2 draft plus a Katz trigram model built from that draft's samples | Size and model type | Two-stage cascade | full text |
| Hierarchical Speculative Decoding | 2510.19705; 2025 | "stacks these draft models into a hierarchy, where each model proposes tokens, and the next larger model verifies them" | Size | Verify chain | abstract |
| PyramidSD (3-Model SD) | 2510.12966; 2025 | Adds an "intermediate qualifier model between the draft and target" | Size | Three-level cascade | abstract |
| CAS-Spec | NeurIPS 2025 | "Dynamic Tree Cascade (DyTC) algorithm that adaptively routes the multi-level draft models"; drafts are training-free | Levels of self-speculation | Adaptive routing over the cascade | abstract |
| Faster Cascades via SD | 2405.19261; ICLR 2025 | Runs a cascade's deferral rule through speculative execution, with fixed pre-trained model pairs | Size | Deferral rule at inference | full text |
| SpecRouter | 2505.07680; 2025 | Routes over chains of existing models, with no draft training | Existing models | Routed chains | abstract |

## Ensembles on the verifier side

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| DIVERSED | 2604.07622; 2026 | "learns an ensemble-based verifier that blends the draft and target model distributions" | One draft | Blended verifier | abstract |
| SpecEM | 2412.07380; NeurIPS 2024 | LLM ensembling in SD style with multiplicative weights; no training | Different LLMs | Multiplicative weights | abstract |
| Collaborative decoding via speculation (CoS) | 2502.01662; ICML 2025 | Speeds up multi-model collaborative decoding; no training | Different LLMs | Speculative ensemble | abstract |
| CoSpec, "Beyond the Target" | 2605.24793; 2026 | "trains an arbitration policy via reinforcement learning to decide whether to accept tokens from the draft or target model" | One draft | Learned arbitration | abstract |

## Verifying several drafts at once (theory and algorithms)

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| SpecTr | 2310.15141; NeurIPS | Multi-draft verification; its citing papers found by the sweeps are "verification-side only" | Samples | Verification over several drafts | abstract |
| SpecHub | 2411.05289; EMNLP 2024 | Theory for verifying multiple drafts | Samples | Verification | abstract |
| Towards Optimal Multi-draft SD | 2502.18779; ICLR 2025 | Theory for multi-draft verification; its 20 citing papers are "multi-draft verification only (no training)" | Samples | Verification | abstract |
| Recursive Speculative Decoding | 2402.14160; 2024 | "samples draft tokens without replacement and maximizes the diversity of the tree" | Sampling without replacement from one draft | One tree | abstract |
| List-level distribution coupling | 2506.05632; 2025 | "accept is declared if any one of these samples is identical" | Samples | Verification only | abstract |
| ResiSpec | 2608.24411; 2026 | Reshapes the verification proposal after early candidates are rejected ("Residual Drift") | None; verification only | Verification | abstract |
| Improving Multi-candidate SD | 2409.10644; 2024 | Multi-candidate SD, inference only | Samples | Verification | abstract |
| Multi-draft canonical decomposition | 2410.18234; 2024 | Returned by a query on multi-draft diversity; the sources give only the title | Not described | Not described | abstract |
| Global Resolution | 2511.15898; 2025 | Optimal multi-draft verification via convex minimization | Samples | Verification | abstract |
| SpecTr-GBV | 2604.25925; 2026 | Combines multi-draft and block verification as optimal transport | Samples | Verification | abstract |
| UniVer | 2605.04543; 2026 | Tree verification framed as conditional optimal transport | Samples | Verification | abstract |
| Watermarkable multi-draft sampling | 2609.21858; 2026 | Multi-draft sampling that can carry a watermark | Samples | Verification | abstract |
| Canonical architectures and theoretical limits | 2025 | Theory of multi-draft speculative sampling | Samples | Verification | title only |
| Importance weighted multi-draft sampling | 2025 | Multi-draft sampling via importance weights | Samples | Verification | title only |
| TSLT, distributed SD with sparse logits | 2512.16273; 2025 | Multi-candidate drafting between device and edge with reduced communication | Samples | Verification | abstract |

## Several heads inside one draft

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| Medusa-1/2 | 2401.10774; 2024 | One extra head per future position | Position; loss "ℒ_Medusa-1 = ∑_k −λ_k log p_t^(k)(y_{t+k+1})", λ_k = 0.8^k | Per-head losses; no term linking heads | full text |
| Hydra | 2402.05109; 2024 | Draft heads that depend on the tokens of earlier heads | Position; "draft heads are trained to predict the base model's distribution" | Heads conditioned on earlier heads' tokens at inference | full text |
| Jakiro | 2502.06282; 2025 | Mixture-of-experts (MoE, sub-networks picked by a learned router) heads, so same-depth candidates come from different experts | Architecture: "independent experts generate diverse predictions, effectively decoupling correlations among candidates" | Tree candidates per layer from different experts | full text |
| PosS | 2506.03566; 2025 | "Each position specialist is trained for predicting tokens at its assigned position(s)" | Position | Chained: each specialist uses the previous specialist's features | full text |
| Tensor-decomposition MTP | 2410.17765; 2024 | r expert heads all predict the same n future tokens, trained jointly with a mixture likelihood, for self-speculative decoding | Mixture weights; the paper reports "one expert ... dominates the others" and adds a load-balancing loss | Sample from the mixture | full text |
| DBLast | 2608.05448; 2026 | K category heads, each "a coherent continuation mode" per block | Latent categories trained with a mixture-marginal loss, then an acceptance surrogate | One category sampled at inference; no multi-draft tree | full text |
| Gumiho | 2503.10135; ICML 2025 | Serial Transformer heads for early tokens, parallel MLP heads for later ones | Architecture by position | "full tree attention combines the top-s tokens from each parallel MLP head" | full text |
| Clover | 2405.00263; 2024 | Standard next-token heads; "top-k accuracy of each head" is only a metric | Position | Not described in the sources | full text |
| Clover-2 | 2408.00264; 2024 | Per-head cross-entropy with decay, plus a distillation regularizer | Position | Not described in the sources | full text |
| Falcon | 2412.12639; 2024 | One semi-autoregressive drafter; "L=Lreg+ωdist Ldist" | Position within a block | Single drafter | full text |
| Amphista | 2406.13170; 2024 | "bi-directional attention to enable interaction between different drafting heads" | Position; loss is alignment plus LM | Heads interact through attention | full text |
| CORAL | 2502.16880; 2025 | Per-position cross-entropy | Position | Not described in the sources | full text |
| ReDrafter | 2403.09919; 2024 | One RNN drafter shared across positions | None; diversity comes from beam search | Beam | full text |
| Multi-token prediction (Gloeckle et al.) | 2404.19737; 2024 | "n independent output heads", each at a different offset | Position | Heads predict different positions | full text |
| Blockwise parallel decoding and its drafts | 1811.03115; 2404.09221 | Per-position heads; the later paper refines drafts at inference with n-gram or neural rescoring | Position | Inference-time refinement | full text |
| FastEagle | 2509.20416; 2025 | A cascade of layers inside one drafter with multi-level supervision | Depth | Single drafter | abstract |
| ResDecode | Big Data Mining and Analytics 2025 | "Residual decoding head" is an architectural part for long-range context, not ensemble training | Architecture | Single drafter | abstract |

