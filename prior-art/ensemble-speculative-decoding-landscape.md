# Ensemble and multi-draft speculative decoding: the landscape

Compiled 2026-09-23 from two literature sweeps and several full-text checks. Speculative decoding (SD) is a speed-up method: a small draft model proposes tokens and the large target model checks them in one pass, keeping the ones it agrees with.

A lot of work already uses more than one draft. It falls into eight groups:

- building a set of drafts by training each on different data or on earlier drafts' failures;
- picking one draft per request or per token (bandits, routers);
- merging several drafts' candidates at inference;
- several heads or experts inside one draft;
- theory and algorithms for verifying several drafts at once;
- cascades of drafters;
- ensembles on the verifier side;
- single drafts trained with an objective defined over their whole candidate set.

The gap in one sentence: nobody trains several drafts jointly so that together they cover the target's token (a coverage or winner-take-all loss), online or offline. The only failure-targeted set training is SpecInfer's 2023 prompt-level, one-after-another boost-tuning, and no later paper builds on it.

## How to read this

Each category has one table. Every table uses the same columns.

| Column | Meaning |
|---|---|
| Paper | Short name, as the sources use it |
| arXiv/venue/year | arXiv id where the sources give one, then venue and year |
| What it does | One line |
| How drafts are made different | Where the diversity comes from: data, architecture, position, learning rate, training order, or nothing |
| How they're combined | Merged tree, voting, routing, weight averaging, cascade, and so on |
| Checked | "full text" means some check read the method section. "abstract" means only the abstract, a search snippet or a secondary description was read. |

Several papers do more than one thing, for example TAPS trains specialists, routes between them and merges their trees. Such papers appear in each category they fit, and the row says which part is meant.

A "draft tree" means candidates arranged as a tree that the target checks in one pass. A position counts as accepted if any branch matches the target.

## a. Building a set of drafts by training

These papers train more than one draft and use them together. Almost all of them make the drafts differ by giving each one different data. Only SpecInfer makes a draft focus on the others' failures.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| SpecInfer, "collective boost-tuning" | 2305.09781; ASPLOS 2024 | Fine-tunes a pool of small drafts one after another. Each new draft trains only on the prompts the earlier drafts got wrong. | Training order plus hard filtering of whole prompt samples: "filters all marked prompt samples and uses all remaining samples in the corpus to fine-tune the next SSM" | Candidates merged into one token tree and verified in one pass | full text |
| Multilingual specialized drafters | 2406.16758; EMNLP 2024 | One draft per language, "optimized through a targeted pretrain-and-finetune strategy" | Training data (language) | Used for different inputs; not combined through their predictions | abstract |
| AdaSpec (multilingual) | AAAI 2026 | Per-language drafters that adapt "both the drafter and vocabulary at decoding time" | Training data (language) | Chosen at decoding time | abstract |
| TAPS | 2603.27027; 2026 | Trains specialists separately: "one trained on 70k MathInstruct examples and one trained on 70k ShareGPT examples" | Training data (domain) | Merged trees and confidence routing (see sections b and c) | full text |
| MetaSD drafters | 2604.05417; Findings of ACL 2026 | Drafters "fine-tuned on separate task-specific datasets" | Training data (task) | Bandit selection (see section b) | full text |
| Minions | 2402.15678; 2024 | Distills each small draft on a separate dataset (dialogue, chatbot, finance) | Training data (domain) | Majority-voted speculator | full text |
| Smurfs, "Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding" | SC 2025 | Successor to Minions; "harnesses multiple SSMs to collaboratively predict LLM outputs in multi-task scenarios" | Not described in what was read | Majority vote over the drafts | abstract (search summary) |
| TaskSpec, "Automatic Task Detection and Heterogeneous LLM Speculative Decoding" | 2505.08600; 2025 | Clusters the data into tasks and fine-tunes one LoRA draft per cluster. LoRA is a small add-on adapter trained instead of the full model. | Training data (automatic task clusters) | "an online lightweight prompt classifier to dynamically route prompts to the appropriate draft model" | full text |
| OSD, Online Speculative Decoding | 2310.07177; ICML 2024 | Trains drafts online from the target's feedback; one variant keeps one draft per topic or language: "each draft model is specialized to handle a specific topic" | Training data (topic or language), assigned from outside the loss | Whole queries routed to one draft ("routing at the query level rather than at the token level"); reports a 0.1 to 0.2 gain in token acceptance rate | full text |
| OnlineSPEC, Ens-EAGLE variant | 2603.12617; ICML 2026 | Keeps N=3 EAGLE draft heads, all trained online on the target's verification feedback | Learning rate only ("geometrically spaced learning rates"); every head gets the same loss | Hedge, an online algorithm that weights each learner by its past loss, averages the heads' parameters into one served head | full text |
| D²SD, VP-Drafter | 2606.04446; 2026 | Trains a second, "structurally distinct" diffusion drafter to continue from any prefix length | Architecture and a random prefix-length training scheme ("a truncated geometric prior"), not the first drafter's failures | Shared prefix tree (see section c) | full text |
| CoSine | 2503.10325; 2025 | Routes requests to "specialized drafters based on their expertise" | Expertise or domain | Routing plus confidence-based token fusion (see section c) | abstract |

SpecInfer's v1 paper reports a 26.4% and 24.8% improvement in verified tokens per step over "a single pre-trained SSM" for its two draft families. The Figure 2 caption also gives 2.6 vs 7.2 tokens per step, but that figure is an illustrative example, not a measured result.

The ASPLOS version of SpecInfer keeps the merged tree but defers the boost-tuning details to the arXiv version. It lists "voting, bagging, and stacking" as future work. None of SpecInfer's 459 citing papers on Semantic Scholar was found to extend boost-tuning.

## b. Selecting among drafts

These papers keep a pool of drafts and choose one per request or context. The selection methods themselves never train the drafts; where the drafts differ, it is because they were trained on different data beforehand.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| Context-Aware Assistant Selection | 2408.08470; EMNLP 2024 | Treats the choice among black-box drafts as a contextual bandit (an online learner that picks one option per context and learns from the reward) | Given: existing black-box drafts. Motivation: "leverage multiple draft models to better cover the expertise of the target" | One draft selected per context; the policy is trained offline | abstract |
| MetaSD | 2604.05417; Findings of ACL 2026 (earlier ENLSP 2024 workshop version) | Bandit selection among heterogeneous drafters | Task-specific fine-tuning (see section a) | One drafter selected by a bandit | full text |
| BanditSpec | 2505.15141; 2025 | A bandit over SD settings | Not described in the sources | Bandit selection | abstract |
| Not-a-Bandit | 2510.20064; 2025 | Scores every drafter from the target's logits at no extra target cost, so selection has full information | Domain-expert drafters | Selection | abstract |
| HedgeSpec | not given | "Full-information online drafter selection. No training." | Not described | Online selection | abstract |
| DASD, Distributed Adaptive Speculative Decoding | ISDFS 2026 | "a lightweight routing network that dynamically chooses optimal draft models based on input characteristics" | Not trained to differ | Learned router | abstract |
| SpecQuant | 2609.21704; 2026 | Routes queries across quantized variants of a model. Training-free. | Quantization level | Routing | abstract |
| OSD, routing part | 2310.07177; ICML 2024 | Sends each query to the draft for its topic or language | Topic or language data | Query-level routing | full text |
| TaskSpec, router part | 2505.08600; 2025 | Classifier routes each prompt to its task's draft | Task clusters | Prompt-level routing | full text |
| TAPS, routing part | 2603.27027; 2026 | Confidence-based routing between specialists; confidence beats entropy as a routing signal | Domain data | Per-request routing | full text |

The papers above were not found to test whether selection helps when one draft dominates. One of the earlier checks notes that BanditSpec's 16 citing papers and Not-a-Bandit's 5 do not examine this.

## c. Combining drafts at inference

These papers put several drafts' outputs together within a single decoding step: by merging trees, mixing distributions, voting or per-token routing. All of them use drafts that are fixed or trained separately.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| SpecInfer, merge-based tree | 2305.09781; ASPLOS 2024 | Merges the drafts' candidates into one token tree | Boost-tuning (section a) | Merged token tree; a learned scheduler picks which drafts run | full text |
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

D²SD reports one ablation where it reuses the first drafter (DFlash) as the second drafter: that gives acceptance length α = 6.53 and a 4.69× speed-up, and the full method adds another +1.09 α. The paper argues "Resampling the same drafter thus cannot inject information it does not already carry".

## d. Several heads or experts inside one draft

These methods predict with several heads or experts within one draft model. In every case where the sources quote the loss, each head is trained on its own term. No loss ties the heads together so they cover each other.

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

Among these, the tensor-decomposition MTP paper is the closest to a joint objective across same-position heads. It trains with a mixture likelihood and reports the collapse onto one expert that a winner-take-all scheme is meant to avoid.

## e. Multi-draft verification: theory and algorithms

These papers ask how to verify several drafts at once while keeping the target's output distribution exact. None trains the drafts.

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

## f. Cascades and hierarchies of drafters

These papers chain drafts of different sizes, so that a smaller draft drafts for a larger one. The drafts are pre-trained or trained the same way; none is trained on another's failures.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| Cascade Speculative Drafting | 2312.11462; NeurIPS | Vertical and horizontal cascades of drafters; "we do not perform fine-tuning for CS Drafting" | Size: FLAN-T5 small and base plus a bigram model | Cascade | full text |
| Staged Speculative Decoding | 2308.04623; 2023 | A 40M GPT-2 draft plus a Katz trigram model built from that draft's samples | Size and model type | Two-stage cascade | full text |
| Hierarchical Speculative Decoding | 2510.19705; 2025 | "stacks these draft models into a hierarchy, where each model proposes tokens, and the next larger model verifies them" | Size | Verify chain | abstract |
| PyramidSD (3-Model SD) | 2510.12966; 2025 | Adds an "intermediate qualifier model between the draft and target" | Size | Three-level cascade | abstract |
| CAS-Spec | NeurIPS 2025 | "Dynamic Tree Cascade (DyTC) algorithm that adaptively routes the multi-level draft models"; drafts are training-free | Levels of self-speculation | Adaptive routing over the cascade | abstract |
| Faster Cascades via SD | 2405.19261; ICLR 2025 | Runs a cascade's deferral rule through speculative execution, with fixed pre-trained model pairs | Size | Deferral rule at inference | full text |
| SpecRouter | 2505.07680; 2025 | Routes over chains of existing models, with no draft training | Existing models | Routed chains | abstract |

## g. Ensembles at the verification step, and LLM ensembling via SD

Here the ensemble sits on the verifier side, or SD is used to speed up an ensemble of large models. There is still only one draft, or no draft training.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| DIVERSED | 2604.07622; 2026 | "learns an ensemble-based verifier that blends the draft and target model distributions" | One draft | Blended verifier | abstract |
| SpecEM | 2412.07380; NeurIPS 2024 | LLM ensembling in SD style with multiplicative weights; no training | Different LLMs | Multiplicative weights | abstract |
| Collaborative decoding via speculation (CoS) | 2502.01662; ICML 2025 | Speeds up multi-model collaborative decoding; no training | Different LLMs | Speculative ensemble | abstract |
| CoSpec, "Beyond the Target" | 2605.24793; 2026 | "trains an arbitration policy via reinforcement learning to decide whether to accept tokens from the draft or target model" | One draft | Learned arbitration | abstract |

## h. Single draft trained with a set-level objective

These train one draft on an objective defined over several of its candidates, which is the single-model version of coverage training. GTO comes closest.

| Paper | arXiv/venue/year | What it does | How drafts are made different | How they're combined | Checked |
|---|---|---|---|---|---|
| GTO, Group Tree Optimization | 2509.22134; ICLR 2026 | Reward is a smooth max (log-sum-exp) over the expected acceptance lengths of one draft tree's branches; PPO-style update along the longest accepted branch | Branches of one tree | Soft maximum over branches | full text |
| VSD, Variational Speculative Decoding | 2602.05774; 2026 | Samples many draft paths, keeps the ones an acceptance oracle passes, and fits the draft to them (an EM procedure) | Sampled paths | Per-path ELBO (variational lower bound); each path scored on its own | full text |
| HASS, Recall@k ablation | 2408.15766; 2025 | Main loss is Top-K distillation; one ablation trains the draft with a Recall@k surrogate (a smooth top-k coverage loss) | Top-k candidates | Ablation only; Top-K loss "shows the best performance" overall | full text |
| AtSpeed | 2410.05165; 2024 | SD for beam search in recommendation: a step is accepted only if the draft's beams contain all of the target's top-K sequences | Beams | Implemented as reverse KL over the top-K plus a density regularizer | full text |
| GRIFFIN | 2502.11018; 2025 | Masks the loss where the ground-truth token is not in the top-k of earlier positions | Top-k | Mask, per-position loss unchanged | full text |
| SpecBlock | 2605.07243; 2026 | A co-trained "rank head" predicts where the target token falls in the draft's ranking, to set branching width | Top-k | Drafter loss is plain per-position cross-entropy; rank-head gradient is detached | full text |
| LiLiCorr | 2608.20530; 2026 | Reranker over a block drafter's top-K; coverage of the ground truth defines an "oracle prefix" | Top-K | Coverage used as a supervision mask, not maximized | full text |
| DFlash 2 selector | NVIDIA NeMo docs, 2026 | "a cross-entropy over the position's top-k candidates, scored against the ground-truth predecessor" | Top-k | Path-selector loss | abstract (product docs) |
| ViSpec ListMLE term | 2509.15235; 2025 | Ranks the target's top-k order | Top-k | Listwise ranking, one drafter | abstract (product docs) |

On HASS the sources disagree about the numbers (see "Where the sources disagree" below). The main-session full-text read, which is authoritative here, gives Recall@k acceptance lengths of 4.97, 4.76 and 4.87 across its settings, and says the Top-K loss "shows the best performance" overall.

Several single-path acceptance losses were checked and ruled out because they score one chain, not a set.

| Paper | arXiv | Why ruled out | Checked |
|---|---|---|---|
| LK Losses | 2602.23881 | "−log ∑ min(p,q)" on one chain; notes tree construction "is typically implemented as a heuristic inference-time procedure" | full text |
| Acceptance-Aware Draft Model Training | 2609.24150 | Expected-accepted-length and window-TVD losses on one chain; trees only at evaluation | full text |
| Verification-Aware Training (VAT) | 2608.30135 | Weighted loss along a single path | full text |
| Draft-OPD, DVI | 2605.29343, 2510.05421 | On-policy or online updates from rejections, one draft | full text |
| JetSpec | 2606.18394 | SFT / forward KL; tree built at inference | full text |

## Adjacent work outside speculative decoding

These papers use boosting, multiple choice learning (MCL, training K predictors so that only the best one per example gets the loss), diversity losses or token routing, but not as SD drafts.

| Paper | arXiv/venue/year | What it does | Why it matters here |
|---|---|---|---|
| EnsemW2S | 2505.21959; ACL | "a token-level ensemble strategy that iteratively combines multiple weak experts, systematically addressing the shortcomings identified in preceding iterations" | Token-level boosting of small LMs, for weak-to-strong training |
| LLMBoost | 2512.22309; 2025 | Chain-trains models so "each model rectifies the mispredictions of its predecessor" | Closest boosting analogue; targets accuracy |
| BoostLLM | 2605.06117; 2026 | "trains sequential PEFT adapters as weak learners that correct residual errors stage-wise" | Boosting with adapters |
| LoRA-MCL | 2507.10419; 2025 or ICML 2026 | "leverages Multiple Choice Learning (MCL) and the winner-takes-all loss" for language modeling | Winner-take-all over LoRA adapters in LMs |
| CONDOR | 2609.06324; 2026 | Winner-take-all over noise samples so a one-pass block generator in a diffusion LM "can specialize to different continuations" | Closest MCL use near SD; not a drafter |
| Annealed MCL | 2407.15580; NeurIPS 2024 | Annealed winner-take-all | Outside LMs |
| Confident MCL; DMCL | 1706.03475; 1912.10982 | "confident oracle loss"; MCL combined with distillation | MCL variants |
| WTA learners as density estimators | 2406.04706 | WTA hypotheses "quantize optimally the shape of the conditional distribution" | Theory for WTA |
| Mixture Models for Diverse MT | 1902.07816; ICML 2019 | Hard-EM mixture of decoders; "often only one component gets trained" | Documents collapse in WTA-like training |
| GCPO | 2605.11461; 2026 | Rewards a rollout by its contribution to the group | Set-level reward for LLM reasoning |
| R-U-SURE? | 2303.00732; 2023 | Utility maximization over random user intents for code | Cites MCL |
| Online KD with Diverse Peers (OKDDip) | 1912.00350; AAAI 2020 | "Learning from distinct target distributions helps to boost peer diversity" | Diverse students in distillation |
| Online KD via Multi-branch Diversity Enhancement | 2010.00795; 2020 | "Classifier Diversification (CD) loss" between student models | Explicit diversity loss across students |
| Multi-student Diffusion Distillation | 2410.23274; 2024 | "Each student generator is responsible for a subset of the conditioning data" | Students split by data |
| Residual Knowledge Distillation | 2002.09168; 2020 | "the assistant learns the residual error between them" | Residual student |
| Joint Training of Deep Ensembles Fails Due to Learner Collusion | 2301.11323; 2023 | Shows jointly trained ensembles can collude | Risk for any joint draft-set loss |
| Co-LLM | 2403.03870; ACL 2024 | "the base LLM automatically learns when to generate itself and when to call on one of the 'assistant' language models" | Learned token-level deferral |
| CITER | 2502.01976; 2025 | "routes non-critical tokens to an SLM ... critical tokens to an LLM" | Token routing between small and large |
| R2R | 2505.21600; NeurIPS 2025 | Router sends only "critical, path-divergent tokens" to the LLM | Token routing |
| RelayLLM | 2601.05167; 2026 | Small model learns via GRPO to call the LLM "only for critical tokens" | Token routing |
| Speculate, then Collaborate (CoSD) | 2502.08020; ICML 2025 | "an easy-to-learn rule or decision tree to decide when to invoke an assistant model" | Draft plus assistant fusion |
| Big Little Decoder (BiLD) | 2302.07863; NeurIPS 2023 | Fallback and rollback between small and large model | Small/large collaboration |
| Language Model Cascades | 2404.10136; ICLR 2024 | Deferral rules using token-level uncertainty | Cascade deferral |
| FS-GEN | 2024 | Finds "only a small proportion of collaborative interactions ... are necessary" | Small/large collaboration |
| Boosted Prompt Ensembles | 2304.05970; 2023 | Prompts chosen stepwise "to be 'hard' examples on which the previous step's ensemble is uncertain" | Boosting at prompt level |
| Follow the Leader If You Can, Hedge If You Must (AdaHedge, FlipFlop) | 1301.0534; JMLR 2014 | Switches automatically between following the leader and Hedge | Standard fix for Hedge that saturates on one expert |

## What nobody has done

None of the sweeps found any of the following. Each row names the closest existing work and how it differs.

| Gap | Closest existing work | How it differs |
|---|---|---|
| Joint training of several drafts with a coverage or set-level loss, e.g. −log(1 − Π_k(1 − q_k(y*))) | HASS Recall@k ablation; GTO; tensor-decomposition MTP | HASS and GTO train one draft. Tensor-decomposition MTP trains several heads jointly, but with a mixture likelihood, not coverage. |
| Winner-take-all or MCL across drafts or same-position heads | CONDOR; LoRA-MCL; GTO (relaxed max over one tree's branches) | CONDOR and LoRA-MCL are not SD. GTO uses one drafter. |
| Online update of only the winning draft per token | OnlineSPEC Ens-EAGLE; OSD multi-draft variant | Ens-EAGLE: every head gets every update, heads differ only by learning rate, and they are averaged into one. OSD: each draft updates on its own topic, assigned from outside, with whole queries routed to one draft. |
| Using disagreement between drafts to size the tree or pick training tokens | SpecBlock (rank head sets branching width); D²SD (confidence picks the rejection boundary); Draft-OPD (trains on rejection positions) | All use one drafter's own signal, not disagreement between drafts. |
| Equal-compute comparison of a trained set against one strong draft | SpecInfer | Compared only against "a single pre-trained SSM" that was not fine-tuned. |
| Token-level boosting of drafts (weighting tokens earlier drafts got rejected on) | SpecInfer (prompt level); EnsemW2S (token level, not SD) | SpecInfer filters whole prompts. EnsemW2S is not for drafting. |
| Negative-correlation or diversity loss across drafts | Jakiro (diversity from architecture) | Searches for diversity, negative-correlation or decorrelation losses in SD returned 0 hits. |
| Complementary training of EAGLE-style heads that read the target's hidden states | SpecInfer (standalone small LMs); OnlineSPEC (EAGLE heads, same loss) | Neither trains feature-conditioned heads to cover each other. |
| Combining online-trained drafts by their outputs (shared tree or per-token routing) | TAPS, TreeGraft, TABED, WhiFlash | All combine fixed or separately trained drafts. The only online ensemble, Ens-EAGLE, averages weights. |
| Online drafts made to differ on something other than learning rate | TAPS, MetaSD, Not-a-Bandit | Diversity by data or architecture exists only for offline drafts. |
| One learning-rate-free draft (D-Adaptation, Prodigy, Schedule-Free, COCOB) as a baseline against an online ensemble | Ens-EAGLE | A search for learning-rate-free methods applied to drafts found nothing. |

## Where the sources disagree

| Topic | Disagreement | What this document uses |
|---|---|---|
| HASS Recall@k numbers | The sweep 2 arXiv report gives 4.87 for Recall@k against 4.92 for Top-K and calls them "about the same". The main-session full-text read gives 4.97, 4.76 and 4.87 and quotes Top-K as best overall. | The full-text read |
| Jakiro's loss | The sweep 1 web report says the loss has "no expert-specific or diversity term". The sweep 1 arXiv report says it has "a contrastive term between two expert heads", and a sweep 2 query lists "Jakiro contrastive features". | Both views agree there is no diversity or complementarity loss across experts; whether a contrastive term exists is unresolved |
| Cascade Speculative Drafting and Hydra | The OpenAlex report screens them out as "single-draft" methods. The other reports treat them as multi-drafter cascades and multi-head drafters. | Listed in sections f and d |
| Name of 2502.01662 | The sweep 1 web report calls it "Speculative Ensemble". The sweep 1 Semantic Scholar report calls it "Collaborative decoding via speculation, CoS", ICML 2025. | Both names given |
| MetaSD identity | OpenAlex lists "Multi-Drafter Speculative Decoding with Alignment Feedback (MetaSD)", Findings of ACL 2026. Semantic Scholar lists "A Unified Framework for Speculative Decoding with Multiple Drafters as a Bandit" with no abstract, "probably the OpenReview version". | Treated as one paper; not confirmed |
| Venues | LoRA-MCL: 2025 (Semantic Scholar) vs ICML 2026 (web). GTO: arXiv 2025 (arXiv report) vs ICLR 2026 (web, "per papernotes"). | Both given where relevant |
| D²SD training | The sweep 2 arXiv report says it did not read D²SD's training section in full. The sweep 1 web report quotes it: the second drafter samples prefix lengths from a geometric prior, not the first drafter's failures. | The quoted training section |

## Limits of this survey

- Keyword search is weak evidence of absence. In the first sweep, three of the four sources (Semantic Scholar, OpenAlex and arXiv) missed SpecInfer, even though its 2023 abstract says "collectively boost-tuned". Only the web sweep caught it.
- OpenAlex citation data is sparse. For example it lists 34 citing works for Leviathan et al. 2022 and 4 for DistillSpec. It also rate-limited the first sweep before SpecInfer and EAGLE-3 were snowballed. The second OpenAlex sweep (40 queries, 18 snowballs) found no direct hit and added the OSD multi-draft variant; its snowballs were nearly empty for the same reason.
- Papers from August and September 2026 are thinly indexed, especially in Semantic Scholar.
- Most ratings rest on abstracts. Only rows marked "full text" had their method sections read.
- Some papers appear in the query logs by name only, with no description, so they are not placed in the tables: KOALA (2408.08146), P-EAGLE, HeteroSpec, BudgetDraft, and "Global Resolution" (ICLR 2026).
- "Online Draft Co-Training for Speculative Decoding in Large-Scale, Long-Context RL Post-Training" (2609.07108) was checked at abstract level and left out: it co-trains a single draft alongside RL post-training, with no ensemble.
- Every query and candidate quote is in the raw search reports kept alongside this document.
