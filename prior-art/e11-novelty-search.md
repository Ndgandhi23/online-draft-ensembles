# E11 novelty search (2026-10-26)

Scope: eight ideas behind Experiment 11 (MoE drafts as conditional computation, semi-online adaptation, facility-location spawning, Bayesian fallback, full-information scoring, prefill routing). Earlier surveys (`verdict.md`, `ensemble-speculative-decoding-landscape.md`) were read first; this file does not repeat them.

Method: about 40 WebSearch queries (list at the end) plus abstract-level WebFetch of the closest hits. **Caveat on depth:** fetches returned arXiv abstract pages only, not full texts. Every "not found" and every statement about what a paper does *not* do rests on abstracts and search snippets. Search is US-only and indexes late-2026 papers thinly. I did not do citation snowballing through Semantic Scholar (not available here); snowballing was done through search-result neighbors and related-work snippets only. Treat all "not found" verdicts as medium confidence at best.

## Summary table

| # | Idea | Verdict | Confidence |
|---|---|---|---|
| 1 | MoE / mixture of drafters as conditional computation (route to one expert at 1x cost) | **Partially done.** Per-request routing among specialized drafters exists (TaskSpec, TAPS, OSD, MetaSD, CoSine, AngelSpec). A LoRA-expert drafter bank on a shared trunk with a learned or emergent router was not found. | Medium |
| 2 | Online / semi-online adaptation under shift, forgetting and replay | **Partially done.** Online drafter adaptation is crowded (OSD, OnlineSPEC, Aurora, DVI, EvoSpec, TTS, SpecRoll, 2609.07108). Forgetting, replay, and return-segment analysis was not found in any abstract. | Medium |
| 3 | Online facility location / set cover (Meyerson) spawning experts | **Not found** in ML or SD. Closest are DP-based and novelty-threshold expansion methods (CN-DPM, VariGrow, SEDEM, MixLoRA-DSI). | Medium-high that no one names Meyerson; low that nobody uses an equivalent threshold-spawn rule |
| 4 | Bootstrap / Bayesian posterior ensembles for novelty that triggers spawning or fallback; epistemic uncertainty in SD | **Not found** for the combination. SD uses confidence, entropy, margins, acceptance history, or Thompson sampling over acceptance rates. | Medium |
| 5 | Full-information scoring of all drafters on verified tokens | **Done for selection** (Not-a-Bandit, HedgeSpec). Not found for training or spawning experts with it. | High for selection |
| 6 | Route drafts by the target's prefill / prompt hidden states | **Partially done / mostly not found.** Prefill-activation routing exists for LLM selection (2603.20895). SD routers use token-level target features (WhiFlash), confidence (TAPS), or text classifiers (TaskSpec). | Medium |
| 7 | Dirichlet-process / CRP growth of LoRA experts, in LLMs or SD | **Not found** for LLM LoRA or SD. CN-DPM (2020) does DP expert growth for vision; MixLoRA-DSI does OOD-triggered LoRA expert growth for retrieval. | Medium |
| 8 | Epistemic vs aleatoric decomposition for spec-tree node budgets | **Not found.** Tree budgeting uses drafter confidence only (TALON, CADDTree, AdaptiveSpec, BASTION). | Medium |

## Idea 1: MoE or mixture of draft models as conditional computation

Closest papers:
- **TaskSpec** (2505.08600, 2025). Clusters data into tasks, trains one LoRA draft per cluster, routes each prompt with an online lightweight prompt classifier. This is the closest prior art to "one LoRA expert per regime, routed per request." Differences: the clusters are fixed offline, routing is a classifier on the prompt (not target hidden states), and it is not online or growing.
- **TAPS** (2603.27027, 2026). Domain-specialist drafters (HASS, EAGLE-2), combined by confidence routing or merged trees; checkpoint averaging is worse. Abstract does not say LoRA.
- **OSD** (2310.07177, ICML 2024). One online-trained draft per topic or language, query-level routing.
- **MetaSD** (2604.05417, Findings of ACL 2026). Bandit selection over task-specific drafters.
- **CoSine** (2503.10325), **Jakiro** (2502.06282; MoE inside the draft head, mixed experts, no routing to one at 1x), **DASD** (learned router over drafters), **Minions/Smurfs**.
- **AngelSpec** (2607.25852, 2026). Two drafters specialized by domain (AR on chat, block-diffusion on code and math); no router described in the abstract.
- **Osprey** (2609.09338). Documents the interference and shift problem (EAGLE-3 trained on math: acceptance length 5.06 on math, 1.86 on code). Motivation, not a method.
- **Training Domain Draft Models** (2503.07807). Offline distillation beats online distillation by 11-25% for domain drafters. A direct challenge to online claims; cite and compare.
- **DraftExpert** (2607.24434), **S2-MoE** (2608.15018), **MoE-Spec** (2602.16052). These concern MoE *targets*, not MoE drafters. Not prior art, but a reviewer may confuse the terms; disambiguate in the paper.
- Multi-LoRA serving (Cerebras, Together, Anyscale, InfiniLoRA 2604.07173). Per-request adapter selection is standard practice for the target, so serving a LoRA drafter bank is an engineering extension, not a novelty.

Verdict: **partially done**. "Route each request to one specialized drafter at 1x draft cost" is done (TaskSpec, TAPS, OSD, MetaSD). What is not found: (a) a shared frozen EAGLE trunk plus a LoRA bank with interference-vs-multitask controls (MT, MT-wide parameter-matched); (b) experts that emerge without labels. E11a (the interference gate against a parameter-matched multitask head) is the defensible piece. Note TAPS already reports that mixed-data training is worse than specialists, so the "interference" claim is partly pre-empted; the novelty would be the parameter-matched control and the EAGLE-trunk LoRA form.

## Idea 2: Online / semi-online adaptation, forgetting and replay

Closest papers:
- **OSD** (2310.07177). Distillation on live queries; acceptance +0.1 to +0.65.
- **OnlineSPEC / "When Drafts Evolve"** (2603.12617, ICML 2026). Online-learning framing, optimistic and ensemble variants (Hedge over heads that differ by learning rate).
- **Aurora** (2602.06932, ICML 2026 poster; Together AI). Asynchronous RL with accepted tokens as positive and rejected as negative signal; hot-swap; +1.25x over a static speculator under shift. Abstract mentions no replay, forgetting or multiple speculators.
- **DVI, Draft Verify and Improve** (2510.05421). Verifier accept/reject becomes drafter-head supervision; KL-to-RL schedule. No forgetting analysis in abstract.
- **EvoSpec** (2605.27390). Online curriculum-weighted LoRA alignment plus dynamic vocabulary; a single LoRA; no forgetting discussed in abstract. This is a SINGLE-LoRA online baseline (the SINGLE arm in E11b) and must be cited.
- **OmniDraft** (2507.02659). Cross-vocabulary online drafter; LoRA variants; interleaved variant with a larger buffer of past data to slow label drift (a form of replay, but about acceptance-predictor label drift, not forgetting).
- **Test-Time Speculation** (NeurIPS 2026 poster 150865). Online distillation at test time for long generations.
- **TABED** (2601.20357). Training-free test-time ensemble of drafts for LVLMs using past ground-truth deviations from verification. Notes prior SD adaptation has high cost.
- **RL post-training drafters:** Online Draft Co-Training (2609.07108; single draft, system-level, no forgetting in abstract), SpecRoll (2608.04962; fast/slow memory, updates persistent parameters only after sustained drift), ReSpec (2510.26475), TLT (2511.16665), DAS (2511.13841, suffix tree), EfficientRollout (2606.18967), TIDE (Moreh).

Verdict: **partially done**. Online adaptation with verified tokens is thoroughly covered; the "novelty" of E11b cannot be adaptation itself. Not found in any abstract: explicit forgetting, return-segment, replay-buffer-vs-expert comparisons for drafters. SpecRoll's fast/slow design and OmniDraft's buffer are the nearest to a stability-plasticity treatment. Full texts of Aurora, EvoSpec, OnlineSPEC, SpecRoll and DVI were not read, so a forgetting experiment may be buried there. Check these before claiming the forgetting angle.

## Idea 3: Online facility location / set cover / clustering to spawn experts

Closest papers:
- Online facility location theory: Meyerson 2001; Almanza et al., "Online Facility Location with Multiple Advice" (NeurIPS 2021); Pasteris et al., "Online Learning of Facility Locations" (ALT 2021, 2007.02801). None applied to experts or adapters.
- Expert growth with threshold rules in continual learning: **CN-DPM** (2001.00689, ICLR 2020; spawns an expert when likelihood under existing experts is low; DP-mixture framing, which is closely related to facility location via the DP-means link), **VariGrow** (energy-based novelty to decide growth), **SEDEM** (ICCV 2023; expansion triggered by expert disagreement), **MixLoRA-DSI** (EMNLP 2025; adds LoRA experts only when OOD documents are detected), **Dynamic MoE** (2511.18987), **K-Merge** (2510.13537; capped adapter budget, merge into most similar adapter), PM-LoRA, JumpLoRA.
- Nothing in SD.

Verdict: **not found** under the Meyerson / facility-location name in ML or SD. But "spawn an expert when the nearest one is too far or likely to fail, with a cost threshold" is a well-known pattern (CN-DPM, MixLoRA-DSI). Framing and a competitive-ratio-flavored justification would be new; the mechanism is not. Claim "facility-location spawning" as a principled instantiation, not as a new idea. Keyword evidence is weak here because continual-learning papers often use their own terms (novelty threshold, DP-means).

## Idea 4: Bootstrap / Bayesian posteriors for novelty and OOD triggering; epistemic uncertainty in SD

Closest papers:
- SD uses Bayesian posteriors only for control: **EESD** (2406.03853; Thompson sampling with a Beta posterior over acceptance to decide draft length), **TapOut** (2511.02017; UCB / Thompson bandit over stopping heuristics), **BanditSpec** (2505.15141), MetaSD.
- Confidence/entropy-based length and tree control: EAGLE-2, SVIP, AdaEDL (2410.18351), SpecDec++ (2405.19715; learned acceptance head), Draft Model Knows When to Stop (2411.18462), DySpec, OPT-Tree.
- Ensemble-ish: TABED (LVLM, training-free, weights by past deviations), OnlineSPEC Ens-EAGLE (heads averaged, not used as an uncertainty signal), DIVERSED (2604.07622; ensemble verification, not drafting), Variational SD (2602.05774; ELBO training, no ensemble variance).
- Outside SD: ensemble-spread OOD detection with fallback (SODA-MPC, PMLR v283), SEDEM expert disagreement for expansion. No Poisson-bootstrap-triggered spawning found.

Verdict: **not found** for bootstrap or ensemble posteriors triggering expert spawning or fallback, and not found for ensemble-disagreement (epistemic) signals in SD. Ensemble disagreement as an expansion signal in continual-learning MoE exists in spirit (SEDEM), so the generic idea is not new; its use for fallback to a generalist drafter in SD is. Honest caveat: for an EAGLE draft, the cheap epistemic proxy is the drafter's own confidence, and the literature above shows that is where the field sits; any ensemble signal needs to beat confidence at equal cost.

## Idea 5: Full-information scoring of all drafters on verified tokens

Closest papers:
- **Not-a-Bandit** (2510.20064, ICLR 2026; also called HedgeSpec). Evaluates every drafter from a single verification pass at no extra target cost; no-regret per-query selection; works for single-draft, multi-draft and tree decoding. Per the abstract it selects among existing drafters and does not train them.
- BanditSpec (bandit feedback only), MetaSD (bandit), Context-Aware Assistant Selection (2408.08470).

Verdict: **done for selection**. The "full information instead of bandit feedback" argument in E11 is exactly Not-a-Bandit's contribution; E11 must cite it and not claim it. What is not found: using the all-drafter scores to allocate training (competitive allocation: each verified request trains the expert that covers it best) or to spawn experts. That use is the remaining novelty, and it is related to winner-take-all MoE training.

## Idea 6: Routing by target prefill / prompt hidden states

Closest papers:
- **LLM Router: Rethinking Routing with Prefill Activations** (2603.20895). Routes between LLMs from prefill activations (of an open-weights encoder), to predict correctness. Not SD.
- **WhiFlash** (2606.07710). Token-level router between an AR and a diffusion drafter, using target-side features at the current step or an entropy policy.
- **Latent-LoRA** (2607.23837) and **LoRAuter** (2601.21795): embedding-based or task-embedding LoRA adapter routing for the LLM itself, training-free.
- TaskSpec: prompt classifier. TAPS: confidence. DASD: learned router on "input characteristics". DynaSpec: router over the vocabulary.
- EAGLE-style drafters consume target hidden states per token, but not for choosing a drafter.

Verdict: **partially done / not found in this exact form.** Embedding-based adapter routing (LoRAuter, Latent-LoRA) and prefill-activation routing (2603.20895) exist outside SD. A router in SD that uses the target's own prefill hidden states to pick a drafter was not found; it is a small step beyond TaskSpec's text classifier and would not carry a paper alone.

## Idea 7: DP / CRP mixtures of experts grown online

Closest papers:
- **CN-DPM** (2001.00689, ICLR 2020). Neural experts under a Dirichlet process mixture, expert count grows, task-free; vision classification and generation.
- VariGrow, SEDEM (task-free expansion), MixLoRA-DSI (LoRA experts, OOD-triggered growth), Lifelong-MoE, PMoE, DIMoE-Adapters (2605.07494; predefined expansion), DirMoE and Infinity-MoE (not growth), AM-LoRA, MoLE.
- Nothing in SD.

Verdict: **not found** for CRP or DP-grown LoRA experts in LLMs or SD, but CN-DPM is conceptual prior art for nonparametric expert growth and must be cited. Combined with idea 3 these are the same family (DP-means is the small-variance limit of a DP mixture, and DP-means resembles online facility location), so claiming both separately would be weak.

## Idea 8: Epistemic vs aleatoric uncertainty for tree node budgets

Closest papers (all confidence-based; none separates uncertainty types): **TALON** (2601.07353, NeurIPS 2026), **CADDTree** (2606.01813), **AdaptiveSpec / Margins, Not Windows** (2609.02897), **BASTION** (2605.29727, ICML 2026), **SpecBlock** (2605.07243; rank head sets branching width), EAGLE-2, DySpec, OPT-Tree, Dynamic Delayed Tree Expansion (2602.16994), AdaEAGLE.

Verdict: **not found.** Confidence conflates aleatoric and epistemic; the literature does not decompose them. Confidence in this verdict is medium: the term might appear under "disagreement" or "calibration" phrasing I did not hit. Motivation exists (Jakiro notes Medusa heads share one hidden state, limiting independent disagreement).

## Overall assessment

Looks done (do not claim; cite and use as baselines):
- Routing each request to one specialized drafter (TaskSpec, TAPS, OSD, MetaSD, CoSine).
- Online drafter adaptation from verification (OSD, OnlineSPEC, Aurora, DVI, EvoSpec, SpecRoll, 2609.07108), including single-LoRA online updates (EvoSpec).
- Full-information scoring of all drafters for selection (Not-a-Bandit / HedgeSpec).
- Bayesian posteriors for draft-length control (EESD, TapOut).
- Threshold-based expert spawning in continual learning, including DP-based (CN-DPM) and LoRA (MixLoRA-DSI).

Looks novel and defensible, subject to reading full texts of the neighbors named above:
1. **Forgetting and return-segment analysis of an expert bank versus a single online head with replay, for drafters** (E11b, H11.3). Online drafters are crowded, but none of the abstracts report forgetting, replay, or recurring regimes. This is the strongest angle, but it is also the one most exposed to an unread full text (Aurora, SpecRoll, EvoSpec, OnlineSPEC).
2. **Interference gate with a parameter-matched multitask LoRA head** (E11a). TAPS and Osprey show specialists beat mixed training, but a parameter-matched control on an EAGLE trunk was not found. If the gate fails offline, the paper reduces to the online story.
3. **Using full-information drafter scores to drive competitive training and spawning** (as opposed to selection). Combines Not-a-Bandit's scoring with CN-DPM-style growth, in SD. Novel as a combination; each part has precedent.
4. **Ensemble-posterior (epistemic) fallback to a generalist drafter** and any epistemic node-budget use. Not found, but low prior of paying off versus plain confidence, and it must beat confidence at equal cost.

Weak or low-value as standalone claims: prefill-hidden-state routing (incremental over TaskSpec), CRP/DP framing separate from facility location, and "facility location" as a new mechanism (it is a principled relabeling of novelty-threshold growth).

Safest framing: a measurement paper on whether conditional-computation expert banks beat a single (replay-equipped) online drafter under recurring distribution shift, with matched parameters and serving compute, rather than a "novel MoE drafter" or "novel spawning rule" paper. Also report against Training Domain Draft Models (2503.07807), which found offline domain distillation beating online distillation by 11-25%.

## Confidence and gaps
- Abstract-level only; Aurora, EvoSpec, OnlineSPEC, SpecRoll, DVI, TTS, TaskSpec's LoRA details, and TAPS's routing granularity were not read in full.
- No Semantic Scholar citation snowball (as in the earlier verdict) was run. Recommended next step: pull citing papers of OSD (2310.07177), TaskSpec, Not-a-Bandit and Aurora, and grep their full texts for "forget", "replay", "LoRA", "spawn".
- Several newest papers (Aug-Oct 2026) may be missing from the index.

## Queries run (WebSearch)
Idea 1: "mixture of experts draft model speculative decoding routing LoRA experts drafter"; "LoRA experts for speculative decoding drafter specialized per domain routing prompt embedding"; "multi-domain draft model routing speculative decoding mixture of drafters 2026"; "\"speculative decoding\" \"mixture of LoRA\" drafter"; "mixture-of-experts EAGLE draft head sparse experts drafter acceptance length"; "domain-specialized drafters router speculative decoding serving system adapter per workload online"; "multi-LoRA speculative decoding adapter-swapping drafter per request domain"; "speculative decoding domain shift draft model adapters expert pool grows online 2026 serving" (extended).
Idea 2: "online adaptation draft model speculative decoding distribution shift continual learning verified tokens"; "speculative decoding drafter RL post-training drafter adaptation policy drift"; "Aurora speculator online training from live inference traces catastrophic forgetting replay drafter"; "test-time adaptation draft model speculative decoding forgetting replay buffer domain shift"; "arXiv 2609.07108 speculative decoding RL drafter"; "\"speculative decoding\" draft \"catastrophic forgetting\" online drafter updates"; "drafter continual learning stability plasticity speculative decoding workload drift replay".
Idea 3: "online facility location spawn new LoRA adapters experts continual learning Meyerson"; "online facility location mixture of experts expert growth clustering streaming neural network"; "online set cover learning experts coverage mixture of experts spawn when uncovered streaming"; "DP-means online facility location continual learning prototypes deep learning new cluster threshold lambda expert"; "dynamic expert addition continual learning when new task detected spawn new expert out-of-distribution detection LoRA mixture growing".
Idea 4: "epistemic uncertainty speculative decoding draft tree size dynamic bootstrap ensemble"; "Poisson bootstrap ensemble OOD detection trigger new expert mixture of experts fallback"; "speculative decoding Thompson sampling draft selection posterior uncertainty"; "speculative decoding draft head ensemble disagreement uncertainty adaptive draft length stopping"; "Bayesian speculative decoding drafter posterior ensemble variance acceptance prediction"; "speculative decoding multiple draft heads ensemble disagreement epistemic uncertainty tree expansion Medusa EAGLE"; "online bagging Poisson bootstrap speculative decoding or draft model".
Idea 5: "score all draft models on verified tokens counterfactual full information bandit drafter selection speculative decoding".
Idea 6: "route draft model using target model prefill hidden states speculative decoding router"; "prompt embedding router select LoRA adapter nearest centroid mixture of LoRA retrieval routing training-free LLM".
Idea 7: "Chinese restaurant process mixture of LoRA experts nonparametric growth continual learning LLM"; "Dirichlet process mixture of experts dynamically add experts novelty detection LoRA"; "infinite mixture of experts nonparametric Bayesian continual learning language model adapters Dirichlet process expansion"; "task-free continual learning expansion expert spawn novelty threshold mixture of experts online (CN-DPM, Lee 2020)".
Idea 8: "speculative decoding epistemic aleatoric uncertainty draft tree budget allocation"; plus idea 4 queries.
Other: "self-specialization experts competitive winner-take-all draft models emergent specialization speculative decoding".
WebFetch (abstract pages): 2601.20357, 2609.07108, 2510.20064, 2605.27390, 2606.07710, 2602.06932, 2607.25852, 2603.27027, 2510.05421.
