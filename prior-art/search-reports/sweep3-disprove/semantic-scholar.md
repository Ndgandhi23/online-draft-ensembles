# Sweep 3 (adversarial): Semantic Scholar

Scope: Semantic Scholar only (bulk boolean search plus forward-citation snowballs). Run on 2026-09-25. The goal was to disprove this claim: "no work trains several separate drafts or draft heads jointly with a set-level loss (coverage, WTA/MCL/oracle/min, or diversity/negative correlation) for draft-then-verify decoding."

## Verdict

The claim was **not disproved** on Semantic Scholar. There are no DIRECT hits. There is one new CLOSE item, and it is weak.

## Candidates

### DIRECT
None.

### CLOSE (weak)
**2511.11346: MTPC, "Fast and Expressive Multi-Byte Prediction with Probabilistic Circuits".** MTP draft heads are parameterised as a probabilistic circuit, for example a mixture or HMM over the future-token window. The circuit is trained by plain NLL over the joint window and used with speculative decoding.
- Loss (full text, arxiv.org/html/2511.11346): "ℒj = −1/N ∑_{i=1}^{N} 1/V_{i,j} ∑_{t=1}^{L} log pθ(x_{t+j}^{(i)} | x_{<t+j}^{(i)})", discounted as "∑_{j=1}^{n} γ^{j−1} ℒj".
- The mixture weights are "ωti = softmax(R_i e_t)". The mixture is *sampled* ("we can easily sample from PCs in a single feedforward pass"). Components do not contribute separate candidates to a tree.
- The paper has no WTA, coverage, diversity or load-balancing term. It belongs to the same family as the known CP-MTP (2410.17765): a joint mixture likelihood across components, not a set-level coverage objective.

### Screened and rejected (NO), with reasons
- 2402.15678 Minions: multiple SSMs combined by majority vote at inference. No joint training.
- 2607.25852 AngelSpec: an MTP drafter and a diffusion drafter "co-specialize structure and data", but each is trained separately on its own data mixture.
- 2606.07710 WhiFlash: token-level routing between an AR drafter and a diffusion drafter, both pre-trained.
- 2607.07409 DeLS-Spec: the local head is "trained independently", with logits combined at inference.
- 2506.03566 PosS: specialists by position (a different draft depth each), not alternatives competing at the same position.
- 2608.24411 ResiSpec, 2605.04543 UniVer, 2602.16961, 2511.15898: multi-draft verification only.
- 2604.07622 DIVERSED: learns an ensemble *verifier* that blends draft and target.
- 2603.22216 Gumbel Distillation, 2512.21323 PTP: noise-to-token parallel decoders with no set loss.
- 2609.07108, 2605.28184, 2603.23911, 2602.06019: single-drafter or MTP co-training and self-distillation.
- 2607.08365 DaV-Gen, 2604.27747 PAD-Rec, 2511.18793 NEZHA (recommendation/retrieval), 2507.18181 SpecASR, 2603.11243 CTC-draft ASR, 2607.29279 ParaASR: domain SD with a single drafter.
- The MCL/SMCL/LoRA-MCL citers filtered to language models found only CONDOR (known), LoRA-MCL (known), 1909.02188 (spoken language understanding) and 2511.17941 (trajectory prediction). None is draft-then-verify.

## Known-item validation
All seven were re-found by bulk queries: SpecInfer 2305.09781, CP-MTP 2410.17765, GTO 2509.22134, HASS 2408.15766, Jakiro 2502.06282, D²SD 2606.04446 and OnlineSPEC 2603.12617.

**Vocabulary gap:** SpecInfer and HASS were re-found *only* by name queries ("collective boost-tuned", "harmonized"). Topic queries did not surface them. Both show up in snowballs, where SpecInfer and HASS are seeds.

## Stopping rule
Round 3 (18 queries on harvested vocabulary: mixture/latent drafts, boosting, residual drafters, mode coverage, beam drafts, error correlation) and the second-hop snowballs (MTPC, CONDOR, MetaSD, Minions, TABED, Towards-Optimal-Multi-draft) returned nothing new in scope. Search stopped at saturation.

## Gaps and caveats
- Semantic Scholar coverage of the last 2–3 weeks of arXiv is thin. The citation counts of recent seeds (TAPS, TreeGraft, D²SD, CONDOR) are all 0, so their forward snowballs are uninformative.
- Screening was by title and abstract. A paper that uses a WTA or coverage loss only in its method section, without saying so in the abstract, could still slip through the regex. The keyword filter (A∧B regex below) mitigates this but cannot rule it out.
- Screening regex (A): `multiple choice learning|winner-take|oracle loss|min-over|coverage loss|at least one|negative correlation|diversity loss|diversity regulari|repuls|complementar|jointly train|joint training|co-train|decorrelat|specializ|multi(ple)?-hypothes|min loss`. Screening regex (B): `draft|speculat|multi-token|parallel decod|verif|proposal|candidate`.
- Snowball regex: the prior sweep's regex extended with `decorrelat|repuls|disagree|min-over|minimum loss|best-of|mixture|multiple heads|draft heads|expert|co-train|collective`.

## Query log (85 bulk queries; 24 citation snowballs)
| # | Query | Total hits |
|---|---|---|
| 1 | `+"speculative decoding" +("draft" \| "drafter") +("jointly" \| "joint training" \| "co-training" \| "co-train") +("multiple" \| "several" \| "ensemble")` | 24 |
| 2 | `+"speculative decoding" +("draft heads" \| "drafting heads" \| "prediction heads") +("diversity" \| "diverse" \| "complementary" \| "decorrelat")` | 2 |
| 3 | `+"speculative decoding" +("multiple choice" \| "winner-take-all" \| "winner-takes-all" \| "oracle loss" \| "min loss" \| "minimum loss")` | 1 |
| 4 | `+"speculative decoding" +("coverage" \| "cover") +("loss" \| "objective" \| "training")` | 7 |
| 5 | `+"speculative decoding" +("at least one" \| "any of the" \| "one of the drafts")` | 64 |
| 6 | `+("draft tree" \| "token tree" \| "candidate tree") +("diversity" \| "diverse" \| "coverage") +(train \| training \| loss)` | 9 |
| 7 | `+("speculative" \| "draft-then-verify" \| "draft-and-verify") +("automatic speech recognition" \| ASR \| "speech recognition") +(draft \| drafts \| heads)` | 6 |
| 8 | `+("speculative decoding" \| "draft-then-verify") +("machine translation" \| translation) +(multiple \| diverse \| heads)` | 5 |
| 9 | `+("speculative decoding" \| "draft-then-verify") +(recommendation \| recommender \| "generative retrieval") +(draft \| drafts)` | 12 |
| 10 | `+("speculative decoding" \| "draft-then-verify") +(code \| "code generation") +("multiple drafts" \| "multiple heads" \| diverse)` | 40 |
| 11 | `+("proposer" \| "proposal model") +("verifier") +("multiple proposers" \| "diverse proposals" \| "ensemble") +(training \| loss)` | 1068 |
| 12 | `+"draft-then-verify" +(heads \| drafts \| drafters)` | 116 |
| 13 | `+"blockwise parallel" +(heads \| decoding) +(training \| loss)` | 1 |
| 14 | `+"multi-token prediction" +("diversity" \| "diverse" \| "coverage" \| "multiple choice" \| "winner")` | 19 |
| 15 | `+"multi-token prediction" +("speculative decoding" \| "self-speculative") +(heads \| loss)` | 12 |
| 16 | `+("negative correlation learning" \| "negatively correlated") +("language model" \| LLM \| token \| decoding)` | 249 |
| 17 | `+("diversity loss" \| "diversity regularization" \| "diversity-promoting") +("draft" \| "speculative" \| "multi-token")` | 6 |
| 18 | `+("ensemble" \| "multiple") +("draft models" \| "drafters" \| "small models") +("speculative") +(train \| trained \| training)` | 98 |
| 19 | `+"speculative decoding" +("mixture of experts" \| MoE) +(draft \| drafter \| heads)` | 24 |
| 20 | `+"speculative decoding" +("multi-draft" \| "multiple drafts" \| "multi-drafter" \| "multiple drafters")` | 46 |
| 21 | `+"speculative decoding" +("draft" ) +("specialized" \| "specialists" \| "specialization") +(joint \| jointly \| together)` | 4 |
| 22 | `+("self-speculative" \| "speculative") +("layer skipping" \| "early exit") +("multiple" \| "ensemble") +(heads \| exits) +(loss)` | 0 |
| 23 | `+"parallel decoding" +("heads" \| "draft") +("diversity" \| "diverse" \| "multiple hypotheses" \| "multiple choice")` | 9 |
| 24 | `+("Jacobi decoding" \| "lookahead decoding" \| "consistency LLM") +(training \| loss) +(multiple \| diverse)` | 8 |
| 25 | `+("speculative" \| "draft") +("top-k" \| "top-K") +("loss" \| "objective") +("coverage" \| "recall" \| "hit")` | 0 |
| 26 | `+"speculative decoding" +("set" \| "list") +("loss" \| "objective") +("candidates" \| "candidate set")` | 1 |
| 27 | `+"tree attention" +(draft \| speculative) +(heads \| drafters) +(training)` | 5 |
| 28 | `+("speculative decoding" \| "speculative sampling") +("contrastive" \| "repulsive" \| "disagreement") +(draft \| heads)` | 20 |
| 29 | `+("draft model" \| drafter) +("ensemble distillation" \| "multi-student" \| "multiple students")` | 6 |
| 30 | `+("multi-head" \| "multiple heads") +("next token" \| "future tokens") +("winner-take-all" \| "multiple choice learning" \| "min over" \| "best head")` | 0 |
| 31 | `+("SpecInfer" \| "collective boost-tuned" \| "boost-tuning")` | 26 |
| 32 | `+("tensor decomposition" \| "canonical polyadic") +("multi-token prediction")` | 1 |
| 33 | `+("Jakiro" \| "decoupled multi-head")` | 10 |
| 34 | `+("HASS" \| "harmonized speculative sampling" \| "harmonized")  +"speculative"` | 103 |
| 35 | `+("group tree optimization" \| "draft tree reward") +speculative` | 1 |
| 36 | `+("diffusion drafter" \| "dual diffusion" \| "diffusion draft") +(speculative)` | 21 |
| 37 | `+("online learning") +("speculative decoding") +(draft)` | 5 |
| 38 | `+("small speculative models" \| "multiple small speculative models" \| "SSMs") +(tree \| verification)` | 894 |
| 39 | `+("token tree verification" \| "tree-based verification") +(draft \| speculative) +(training \| tuned)` | 2 |
| 40 | `+"speculative decoding" +("training-inference" \| "context misalignment" \| "alignment") +(draft) +(multi-step \| tree)` | 10 |
| 41 | `+("speculator" \| "speculators") +("multiple" \| "ensemble" \| "diverse") +(train \| trained \| loss)` | 1180 |
| 42 | `+"speculative decoding" +("multi-branch" \| "multiple branches" \| "parallel branches" \| "multiple paths") +(draft \| drafter) +(training \| trained)` | 2 |
| 43 | `+"speculative decoding" +("multiple draft sequences" \| "multiple candidate sequences" \| "draft candidates") +(diverse \| diversity)` | 3 |
| 44 | `+"speculative decoding" +("block drafter" \| "block-parallel" \| "DFlash") +(multiple \| diverse \| heads)` | 23 |
| 45 | `+("speculative" \| "draft") +("autoregressive image generation" \| "visual autoregressive" \| "image tokens") +(multiple \| diverse \| heads)` | 11 |
| 46 | `+("speculative" \| "draft-then-verify") +("action" \| "trajectory" \| "motion") +("multi-hypothesis" \| "multiple hypotheses" \| "multimodal") +(draft)` | 2 |
| 47 | `+("N-best" \| "n-best" \| "hypotheses") +("draft" ) +("verify" \| "verification" \| "rescoring") +(joint \| jointly) +(train \| training)` | 0 |
| 48 | `+("multiple choice learning" \| "winner-takes-all" \| "winner-take-all") +("sequence generation" \| "text generation" \| "captioning" \| "dialogue")` | 25 |
| 49 | `+("multiple choice learning" \| "winner-takes-all" \| "winner-take-all") +("speech" \| "translation" \| "recommendation" \| "code")` | 384 |
| 50 | `+("set-valued" \| "top-k" \| "list") +("prediction heads" \| "multiple heads" \| "draft heads") +(loss \| training)` | 5 |
| 51 | `+("Medusa" \| "draft heads") +("top-k" \| "diverse" \| "diversity" \| "ensemble") +(loss \| training)` | 16 |
| 52 | `+("multi-head decoding" \| "multi-head prediction") +(diversity \| diverse) +("language model" \| LLM)` | 1 |
| 53 | `+("mixture of drafters" \| "draft mixture" \| "mixture of draft" \| "drafter mixture")` | 12 |
| 54 | `+("draft router" \| "drafter routing" \| "drafter selection") +(train \| trained \| joint)` | 6 |
| 55 | `+"speculative decoding" +("heterogeneous" \| "multiple") +("draft models" \| "drafters") +("tree" \| "merged" \| "union")` | 57 |
| 56 | `+("stochastic multiple choice learning" \| "sMCL" \| "diverse ensembles") +(token \| language \| sequence)` | 90 |
| 57 | `+("multiple-choice learning" \| "multiple choice learning") +(LLM \| "large language model" \| transformer \| tokens)` | 2 |
| 58 | `+("oracle" \| "hindsight") +("loss" ) +("multiple heads" \| "multi-head" \| "ensemble members") +("language" \| sequence \| token)` | 1 |
| 59 | `+"speculative decoding" +("expected acceptance" \| "acceptance probability") +(tree \| multiple \| multi-draft) +(loss \| objective \| training)` | 6 |
| 60 | `+("multi-draft" \| "multiple drafts") +("training" \| "trained" \| "learn") +("verifier" \| "verification")` | 14 |
| 61 | `+("self-speculative" \| "self-drafting") +("multiple heads" \| "draft heads" \| "exits") +(diversity \| diverse \| joint)` | 2 |
| 62 | `+"speculative decoding" +("parallel drafting" \| "parallel draft") +(heads \| drafters) +(train \| training)` | 16 |
| 63 | `+"speculative decoding" +("retrieval" ) +("joint" \| "jointly") +(draft \| drafter) +(training)` | 2 |
| 64 | `+("draft" \| "speculative") +("probability that at least one" \| "union of" \| "complement probability")` | 8607 |
| 65 | `+("speculative decoding" \| "speculative sampling") +("typical acceptance" \| "top-k verification" \| "lenient") +(heads \| drafts) +(training)` | 1 |
| 66 | `+"speculative decoding" +("reinforcement learning" \| "policy gradient" \| "GRPO") +(drafter \| draft) +(tree \| multiple)` | 12 |
| 67 | `+"multi-token prediction" +(heads) +(joint \| jointly \| "shared") +(loss) +(parallel \| draft \| verify)` | 1 |
| 68 | `+("multi-token prediction" \| "multi-byte prediction" \| "draft") +("mixture model" \| "mixture of" \| "latent variable") +("speculative decoding") +(likelihood \| loss)` | 1 |
| 69 | `+("probabilistic circuits" \| "hidden Markov" \| "tensor network") +("speculative decoding" \| "multi-token prediction")` | 2 |
| 70 | `+"speculative decoding" +("boosting" \| "AdaBoost" \| "boosted") +(drafters \| "draft models" \| heads)` | 36 |
| 71 | `+"speculative decoding" +("residual" \| "mistakes" \| "failures" \| "rejected") +("second drafter" \| "another drafter" \| "auxiliary drafter" \| "complementary")` | 0 |
| 72 | `+"speculative decoding" +("draft" ) +("mode" \| "modes" \| "multimodal") +("mode collapse" \| "cover modes" \| "mode coverage")` | 0 |
| 73 | `+("speculative" \| "draft") +("latent" \| "noise") +("multiple samples" \| "k samples") +(drafts) +(parallel)` | 1 |
| 74 | `+"speculative decoding" +("drafts" ) +("different modes" \| "distinct continuations" \| "alternative continuations")` | 2 |
| 75 | `+("self-speculative" \| "speculative decoding") +("Monte Carlo" \| "sampling") +("draft diversity" \| "diverse drafts")` | 0 |
| 76 | `+("assistant models" \| "assistant model") +("speculative" \| "assisted") +(multiple \| ensemble \| diverse) +(train \| training)` | 2 |
| 77 | `+("speculative decoding") +("co-design" \| "co-optimized" \| "end-to-end") +("drafters" \| "draft models" \| "multiple drafts")` | 93 |
| 78 | `+("speculative beam" \| "beam drafts" \| "speculative beam search") +(training \| trained \| loss)` | 5 |
| 79 | `+("multi-sample" \| "multiple samples") +("speculative decoding") +("training objective" \| "loss")` | 1 |
| 80 | `+("speculative decoding") +("ensemble learning") +(draft)` | 1 |
| 81 | `+("draft" \| "speculative") +("mutual information" \| "decorrelated" \| "independent errors" \| "error correlation") +(heads \| drafts \| drafters)` | 43 |
| 82 | `+("multi-head" \| "multiple heads") +("speculative decoding") +("load balancing" \| "expert collapse" \| "one expert dominates")` | 0 |
| 83 | `+("Medusa" \| "multi-token heads") +("speech recognition" \| ASR \| "text-to-speech" \| TTS) +(heads)` | 1 |
| 84 | `+("parallel decoding" \| "non-autoregressive") +("multiple choice learning" \| "winner-take-all" \| "oracle loss" \| "min-loss") +(translation \| text)` | 0 |
| 85 | `+("proposal distribution" \| "proposal model") +("rejection sampling" \| "verify") +("multiple proposals" \| "mixture of proposals") +(learned \| training)` | 0 |

| Seed | Citing papers | Regex matches |
|---|---|---|
| arXiv:2305.09781 | 461 | 187 |
| arXiv:2401.10774 | 938 | 343 |
| arXiv:2401.15077 | 635 | 243 |
| arXiv:2503.01840 | 321 | 144 |
| arXiv:2402.05109 | 118 | 53 |
| arXiv:2502.06282 | 8 | 3 |
| arXiv:2410.17765 | 9 | 5 |
| arXiv:2608.05448 | 1 | 1 |
| arXiv:2509.22134 | 9 | 5 |
| arXiv:2408.15766 | 79 | 26 |
| arXiv:2603.27027 | 0 | 0 |
| arXiv:2608.26112 | 0 | 0 |
| arXiv:2606.04446 | 0 | 0 |
| arXiv:2404.19737 | 396 | 147 |
| arXiv:1606.07839 | 205 | 131 |
| arXiv:2507.10419 | 2 | 2 |
| arXiv:2603.12617 | 3 | 2 |
| arXiv:2406.16858 | 396 | 166 |
| arXiv:2511.11346 | 9 | 5 |
| arXiv:2609.06324 | 0 | 0 |
| arXiv:2604.05417 | 1 | 1 |
| arXiv:2402.15678 | 3 | 1 |
| arXiv:2601.20357 | 0 | 0 |
| arXiv:2502.18779 | 20 | 12 |
