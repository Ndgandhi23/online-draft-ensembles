# Corrections from the full-text phase (2026-10-25)

Format: claim as written -> what the source says [section]. Everything was checked against the arXiv HTML full text (appendices included), the ACL Anthology PDF (MTP-RL), or the grey page itself. Claims that checked out with nothing to add are omitted. `seed-notes.md` has been edited to match.

## Scope calls that change (merged.md)

- OCC 2605.28184 "In scope (T2)" -> out. Its MTP head is trained during RL with the RL policy loss, as an auxiliary objective for policy accuracy. It is never used as a draft, and no acceptance or speedup is measured [§3.2-3.4, §4.2 Table 1].
- Draft-OPD 2605.29343 "check online vs offline" -> offline. "Draft-OPD only post-trains the draft model and does not change the speculative decoding procedure used at inference time" [§5 Metrics]. It is an 8-epoch stage started from the 6-epoch SFT checkpoint, with a frozen target [App. A]. The paper's own phrase "online training" (Fig. 1, §5.3) means only that rollouts are freshly generated.
- Bebop 2606.12370 -> the method is offline: one TV adaptation before RL, "updating the MTP heads during RL is unnecessary" [§5.2]. §6.3 is still in-scope evidence: online MTP updates during RL vs frozen, with a negative result.
- Intern-S2-Preview 2608.13505 "check whether draft is trained online" -> yes, online. "At each RL iteration, the draft model is updated using the token distributions of the current policy on newly collected rollout states, while gradients are stopped through the policy model" [§4.3.3]. The architecture is not stated.
- PPOW 2605.14978 "check online vs offline" -> offline RL post-training of an EAGLE-3 head with a frozen target [App. A.1, A.5 Alg. 1]. Out.
- 2503.07807 "borderline" -> stays borderline. Its "Online KL" arm replays OSD (buffer of rejected-token logits, update when the buffer passes a threshold) [§2.1], and offline training wins by 11-25% [§4, App. D.1 Table 8]. Useful as a negative baseline, not as a method.
- DAS, SpecActor, RCSD exclusions -> confirmed. DAS calls itself "training-free" [§1]. SpecActor: "draft models are frozen during the post-training" [§4.2]. RCSD: "Continual" appears only in the name; the word "online" never occurs; training is offline on 90% of ShareGPT [§3, §4.1].

## Discovery-phase claims (candidates-*.csv, known-items-*.md)

- FastGRPO "EAGLE" (no version) -> EAGLE-1: "We adopt the draft model architecture from EAGLE Li et al. (2024b)", where 2024b = "EAGLE: Speculative sampling requires rethinking feature uncertainty". It adds FSPAD and uses EAGLE-2's dynamic tree [§2].
- OnlineSPEC "ensemble of drafts ... combined by exponential weights" -> combined in parameter space: "w_t = Σ p_t^i · w_t^i", Hedge weights from cumulative loss, N=3 heads with geometric learning rates. One averaged head is deployed; outputs are not mixed [§3.3, B.10]. The prose says it "combines the outputs", but every formula averages parameters.
- slime/miles/vime "claims 25%+ rollout speedup vs frozen MTP" (third-party pages) -> the tutorial reports +14% average rollout throughput vs frozen MTP (1667 vs 1464 tok/s), up to +25% late in training, and +35% vs no SD (MiMo-7B-RL, H200) ['Implementation Results']. The MTP layer is detached from the policy (hidden state, embedding, LM head) ['Truncating lm_head and embedding'].
- MTP-RL "advantage-aware MTP optimization during RL" -> correct. Missing: the MTP loss also backpropagates into the main model (L_Main = L_RL + L_Adv-Opt) [§3.2 Eq. 5]. The detached variant is a baseline that does worse than frozen (1.16x vs 1.38x) [Table 1].
- ATLAS "a 2-member online ensemble" -> the blog supports this ("two cooperating speculators", a controller "chooses which speculator to trust at each step"). It does not say the adaptive speculator is a gradient-trained neural model. Architecture, loss and update cadence are undisclosed [blog §2].
- veRL MTP docs (no prior claim on results) -> the docs recommend against MTP rollout acceleration for now: rollout throughput fell by about 50% on H20 with SGLang [§4].
- ReSpec venue -> no venue in the paper; cited as MLSys 2026 by 2609.07108; also indexed as "NexSpec" (MLSys 2026 oral page).
- SPARK "v1 title SpecRoll" -> not visible in the v2 text read (unverified).

## Per-paper corrections to seed-notes.md

## OSD 2310.07177
- "Draft: separate small LM, LLaMA-160M for Vicuna-7B, T5-small (80M) for Flan-T5-XL [§5]. Also Medusa-v1 heads updated online [§5.6]." -> correct. Missing: TinyLLaMA-1.1B / Vicuna-33B pair used in latency experiments [§5.4].
- "Updates: full draft weights every I iterations from a buffer of (token index, target logits) at positions where 'the draft model proposes the wrong tokens' [§4.2.1]" -> quote and section correct. Qualifiers: the counter i increments per request, so I counts requests (I=8 in all online experiments, §5); Q is released after each update, no eviction [§4.2.1]. "Full draft weights" is implied (Update q_θ), not stated in those words.
- "Medusa: 'updating the weights of the linear layer during non-peak hours' [§5.6]" -> source reads "By frequently updating the weights of the linear layer during non-peak hours" (the word "frequently" was dropped); otherwise correct.
- "Loss: KD; forward KL best in offline test, RKL/JSD 'paralleled or underperformed' [§5.1]" -> correct (full phrase "either paralleled or underperformed when compared to forward KL"). Qualifier: the best setting is teacher sampling + forward KL (Table 1); speedup runs use "teacher sampling with forward KD" [§5.1, §5.4].
- "Targets: Vicuna-7B, Flan-T5-XL 3B [§5]" -> correct; Vicuna-33B also used, latency only [§5.4].
- "Multi-draft variant: per-language / per-topic drafts with query-level routing via a 67M BERT classifier [§4.3]" -> partly wrong: the BERT classifier is used only for topics; language routing uses "the language tags available in the query metadata" [§4.3]. Results for this variant are in §5.3, not §4.3.

## OmniDraft 2507.02659
- "Draft: Llama-68M (2 layers), one drafter for several target families, cross-vocabulary n-gram cache [§3.1, A.1]" -> content correct; §3.1 describes the n-gram cache but does not name Llama-68M (named in §4 Models, Fig. 1, A.1).
- "Full FT and LoRA variants [B.3, B.5]" -> correct; LoRA also in main Table 1 (§4.1); rank 32.
- "Updates: draft weights online on drafter-generated (on-policy) data, plus an acceptance-prediction head (SpecDec++-style) trained jointly or interleaved [§3.2, §3.3]" -> correct. Qualifier: adaptive drafting (the head) is evaluated only in the same-vocab Vicuna-7B setting ("focusing on the same vocab setting") [§3.3, §4.2].
- "Loss: 'reverse KL on direct mapping tokens ... NLL on n-gram tokens' (hybrid) [§3.2]" -> correct in substance; exact text is "We employ reverse KL on direct mapping tokens for richer supervision signals, but use maximum log-likelihood (NLL) on n-gram tokens". Missing: λ = 0.2 fixed [§4.3.4].
- "Targets: Llama3-8B, Qwen2-7B, Vicuna-7B [A.1]; Qwen2.5 7B/14B in target-shift test [B.6.2]" -> correct; missing Qwen2.5-7B/14B/32B scaling ablation with Llama-160M drafter [§4.3.1, Table 3].

## DVI 2510.05421
- "Draft: self-speculative; layer 2 of the backbone + 'LoRA-augmented draft head', layers 3-32 frozen verifier [§3.2, §4.1]" -> correct; quote "LoRA-augmented draft head" is in §3.2.
- "Updates: LoRA adapters only, from an online buffer of verifier accept/reject outcomes [§3.4]" -> correct in substance; the "only θ ≡ {A_s,B_s} is updated online" statement is in §3.1 and the buffer is defined in §3.3, not §3.4.
- "Loss: KL-to-RL schedule: reward-masked CE + online KD early, then REINFORCE-style PG with EMA baseline on accepted + first-reject positions [§3.4]" -> ordering is wrong: during warmup only the KL (online KD) term is on (λ_pg = 0); the reward-masked CE term (L_pg) is ramped in after warmup while KL decays; the REINFORCE term with EMA baseline is added "once the cold start is avoided" [§3.4]. KL direction is KL(p_θ || p_φ^(τ)) (reverse). EMA baseline and accepted + first-reject positions are correct.

## OnlineSPEC 2603.12617
- "Draft: plugs into existing drafts: Hydra heads (1.53B), EAGLE (0.24B), EAGLE-3 (0.5B), Qwen3-0.6B for Lookahead Reasoning [B.7]" -> correct (draft is Qwen3-0.6B-Base). Missing key qualifier: initial drafts are trained "from scratch on offline data" (~1000 samples per domain), not public checkpoints [App. E, §4.1]; Qwen3-1.7B draft for Qwen3-32B [§4.2].
- "Updates: draft params by OGD (Online-*), optimistic OGD (Opt-*), or an ensemble of drafts with different learning rates combined by exponential weights (Ens-EAGLE, Ens-EAGLE-3) [§3.1-3.3]" -> correct, but "Online-*" and "Opt-*" each have one instance (Online-LR, Opt-Hydra; plus Ens-Hydra in Table 4/9). Missing qualifier: the combination is a Hedge-weighted average of the parameters, w_t = Σ p_t^i w_t^i, N = 3, ε = 10 [§3.3, B.10]; base methods are EAGLE-1 and EAGLE-3 (no EAGLE-2).
- "Loss: theory under cross-entropy; DPO-style loss on preference pairs for reasoning (LR); SFT variant [§3.1, B.10]" -> correct; add that the loss used for the EAGLE/Hydra experiments is not stated [B.10].
- "Targets: Vicuna-7B, Llama-2-7B, Qwen3-8B [B.10]" -> incomplete: also Vicuna-13B-v1.3 and Qwen3-32B (§4.1, Table 3; "five foundation models"); Llama-2 is Llama-2-7B-Chat, Vicuna is v1.3 [Table 1].
- "Baselines include OSD and 'naive combinations' OSD-Hydra/-EAGLE/-EAGLE-3/-LR [§4.1]" -> correct ("naive combination" appears in §4.1 and B.7).

## ReSpec 2510.26475
- "Draft: EAGLE-3 drafter ('We adopt a representative speculative sampling procedure similar to ... EAGLE-3') [§2.2]" -> quote is correct and in §2.2, but it describes the sampling procedure; the explicit drafter statement is "we adopt EAGLE-3 as the default SD algorithm in our analysis, implementation, and experiments" [§1]. Missing qualifier: drafter is pre-trained "with offline KD on warmup data" [Alg. 1].
- "Updates: drafter during RL rollouts (VeRL + SGLang), asynchronous update overlapped with actor training [§5.3.2, §6]" -> the paper says updates overlap with the generation stage/rollouts ("draft training runs in parallel with target rollouts during these bubbles"), not with actor training; and they are periodic every I iterations from a replay buffer (I=1 best) [§5.3, §5.3.2, §6.3].
- "Loss: reward-weighted KD, weighted cross-entropy to stored target logits, weight = normalized clipped reward" -> correct; add that the objective is written as forward KL(p||q_θ), default w(r)=r, then normalized and clipped [§5.3.1].
- "no-reward KD 'collapses fastest' [§5.3.1]" -> quote and section correct; qualifier: "collapse" refers to RL reward (near-zero by ~step 150), not acceptance, and the frozen Eagle-only baseline also collapses (by ~175) [§5.3.1, Fig. 10].
- "Targets: Qwen2.5-3B/7B/14B actors [§6, Table 2]" -> correct; GRPO on math [§6].

## Online Draft Co-Training 2609.07108
- "Loss: joint objective = policy loss + draft loss on the same rollout tokens [§3.1, Eq. 1]" -> correct but missing the weight λ on the draft loss; the form of L_draft itself is never specified [§3.1, Eq. 1].
- "Targets: Qwen3-8B; Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, Nemotron-3.5-Lightning-30B-A3B, GPT-OSS-120B; GRPO in NeMo-RL [§4.1]" -> correct; qualifier: Qwen3-8B is the only target with all three drafts; the larger targets each use one draft (DFlash or DSpark only, no EAGLE-3) [§4.1, Table 1].
- Missing important qualifier: no frozen-draft baseline anywhere, so the paper gives no evidence on online vs offline [§4.2-4.3].

## Aurora 2602.06932
- "Draft: EAGLE-3 ('We employ EAGLE-3 as our speculative decoding framework'), also from random init ('Day-0') [§4.1, §6]" -> correct; qualifier: the "trained" init is a public Qwen3-8B EAGLE-3 checkpoint (Tengyunw/qwen3_8b_eagle3) with 32k draft vocab [§4.1].
- "Updates: draft on a separate training server from streamed accepted+rejected branches and hidden states, hot-swapped into SGLang; framed as async RL in AReaL with lazy sync [§3.1, §3.3]" -> correct; the AReaL and lazy-sync details are in §3.3, the server split/hot-swap in §3.1. Missing qualifier: target is frozen (serving only); default update every 100 requests [App. B.1], 80 best in sweep [§4.2].
- "Loss: forward KL on accepted tokens + 'Discard Sampling' KL on rejected branches (top-k filtered)" -> matches Eq. 3 [§3.3]; but App. B.2 says the default divergence is "Reverse KL" (Table 3: "Divergence: Reverse KL") while writing D_KL(p_target||p_draft); the direction is internally inconsistent in the paper, so "forward KL" should carry that caveat.
- "variants FKL, RKL, RKL+NTP [§3.3, §5.1]" -> variants are listed in §5.1 only (not §3.3); also includes "w discard" [§5.1].
- "Finding: 'adding discarded tokens provides only incremental improv[ements]' [§5.1]" -> quote correct (§5.1, "Marginal benefits of discard tokens under domain shift"); missing qualifier: with lookahead 10 on Llama-3.1-8B, discarded tokens give "noticeably stronger training signal" [§5.1, Fig. 7].

## TIDE 2602.05145
- "Updates: draft trained asynchronously on hidden states extracted from the SGLang serving engine, trained with SpecForge on separate (AMD MI250) GPUs; selective training + adaptive SD on/off control [§III-C, §IV, §V-A]" -> correct; missing qualifiers: training is triggered when stored samples reach a threshold, and the new draft is deployed only if its eval acceptance beats the old one [§III-A, Alg. 1]; extraction also implemented on vLLM [§III-B].
- "Loss: SpecForge EAGLE-3 training (not restated in the paper)" -> correct; the paper never states a loss [§V-A, §V-D].
- "Targets: gpt-oss-120b, Qwen3-235B-A22B, Llama-4-Scout-17B-16E, Llama-3.3-70B-Instruct [§V-A]" -> correct; qualifier: the static-vs-TIDE throughput comparisons are shown for gpt-oss-120b [§V-B, Figs. 8-9].

## FastGRPO 2509.21792
- "Draft: 'the draft model architecture from EAGLE ... enhanced by Feature Sampling and Partial Alignment Distillation' [§2 Draft Model Architectures]" -> quote and section correct; add that "EAGLE" here is EAGLE-1 (Li et al. 2024b) and the drafting tree is EAGLE-2's [§2].
- "pretrained on ShareGPT-68K first [§5.1]" -> correct (10 epochs, bs 16, lr 1e-4) [§5.1]; qualifier: a no-pretraining ablation shows online-only training catches up within 1-2 epochs [§5.3, Fig. 5].
- "Updates: 'at each GRPO iteration, the draft model is updated online using responses generated by the current target model' [§4.2]" -> quote and section correct; qualifier: synchronous, alternating with the policy update (one frozen while the other trains) [§4 Overview, Alg. 1].
- "Loss: not stated beyond EAGLE-style supervision from target 'logits and hidden states' [§4.2]" -> correct; the phrase "logits and hidden states" is in §4.2 but describes the supervisory signals in standard draft training that are cached for free, not a loss definition [§4.2].
- "Targets: Llama3.1-8B-Instruct, DeepSeek-R1-Distill-Qwen-7B, Qwen2.5 series; math RL [§5.1]" -> correct; the Qwen2.5 models are Qwen2.5-7B-Instruct, Qwen2.5-Math-7B, Qwen2.5-Math-7B-Instruct [Table 1].

## TLT 2511.16665
- "Qwen2.5 targets, e.g. Qwen2.5-7B [§6.6, Table 8]" -> correct for Table 8, but incomplete: the targets also include DeepSeek-R1-Distill-Qwen-7B and Llama-3.3-70B-Instruct [§6.1].
- "OSD-style (reverse) KD tested and 'more effectively improves draft model quality' than SFT [§6.6]" -> the quote is accurate, but it needs qualifiers. The full sentence is "OSD-style training more effectively improves draft model quality than supervised fine-tuning (SFT) for a general small model (e.g., Qwen-0.5B), as well as the default Eagle training method used in TLT". The gain is small (+0.21 AL for Qwen-0.5B, +0.24 AL for Eagle; Table 8), and OSD is not the default TLT loss.
- "Spot Trainer updates it on GPUs idle during the long-tail rollout phase [§4.2]" -> correct. Missing qualifier: §6.4 says training once every 10 RL steps is sufficient.
- "EAGLE training pipeline" (no section given) -> correct; the source is §6.1 ("based on training pipelines from EAGLE"). The default loss is L1 + CE [§4.1, Fig. 7].

## TTS 2605.09329
- "EAGLE-3 and DFlash [App. B]" -> correct (also stated in §5). Note that PARD is evaluated only for degradation, not with TTS [§2, Fig. 2].
- "'one optimization step on the standard drafter distillation loss on the canvas' per speculation round, reset between requests [§4.1, App. D]" -> quote exact [§4.1]; reset confirmed [App. D]. Missing qualifier: per-round is the default (S=1). The throughput-optimal setting updates every 5-10 rounds (S=5 in Table 3, S=10 in Table 8) [§6.4, App. C.1]. The loss is forward KL plus a lambda-weighted KL-to-previous-draft regularizer [§4.1].
- "Qwen3 4B/8B/32B, Llama3.1-8B, Qwen3.5-122B-A10B [App. B]" -> correct. Not every target is paired with both speculators: DFlash with Qwen3-4B/8B/Qwen3.5-122B, EAGLE-3 with Llama3.1-8B/Qwen3-8B/Qwen3-32B [Table 6].

## NeMo RL SD 2604.26779
- "optional online adaptation reusing hidden states and verifier log-probs from the GRPO forward pass" (no section) -> correct; sources are §2.3, Fig. 1, and §3.3. Missing qualifier: the main experiments keep the draft frozen ("maintain the EAGLE-3 draft weights fixed during RL") [§3.1], and the draft-side loss is unspecified.
- "'online updating provides limited additional gains when the draft is already well initialized' [§3.3]" -> exact quote, correct section. Missing qualifier: online updating does help a weak (UltraChat) init, +0.12x on RL-Zero and +0.07x on RL-Think [Table 5].

## OCC 2605.28184
- "MTP heads jointly trained with the policy during RL" -> correct [§3.1, §4.1]. Missing qualifiers: (a) the MTP objective under OCC is the RL policy loss, not CE or distillation to the target [§3.2-3.4]; (b) the paper measures no SD acceptance or speedup, so "joint training" here serves policy accuracy, not drafting; (c) the models have a single MTP head ("with MTP head"); multiple heads are not stated [§4.1].
- "adaptive closed-form coefficient on the MTP loss [§3.4]" -> correct (Eqs. 11, 13).
- "veRL, 200 steps [§4.1]" -> correct (implementation details in §4.1; Megatron-LM backend + SGLang rollout in App. D).
- Section placement in seed-notes: the paper is listed under "Hop finds (new in-scope papers)" but is out of scope by the brief's rule (no drafting use).

## Bebop 2606.12370
- "MTP heads trained with a total-variation loss [§4.1]" -> correct for per-step TV (§4.1, Eq. 10). The proposed objective is the end-to-end multi-step TV loss [§4.2, Eq. 13]. Missing qualifier: the gains apply under rejection-sampling acceptance only; under target-only acceptance there is no difference (<0.3%) [§6.1].
- "'updating the MTP heads during RL is unnecessary. A one-time pre-RL adaptation with TV loss ... is sufficient' [§5.2]" -> exact quote, correct section. Missing qualifiers: it is premised on rejection sampling ("since the draft–target mismatch induced by RL weight updates is negligible under rejection sampling"), and the Limitations section recommends co-training when entropy leaves the SFT range.
- "co-training recipe with separate LR / grad-norm when needed [§5.3]" -> correct. Missing qualifier: the MTP loss does not flow into the backbone, unlike OCC's joint gradient [§5.3].
- "Qwen3.5/3.6/3.7 [§1]" -> correct (Abstract, §1). Specific models are listed in §6.1, Table 3, and §6.2.

## Draft-OPD 2605.29343
- "Draft: training-based drafts 'such as DFlash or EAGLE3'; main results start from DFlash, 'initialized from supervised draft-model training' [§2.2, §4.2, §5]" -> quotes and sections correct. Missing qualifier: Draft-OPD is only ever applied to DFlash (5-layer for 4B/8B, 8-layer for 30B, block size 16, from 6-epoch SFT checkpoint); EAGLE-3 is a baseline only, so "main results" understates it: all Draft-OPD results are DFlash. [§5 Implementation, App. A]
- "Updates: a post-SFT on-policy distillation stage (not serving): SD rollouts with target assistance, record block anchors, replay drafting from anchors [§4.2]" -> correct. Add: target is frozen and the stage is a fixed 8-epoch training run over a 16K prompt pool (~5.3K steps, verl), not during target training either; note the paper itself labels this "online training" (Fig. 1 caption, §5.3), which could mislead a reader. [App. A, Table 7]
- "Loss: 'forward KL' on accepted draft tokens, 'reverse KL' on rejected tokens, position-decayed weights on rejected [§4.2, Eq. 10-11]" -> correct; minor: the decay w_k = gamma^(k-1) is Eq. 12 (gamma=0.8), and the combined objective is Eq. 13 with lambda_acc = lambda_rej = 1; "rejected" includes all positions after the first rejection, not only the first rejected token. [§4.2, App. A]

## EvoSpec 2605.27390
- "Targets: Qwen3-8B" -> paper writes "Qwen3-8B-Instruct" as the main target [§4.1 Models]. Minor.
- "LoRA on q/v projections only, asynchronous, once the replay buffer fills" -> correct, but missing qualifier: samples enter the buffer only if retained-support KL > ε_align=0.1 or the draft was rejected; OOV events are routed only to the vocabulary path; B=32 [§3.2 Path B, §3.4].
- "weighted KL to temperature-scaled top-k target logits" -> correct; qualifier: both target and draft are normalized on the same retained top-256 support, forward KL(target||draft), T_KD=1.0 [§3.4 Eq. 5, App. B]. Curriculum weight is driven by first-step CE vs the verified token [§3.4 Eq. 4].
- Missing important qualifier: frozen full-vocab EAGLE-2 MAL (3.74) exceeds all EvoSpec variants (max 3.72); online LoRA alone adds only +0.07 MAL over the frozen 32k-vocab draft [Table 1, Table 4].
- Section numbers and quoted phrase check out ("Instead of standard cross-entropy ... distribution-level knowledge distillation" is in §3.4).

## DAS 2511.13841
- "DeepSeek-R1-Distill-Qwen-7B (math RL), DeepCoder-style code RL in VeRL [§5]" -> the code-RL target is Qwen3-8B, missing from seed notes [§5.2].
- "Draft: ... EAGLE only as the static comparison [§4.1.1-4.1.2]" -> correct; Fig. 4 compares against EAGLE-2 (Li et al., 2024a) [§4.1.2 Fig. 4].
- "Updates: the suffix tree, online after verification" and quoted phrase "avoiding the need to train or maintain a separate training-based neural drafter" [§4.1.2] -> correct, quote exact. Added support: paper self-describes as "training-free" [§1].

## SpecActor 2511.16193
- "a 'draft ladder' of fixed draft methods ..., chosen per request by Fastest-of-N" -> imprecise: the initial draft method is chosen per batch from profiled average acceptance; Fastest-of-N then adds further drafters in parallel for tail requests on freed GPUs and takes whichever finishes first (racing, not per-request selection) [§4.2].
- "EAGLE rejected as hard to deploy [§4.2, Related work]" -> correct; also "require additional training support, which is not supported by all our evaluated models" [§5.1] and lower acceptance length than ladder drafters [§6].
- "'recent draft training optimizations [TLT] is orthogonal to our design' [§5]" -> wrong section: it is in §4.2 ("Discussion for evolvable draft methods"). Exact text: "Note that recent draft training optimizations [23] is orthogonal to our design as they can also be applied to our small models."
- Missing important qualifier: the paper explicitly assumes "draft models are frozen during the post-training" because acceptance "remains stable across steps" [§4.2].
- "Targets: Qwen2.5 / Qwen3 RL actors, large MoE models [§5.1]" -> dense target is only Qwen2.5-32B [§5.1]; the Qwen3 target is only the Qwen3-235B MoE, reported in §5.3, not §5.1.

## RCSD 2610.29527
- "Draft: HASS (EAGLE-family) draft [§4.1]" -> correct (HASS baseline in §4.1; "Eagle speculative inference framework" in §3).
- "Updates: offline post-training; no online loop found in the text despite 'Continual' in the title [§3, §4.1]" -> correct. Qualifier: abstract, §1, Fig. 3 caption and §5 use online-sounding phrases ("during speculative inference", "intrinsic feedback loop", "Given requests"), but no online procedure or experiment exists.
- "Loss: DPO with masked rejected tokens, or GRPO, on accepted/rejected sequences [§3.1-3.2]" -> imprecise on two points: (a) the mask removes the target-generated tokens inside the rejected sequence, not the rejected tokens ("tokens in rejected sequences generated by M_target are masked") [§3.1.2]; (b) in the method, chosen = target autoregressive sample and rejected = target/draft alternation "without verification", not accepted/rejected splits from real verification (that framing is only in the abstract/§1/Fig. 3) [§3.1, §3.2]. GRPO reward = Z-norm target log-prob + Z-norm acceptance [§3.2.1 Eq. 4].
