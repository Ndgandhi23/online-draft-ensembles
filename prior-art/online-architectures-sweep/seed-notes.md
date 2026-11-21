# Seed notes (round 2, full text)

One line each: draft architecture / what updates online / loss / target models. Section in brackets.
Re-verified against full text on 2026-10-25. Every change is logged in `corrections.md`; the full field-by-field record is in `architectures.csv`.

## OSD 2310.07177
- Draft: separate small LM: LLaMA-160M for Vicuna-7B, T5-small (80M) for Flan-T5-XL [§5]; TinyLLaMA-1.1B for Vicuna-33B (latency runs only) [§5.4]. Medusa-v1 heads also updated online [§5.6].
- Updates: full draft every I requests (I=8 in all online runs), from a buffer of (token index, target logits) at positions where "the draft model proposes the wrong tokens"; the buffer is released after each update [§4.2.1, §5, Alg. 1]. Medusa: "frequently updating the weights of the linear layer during non-peak hours" [§5.6].
- Loss: KD. Forward KL is best in the offline test; RKL/JSD "either paralleled or underperformed" [§5.1]. The choice is per pair [§4.2.1]. Speed runs use teacher sampling + forward KD [§5.4].
- Targets: Vicuna-7B, Flan-T5-XL 3B; Vicuna-33B for latency [§5, §5.4]. Multi-draft variant: per-language drafts routed by metadata language tags, per-topic drafts routed by a 67M BERT classifier, one draft per query [§4.3; results §5.3].

## OmniDraft 2507.02659
- Draft: Llama-68M (2 layers), one drafter for several target families, cross-vocabulary n-gram cache [§3.1, §4 Models, A.1]. Full FT and LoRA (r=32) variants [§4.1, B.3, B.5].
- Updates: draft weights online on drafter-generated (on-policy) data, plus an acceptance-prediction head (SpecDec++-style) trained jointly or interleaved. The head is used only in the same-vocab Vicuna-7B setting [§3.2, §3.3, §4.2].
- Loss: "reverse KL on direct mapping tokens ... NLL on n-gram tokens" (hybrid, λ=0.2) [§3.2, §4.3.4]; head: weighted BCE on acceptance [§3.3].
- Targets: Llama3-8B, Qwen2-7B, Vicuna-7B [A.1]; Qwen2.5-7B/14B/32B scaling [§4.3.1]; Qwen2.5 7B/14B target shift [B.6.2].

## DVI 2510.05421
- Draft: self-speculative; layer 2 of the backbone + "LoRA-augmented draft head", layers 3-32 a frozen verifier [§3.2, §4.1].
- Updates: LoRA adapters only ("only θ ≡ {A_s,B_s} is updated online") [§3.1], from an online buffer of verifier accept/reject outcomes [§3.3].
- Loss: warmup with reverse KL(p_θ||p_verifier) only (online KD); then reward-masked CE on accepted positions ramps in while KL decays; then REINFORCE with an EMA baseline on accepted + first-reject positions [§3.4].
- Target: Vicuna-7B, Spec-Bench [§4.1]. A single pass over 2,000 ShareGPT prompts, then frozen evaluation.

## OnlineSPEC 2603.12617
- Draft: plugs into existing drafts: Hydra heads (1.53B), EAGLE-1 (0.24B), EAGLE-3 (0.5B), Qwen3-0.6B-Base for Lookahead Reasoning [B.7]. All initial drafts are trained from scratch on ~1000 samples per domain [§4.1, App. E].
- Updates: draft params by OGD (Online-LR), optimistic OGD (Opt-Hydra), or N=3 heads with geometric LRs whose parameters are averaged with Hedge weights (w_t = Σ p_t^i w_t^i, ε=10) into one deployed head (Ens-EAGLE, Ens-EAGLE-3) [§3.1-3.3, B.10].
- Loss: theory under cross-entropy; DPO-style loss on preference pairs for reasoning (LR); SFT variant [§3.1, B.10]. The loss used in the EAGLE/Hydra experiments is not stated [B.10].
- Targets: Vicuna-7B-v1.3, Llama-2-7B-Chat, Qwen3-8B; Vicuna-13B-v1.3 and Qwen3-32B on GSM8K [§4.1, Table 3]. Baselines include OSD and "naive combinations" OSD-Hydra/-EAGLE/-EAGLE-3/-LR [§4.1].

## ReSpec 2510.26475
- Draft: EAGLE-3 ("we adopt EAGLE-3 as the default SD algorithm") [§1], pre-trained "with offline KD on warmup data" [Alg. 1].
- Updates: drafter during RL (VeRL + SGLang), periodic every I iterations from a replay buffer (I=1 best), asynchronous and overlapped with rollout generation in pipeline bubbles [§5.3, §5.3.2, §6.3].
- Loss: reward-weighted forward KL, implemented as weighted cross-entropy to stored target logits, with weight = normalized clipped reward. No-reward KD "collapses fastest"; "collapse" means RL reward, and the frozen draft also collapses [§5.3.1, Fig. 10].
- Targets: Qwen2.5-3B/7B/14B actors [§6, Table 2].

## Online Draft Co-Training 2609.07108
- Draft: EAGLE-3, DFlash, DSpark from official checkpoints [§4.1].
- Updates: "The draft model is instantiated as a submodule on the policy's last pipeline stage and updated jointly along with the policy model", with stop-grad on target features [§3.1]. The contribution is systems work (branch attention under CP, TapChannel under PP) [§3.2-3.3].
- Loss: L_RL + λ·L_draft on the same rollout tokens; the form of L_draft and λ are not stated [§3.1, Eq. 1].
- Targets: Qwen3-8B (all three drafts); Qwen3.5-35B-A3B, Qwen3.5-122B-A10B, Nemotron-3.5-Lightning-30B-A3B, GPT-OSS-120B (one draft each); GRPO in NeMo-RL [§4.1]. No frozen-draft baseline.

## Draft-OPD 2605.29343 (out of scope: offline)
- Draft: DFlash only (5 layers for 4B/8B, 8 for 30B, block size 16), from the 6-epoch SFT checkpoint; EAGLE-3 appears only as a baseline [§5, App. A].
- Updates: an offline post-SFT on-policy distillation stage with a frozen target, 8 epochs over 16K prompts: "only post-trains the draft model" [§5 Metrics, App. A]. Nothing updates while serving.
- Loss: "forward KL" on accepted draft tokens, "reverse KL" on the first rejected token and all later positions, decay γ^(k-1) [§4.2, Eq. 10-13].
- Targets: Qwen3-4B, Qwen3-8B, Qwen3-30B-A3B-Thinking-2507 [§5].

## Distribution-Aware SD for RL (DAS) 2511.13841 (excluded, confirmed)
- Draft: "adaptive nonparametric drafter", a suffix tree over a sliding window of recent rollouts; EAGLE(-2) only as the static comparison [§4.1.1-4.1.2].
- Updates: the suffix tree, online after verification ("avoiding the need to train or maintain a separate training-based neural drafter") [§4.1.2]; self-described as "training-free" [§1].
- Loss: none. Also a length-aware speculation budget [§4.2].
- Targets: DeepSeek-R1-Distill-Qwen-7B (math RL), Qwen3-8B (code RL), VeRL [§5.1-5.2].

## Aurora 2602.06932 (title: "When RL Meets Adaptive Speculative Training: A Unified Training-Serving System")
- Draft: EAGLE-3 ("We employ EAGLE-3 as our speculative decoding framework"), init from a public Qwen3-8B EAGLE-3 checkpoint (32k draft vocab) or random ("Day-0") [§4.1, §6].
- Updates: draft on a separate training server from streamed accepted+rejected branches and hidden states, hot-swapped into SGLang [§3.1]; async RL in AReaL with lazy sync, default every 100 requests [§3.3, App. B.1]. The target is frozen.
- Loss: KL on accepted tokens + "Discard Sampling" KL on rejected branches (top-k filtered) [§3.3, Eq. 3]. The direction is inconsistent: Eq. 3 is written forward, App. B.2 labels it "Reverse KL". Variants FKL, RKL, RKL+NTP, w/ discard [§5.1]. Finding: "adding discarded tokens provides only incremental improv[ements]", except at lookahead 10 [§5.1, Fig. 7].
- Targets: Qwen3-8B, Llama-3.1-8B-Instruct, MiniMax M2.1 (229B), Qwen3-Coder-Next (80B-A3B) [§4.1, §5, §6].

## TIDE 2602.05145
- Draft: EAGLE-3, "a single decoder layer and an LM head" [§III-B]; "tightly coupled to the EAGLE-3 draft architecture" [§VI-A].
- Updates: draft fine-tuned asynchronously on hidden states extracted from the SGLang (also vLLM) serving engine, with SpecForge on separate AMD MI250 GPUs. Training is triggered when buffered signals pass a threshold; a new draft is deployed only if its acceptance improves. Selective training + adaptive SD on/off control [§III-A, §III-C, §IV, §V-A, Alg. 1].
- Loss: SpecForge EAGLE-3 training (not restated in the paper).
- Targets: gpt-oss-120b (main comparisons), Qwen3-235B-A22B, Llama-4-Scout-17B-16E, Llama-3.3-70B-Instruct [§V-A]. Forgetting under recurring workloads is discussed but "We have not evaluated" it [§VI-C].

## SpecActor 2511.16193 (excluded, confirmed)
- Draft: a "draft ladder" of frozen draft methods (small models, n-gram/prompt lookup). The initial method is chosen per batch from profiled acceptance; Fastest-of-N then races extra drafters on tail requests and keeps whichever finishes first. EAGLE is rejected as hard to deploy [§4.2, §5.1, Related work].
- Updates: no draft training ("draft models are frozen during the post-training"); per-request reconfiguration of draft windows [§4.2]. "recent draft training optimizations [TLT] is orthogonal to our design" [§4.2]. Borderline by the brief (selection among fixed drafts).
- Loss: none.
- Targets: Qwen2.5-32B [§5.1]; Qwen3-235B MoE [§5.3].

## FastGRPO 2509.21792 (ID from refs of 2511.13841)
- Draft: "the draft model architecture from EAGLE ... enhanced by Feature Sampling and Partial Alignment Distillation", i.e. EAGLE-1 (Li et al. 2024b) + FSPAD, with EAGLE-2's dynamic tree [§2]; pretrained on ShareGPT-68K first [§5.1].
- Updates: "at each GRPO iteration, the draft model is updated online using responses generated by the current target model" [§4.2]; synchronous, alternating with the policy update [§4, Alg. 1].
- Loss: not stated; trained from cached target "logits and hidden states" [§4.2].
- Targets: Qwen2.5-7B-Instruct, Qwen2.5-Math-7B(-Instruct), Llama3.1-8B-Instruct, DeepSeek-R1-Distill-Qwen-7B; math RL [§5.1, Table 1].

## EvoSpec 2605.27390 (ID from cached ../online-problems-check/raw/s2.json; no fetched paper cites it)
- Draft: EAGLE-2 single-layer module reusing the target embedding and LM head [§4.1 Models], over a pruned 32k + dynamic active vocabulary.
- Updates: LoRA on the q/v projections only, launched asynchronously when the replay buffer fills (B=32). Samples are admitted only if KL > 0.1 or the draft was rejected. A dynamic active vocabulary (HNSW retrieval) runs alongside [§3.2, §3.3, §3.4].
- Loss: "Instead of standard cross-entropy ... distribution-level knowledge distillation": forward KL on the target's top-256 support, with curriculum weights over speculation steps [§3.4].
- Targets: Qwen3-8B ("Qwen3-8B-Instruct"); Llama-3.2-1B-Instruct [§4.1]. Baseline: OSD with the same vocab and schedule [§4.1]. The frozen full-vocab EAGLE-2 (MAL 3.74) beats every online variant [Table 1, Table 4].

## RCSD 2610.29527 (excluded, confirmed; ID from cached s2.json; no fetched paper cites it)
- Draft: HASS (EAGLE-family) draft [§4.1].
- Updates: offline post-training; no online loop despite "Continual" in the title, and "online" never appears [§3, §4.1].
- Loss: DPO or GRPO. Chosen = target autoregressive sample; rejected = target/draft alternation "without verification". The target-generated tokens inside rejected sequences are masked [§3.1-3.2].
- Targets: Qwen3-1.7B, Llama-3.1-8B, trained on 90% of ShareGPT [§4.1].

## Hop finds (same fields)
- TLT 2511.16665 (ASPLOS 2026): single-layer EAGLE-1-style drafter by default (L1 + CE) [§4.1, §6.5]. The Spot Trainer updates it on GPUs idle during the long-tail rollout phase; once every 10 RL steps is enough [§4.2, §6.4]. Uses EAGLE training pipelines [§6.1]. OSD-style KD "more effectively improves draft model quality" than SFT and default Eagle training, but only by +0.2 AL [§6.6, Table 8]. Targets: Qwen2.5-7B/32B, DeepSeek-R1-Distill-Qwen-7B, Llama-3.3-70B-Instruct [§6.1].
- Test-Time Speculation (TTS) 2605.09329: EAGLE-3 and DFlash public checkpoints [App. B]. "one optimization step on the standard drafter distillation loss on the canvas" per speculation round by default; every 5-10 rounds gives the best throughput; reset between requests [§4.1, §6.4, App. D]. Loss: forward KL + KL-to-previous-draft regularizer [§4.1]. Targets: Qwen3 4B/8B/32B, Llama3.1-8B, Qwen3.5-122B-A10B [App. B].
- NeMo RL SD (Iso et al.) 2604.26779: EAGLE-3 [§3.1], kept frozen in the main runs [§3.1]. Optional online adaptation reuses hidden states and verifier log-probs from the GRPO forward pass, through a gradient-detached pathway [§2.3, §3.3]. "online updating provides limited additional gains when the draft is already well initialized", but it helps a weak init (1.51x -> 1.63x) [§3.3, Table 5]. Targets: Qwen3-8B / Qwen3-8B-Base [§3.1].
- OCC 2605.28184 (out of scope on full text): native MTP head jointly trained with the policy during RL, using the RL policy loss with an adaptive closed-form coefficient [§3.2-3.4]. Never used or measured as a draft. veRL, 200 steps [§4.1].
- Bebop 2606.12370: MTP heads trained with an end-to-end multi-step TV loss (per-step TV in §4.1, e2e in §4.2) [§4.1-4.2]. "updating the MTP heads during RL is unnecessary. A one-time pre-RL adaptation with TV loss ... is sufficient", premised on rejection sampling [§5.2]. Co-training recipe with separate LR / grad-norm when needed; the MTP loss does not reach the backbone [§5.3]. Limitations recommend co-training when entropy leaves the SFT range. Qwen3.5/3.6/3.7 [§1, §6.1].
- MTP-RL (ACL Findings 2026, pp. 37530-37542; no arXiv ID), read from the ACL Anthology PDF: 3-layer parameter-shared MTP trained from scratch. During RL, the MTP and the main model are trained jointly with advantage-filtered forward KL + 0.2·CE, and the MTP loss also reaches the backbone [§3, Eq. 5]. Grey sources (ATLAS, MiniMax Forge, slime tutorial + docs, veRL MTP docs, NeMo RL Eagle3 docs) were read directly; see `architectures.csv`.
