# How the online draft-training papers vary: metrics, data, training (2026-10-25)

Scope: the papers and grey sources in `README.md`'s table. README counts 21 papers, but its table names 20; all 20 are here. Grey sources are marked **(grey)**. Sources: `architectures.csv`, `fulltext-notes/`, plus targeted re-reads of arxiv.org/html/<id> (and the ACL PDF for MTP-RL) on 2026-10-25 for fields the notes lacked. "n/s" = not stated in the paper. "§" = the paper's own section, table or appendix.

Groups: **S** = serving-time (online on inference traffic). **R** = online during RL.

## 1. Metrics

| Paper | Speed metric | Baseline | Training cost counted? | Seeds / variance |
|---|---|---|---|---|
| S OSD | acceptance rate α (Tab. 1, Figs. 3-4); ms/token, speedup (Tabs. 2-4) | no-SD; undistilled draft; offline-distilled draft (figs only) | no: update latency "omitted" (A.3), reported apart (A.9.2) | n/s; online α = moving avg of last 50 requests |
| S OmniDraft | acceptance rate, wall-clock speedup (§4) | vanilla target decoding; unaligned drafter | n/s | 3 seeds averaged, no spread shown (A.2) |
| S DVI | mean accepted tokens (MAT), speedup (Tab. 2) | AR; public EAGLE-1/2, Medusa, Hydra | no: training budget listed apart (Tab. 1) | n/s |
| S EvoSpec | MAL, tok/s, speedup (§4.1) | AR; frozen EAGLE-2; SpecVocab | yes: timing includes async updates (§4.1, Tab. 6) | std over prompts; bootstrap CI on gains; seeds n/s |
| S Aurora | accept length, tok/s, speedup (§4.1, §5.1, Tab. 1) | no-spec; frozen EAGLE-3 | n/s (training on a separate GPU) | n/s; moving averages, P05/P50/P95 |
| S TIDE | throughput normalised to no-spec, speedup (Figs. 8-12) | no-spec; static draft | no: training on separate GPUs, throughput "once ... converged" | n/s |
| S TTS | accept length; tok/s throughput (Tabs. 1-3) | frozen DFlash / EAGLE-3 | partly: end-to-end throughput includes side-stream updates (§6.4, C.1) | n/s; fixed seed only for sample selection (App. A) |
| S AdaFlash | τ; speedup = TPS vs AR (Tab. 1, B.1) | AR; frozen DFlash; OSD-style online | n/s (async on separate GPUs) | n/s (Std(τ) in Tab. 4 is across domains) |
| S OnlineSPEC | AvgLen, speedup, TPS (§4.1) | frozen same-type draft = 1.00× (Tab. 1); AR (Tabs. 3, 7) | only in Tab. 6 (B.2): Ens-EAGLE-3 1.07-1.13× | 3 runs with std (Tabs. 1, 2, 5) |
| S 2503.07807 | acceptance rate at k=9 (§3.1); no speedup | untrained draft; offline KD/SFT | n/s | n/s |
| S ATLAS (grey) | TPS; acceptance rate in RL | no-spec; static Turbo speculator | n/s | n/s |
| R FastGRPO | generation and end-to-end speedup; τ (Tabs. 1-3) | AR = 1.00×; same run without online learning | online training "2-3% of total cost" (§4.2); inclusion in E2E not explicit | n/s |
| R ReSpec | end-to-end wall-clock vs no-SD (§6.1); AL figure only (Fig. 4); RL reward | no-SD | implicitly in E2E; not measured apart (§5.3.2) | n/s; window-20 moving average |
| R TLT | tok/s per RL step; AL; speedup (§6.1, Tabs. 1-7) | VeRL, Open-R1, no-SD | partly: contention overhead discussed (§6.4) | n/s; mean of 3 steps after warm-up |
| R NeMo RL SD | generation latency, step time, AL (Tabs. 1-5) | AR | n/s | n/s |
| R SPARK | AAL; generation and E2E speedup (§4.1) | AR GRPO; same drafter without SPARK | yes: E2E includes online draft training (§4.1) | n/s |
| R Co-Training | AL; rollout and E2E speedup (Tabs. 1-2) | no co-training, no SD | partly: update-time overhead in Tab. 2 | n/s |
| R GrowMTP | τ; rollout and E2E step speedup; GPU-h (§4.1) | AR; frozen head; offline-trained head | yes: E2E includes head updates (§4.1, B.4) | single runs; data seed 1, head seed 0 (B.1-B.2) |
| R MTP-RL | τ; acceptance rate (mean of 20 steps); rollout-time speedup (§4 Metrics) | vanilla RL; frozen MTP | no: speedup is total rollout time | n/s |
| R Bebop §6.3 | acceptance rate / AL; RL step latency; rollout speedup (§6.2-6.3) | frozen TV checkpoint; no MTP | n/s | n/s |
| R Intern-S2 | rollout ~2×, end-to-end 1.7× (§4.3.3) | n/s | n/s | n/s |
| R Forge (grey) | none (claim only) | none | none | none |
| R slime (grey) | rollout tok/s; s/step | frozen MTP; no-spec | yes: s/step shown (148 vs 143) | one setup, no variance |
| R veRL docs (grey) | acceptance; throughput | no MTP | n/s | n/s |
| R NeMo RL docs (grey) | none (guidance only) | none | none | none |

- Accepted length (τ, AL, MAL, AvgLen) is the common currency. Only 2503.07807 reports acceptance rate alone. No paper reports top-k coverage on a held-out probe.
- Serving papers compare against no-SD or a frozen draft. RL papers mostly compare against no-SD. A frozen draft of the same architecture appears in fewer than half the RL rows (FastGRPO, GrowMTP, MTP-RL, Bebop, slime).
- Training cost is usually left out or placed on separate GPUs. Only EvoSpec, SPARK, GrowMTP and slime fold it into the speedup. OnlineSPEC does so for one table, and its gain drops from 1.12-1.27× to 1.07-1.13×.
- Variance is almost never reported. OnlineSPEC (3 runs, std) and OmniDraft (3 seeds, mean only) are the exceptions. EvoSpec's error bars are over prompts, not seeds.

## 2. Data and workloads

| Paper | Benchmarks / datasets | Data source | Shift | Sample counts |
|---|---|---|---|---|
| S OSD | Spider, GSM8K, Code-search-Python, Alpaca-finance; LMSYS-Chat-1M | simulated serving stream | domain switch (4 × 2k concat); abrupt vs gradual (A.8) | 2k per domain; 10K LMSYS; latency: 64-token prompt, 128 generated |
| S OmniDraft | GSM8K, Alpaca, XSum, MBPP+HumanEval | one streaming pass over train split, drafter-generated responses | GSM8K→MBPP at step 1000 (B.6.1); target switch (B.6.2) | train 1K-8K per task; test 100-228 (Tab. 9) |
| S DVI | ShareGPT (train); Spec-Bench (eval) | own self-speculative rollouts, one pass | none | 2,000 prompts; eval size n/s |
| S EvoSpec | Spec-Bench, HumanEval, Pile of Law, PubMedQA, LMSYS long chats | live inference stream | HumanEval→Law/Med topic switch; long multi-turn chats | 80 per Spec-Bench subtask; 200-request shift stream; 144 chats >50 turns |
| S Aurora | GSM8K, Spider, CodeSearchNet, Finance-Alpaca, chatbot prompts | simulated stream, scored prequentially | ordered (abrupt domain blocks) vs mixed | 40k (§4.1) or 44k (Tab. 2) prompts; 257 requests per eval config |
| S TIDE | ShareGPT, Science, NuminaMath, EvolCodeAlpaca, multilingual Alpaca | live SGLang/vLLM serving | workload switch; English→Korean/Arabic/Chinese/French | n/s per workload (ShareGPT 100k, Tab. II) |
| S TTS | AIME24/25, MATH-500, OlympiadBench, GPQA-D, TheoremQA, LiveCodeBench | the live request itself (reset per request) | long outputs, up to 32K tokens | 32 sequences per benchmark (30 for AIME) |
| S AdaFlash | MathQA, GSM8K, OpenCodeInstruct, CodeAlpaca, ShareGPT, Blend; MATH-500, AIME25 | simulated deployment stream, in-domain | offline drafter out of domain → in-domain stream | n/s; update every 128 samples |
| S OnlineSPEC | GSM8K, Spider, Code-Search-Python, Alpaca-finance; GSM8K, MBPP, MATH, MMLU-math | chunked benchmark stream with verification feedback | per-benchmark streams (§4.1) | ~1000 warm-up per domain; ~4000 online; 16-120 rounds |
| S 2503.07807 | Hermes-FC, camel-ai biology, WildChat Chinese | train-split prompts as stand-in traffic | none (i.i.d. split) | 1000 test per domain; 2k-19k train |
| S ATLAS (grey) | Arena-Hard traffic; DeepScaler (RL) | live traffic; RL rollouts | n/s | n/s |
| R FastGRPO | GSM8K, SimpleRL-Abel L3-5, DAPO-Math-17K | GRPO rollouts, incl. zero-variance groups | policy drift + ShareGPT→math domain gap | 4 prompts/GPU × 8 responses; 10 epochs (§5.2) |
| R ReSpec | unnamed math sets | GRPO rollouts with rewards | policy drift | ~200-400 steps; prompts n/s |
| R TLT | Eurus-2-RL subset | rollouts, long-tail phase | policy drift; long outputs (32K max) | n/s |
| R NeMo RL SD | DAPO-Math-17K | GRPO rollouts | policy drift; chat-trained init vs math | n/s |
| R SPARK | GSM8K, SimpleLR, DAPO-Math-17K | GRPO rollouts, G = 8 | policy drift; within-rollout | n/s |
| R Co-Training | DAPOMath-17K; NeMo Gym Workplace Assistant | rollouts, incl. multi-turn | policy drift; 16K responses | n/s |
| R GrowMTP | DAPO-Math-17K, TACO-Verified | own speculative rollouts | policy drift (KL to ref < 0.007 nats, App. H) | 64 prompts × 8 per step; 200-500 steps |
| R MTP-RL | DAPO-Math-17K, KodCode-Light-RL-10K, GPQA | rollouts | policy drift ("acceptance collapse" of frozen MTP) | 8 prompts × 32 responses per step (Tab. 6); 200 steps (Tab. 3) |
| R Bebop §6.3 | reasoning, SWE, agent RL | rollouts | policy drift; entropy change; up to 64K / 128K tokens | n/s |
| R Intern-S2 | multi-task reasoning RL | latest-policy rollouts | policy drift; 65,536-token max | 8,192 responses per rollout batch |
| R Forge (grey) | agent RL | rollouts | "distribution drift" | n/s |
| R slime (grey) | DAPO-Math-17k | rollouts | policy drift; 24k max response | n/s |
| R veRL docs (grey) | mimo-7B math | rollouts | policy drift; 8k responses | n/s |
| R NeMo RL docs (grey) | none | rollouts | n/s | n/s |

- Serving streams are almost all simulated by concatenating or shuffling public benchmarks. Only TIDE runs live serving, and ATLAS claims to. GSM8K and Spider recur (OSD, Aurora, OnlineSPEC).
- The shift is a domain switch in serving work and policy drift in RL work. Long outputs are a third kind (TTS, TLT, Bebop). Several serving papers have no shift: DVI, 2503.07807, and AdaFlash's in-domain streams.
- RL work is mostly math (DAPO-Math-17K in 7 rows). Only Co-Training, Bebop and Forge go beyond math and code.
- Sample counts are thin or missing. TTS uses ~32 sequences per benchmark. Most RL papers give no prompt or step counts.
- Evaluation is either prequential on the stream (Aurora, OSD) or on a held-out test set after the pass (OmniDraft, DVI). A fixed held-out probe across rounds is rare; OSD's forgetting check (A.6) comes closest.

## 3. Training

| Paper | Draft init | Loss | What updates | Cadence | LR / optimizer | Temperature | Acceptance rule |
|---|---|---|---|---|---|---|---|
| S OSD | distilled on warm-up data | KD at error positions; FKL used (Tab. 1) | full draft | every 8 requests | n/s | n/s | rejection sampling (A.1) |
| S OmniDraft | pretrained Llama-68M, unaligned | RKL + 0.2 NLL | full or LoRA r=32, + head | every I requests | AdamW 1e-4 / 2e-5, constant | 0.01 | rejection sampling (§3.1) |
| S DVI | untrained layer-2 exit + LoRA | RKL KD → CE → REINFORCE | LoRA on draft head | ~1 step per prompt | n/s | 0 (greedy) | greedy match (§3.1) |
| S EvoSpec | EAGLE-2 head, source n/s | FKL on target top-256 | LoRA r=32 on W_q, W_v | every 32 admitted samples, async | 1e-5; optimizer n/s | 0 (main); 0.7/1.0 in App. F | greedy runs |
| S Aurora | public EAGLE-3 or random | KL on accepted + rejected branches | full draft | every 100 requests, async | AdamW 1e-5 (FT) / 1e-4 (scratch), constant | n/s | n/s ("longest matching prefix") |
| S TIDE | static English-trained EAGLE-3 (data n/s) | n/s (SpecForge trainer) | full draft | buffer threshold, shift-gated, async | n/s | n/s | n/s |
| S TTS | public EAGLE-3 / DFlash | position-weighted FKL + KL to previous draft | draft, reset per request | every S rounds (S = 1-10) | Adam; LR n/s | n/s | rejection sampling (§4) |
| S AdaFlash | pretrained DFlash | 0.8 CE + 0.2 clipped RKL | full + length head | every 128 samples, 2 epochs, async | AdamW 3e-4 | 0 (greedy) | rule described, greedy eval |
| S OnlineSPEC | from scratch, ~1000 samples/domain | n/s for EAGLE (CE in theory) | 3 heads, served as parameter average | per 40-prompt chunk, 5 epochs | 3e-5 / 6e-5 / 1.2e-4 (B.10); optimizer n/s | greedy (§4.1) | ratio test in Alg. 1, greedy runs |
| S 2503.07807 | generic Llama-3.2-1B-Instruct | FKL on rejected positions | full draft | buffer threshold, 1 epoch | 1e-6, batch 8; optimizer n/s | targets greedy; eval n/s | n/s |
| S ATLAS (grey) | n/s | n/s | adaptive speculator only | continuous | n/s | n/s | n/s |
| R FastGRPO | EAGLE-1 + FSPAD on ShareGPT-68K | n/s | full draft | every GRPO iteration, sync | AdamW 5e-5 | n/s for rollouts | greedy match (§2) |
| R ReSpec | offline KD warm-up (size n/s) | reward-weighted FKL | full draft | every I = 1 iteration, async | n/s | 0.6 (3B/7B), 0.4 (14B) | rejection rule (§2.2); variant used n/s |
| R TLT | warm-up on OpenThoughts2-1M | L1 on hidden states + CE | decoder layer | spot, ~every 10 steps, async | Adam; LR n/s | 0.9 | n/s |
| R NeMo RL SD | offline on DAPO policy responses, or UltraChat+Magpie | n/s (docs: soft CE) | EAGLE-3 head | per step (implied) | n/s | n/s | lossless rejection (§2.1); variant n/s |
| R SPARK | ShareGPT-pretrained | FKL on TopK(16) + low-rank logit correction | drafter, A, per-group B | B every round; drafter every step | 1e-4; optimizer n/s | 1.0, top-p 0.95 | rejection sampling (DFlash-style); EAGLE-style n/s |
| R Co-Training | official checkpoints | L_RL + λ L_draft (form, λ n/s) | draft submodule | every policy step, sync | n/s | n/s | n/s |
| R GrowMTP | random or native MTP | depth-coupled TV, verify-gated | head only, detached | every step, sync | AdamW 3e-4 (random) / 1e-4 (pretrained), cosine | 1.0 | rejection sampling (§2.2) |
| R MTP-RL | native MTP, or self-distilled from scratch (AdamW 5e-5, 5 epochs) | advantage-aware FKL + 0.2 CE | MTP + backbone, not detached | every minibatch, sync | 1e-6 (Tab. 6); RL optimizer n/s | 0.8 | "strict acceptance criteria" (§4), rule not named |
| R Bebop §6.3 | TV-trained checkpoint (offline SFT) | CE or TV | MTP heads only | n/s | n/s | n/s | rejection sampling; target-only as comparison |
| R Intern-S2 | n/s | KL → TV annealed by acceptance | draft, stop-grad | every RL iteration | n/s | rollout temp, value n/s | exact rejection sampling |
| R Forge (grey) | n/s | Top-K KL | MTP heads | continuous | n/s | n/s | n/s |
| R slime (grey) | native MTP | CE × 0.2 | MTP layer, detached | every step, sync | n/s | n/s | SGLang EAGLE path |
| R veRL docs (grey) | native MTP | MTP CE × 0.1 | all params, or MTP only (recommended) | every step | n/s | n/s | n/s |
| R NeMo RL docs (grey) | pretrained Eagle checkpoint | soft CE to detached policy logits | EAGLE-3 incl. LM head | every policy update, sync | n/s | n/s | n/s |

- Init splits into weak starts (OnlineSPEC from scratch, OmniDraft unaligned, DVI untrained, Aurora random option) and public or offline checkpoints. Online gains are largest from weak starts (section 4).
- The loss is some KL to target logits in nearly every row. Direction and masking (error positions, accepted-only, rejected branches) vary. Where papers ablate the loss, it matters little: AdaFlash's loss adds ~0.2 τ over OSD-style FKL, Aurora sees small differences, GrowMTP's differ by < 0.03 τ at K = 1.
- Serving work updates every N requests or when a buffer fills, often async on separate GPUs. RL work updates once per RL step, synchronously. TTS (per round) and SPARK (per round, closed form) adapt fastest.
- Learning rates span 1e-6 to 3e-4. Each paper sets its own; only OnlineSPEC and 2503.07807 sweep it. The optimizer is unnamed in about half the rows.
- Serving papers mostly decode greedily (DVI, EvoSpec, AdaFlash, OnlineSPEC, FastGRPO). RL papers that say so sample at 0.4-1.0 with rejection sampling. Bebop shows the acceptance rule changes the picture: under target-only acceptance the loss choice moves acceptance by < 0.3% (§6.1).

## 4. Online vs frozen results

| Paper | Matched comparison | Numbers | Frozen baseline strength | Paper's explanation when small |
|---|---|---|---|---|
| S OSD | online vs offline-distilled draft (10% data) | starts below, reaches ~full-data offline (Fig. 3, figure only) | weak: LLaMA-160M, original α 0.28-0.58 | none needed |
| S OmniDraft | none (vs unaligned drafter) | Vicuna-7B GSM8K 1.44× → 2.20× | very weak: acceptance 0.09-0.21 | n/a |
| S DVI | none (vs other drafts after one pass) | 2.16× vs EAGLE-1 2.05×, EAGLE-2 2.18× | no same-arch frozen draft | n/a |
| S EvoSpec | frozen 32k vs online LoRA vs online full-param (Tab. 4) | MAL 3.57 → 3.62 (OSD) → 3.64 (LoRA) → 3.72 (+ vocab) | strong: frozen full-vocab EAGLE-2 3.74 beats all online arms | speed gain comes from vocab pruning |
| S Aurora | frozen community EAGLE-3 vs online (Qwen3-8B) | mixed stream 2.63 → 3.08 (scratch) / 2.99 (pretrained); ordered 2.57 vs 2.46 | medium: AL 2.57-2.63, reduced vocab | ordered stream: scratch online still catching up |
| S TIDE | static draft vs online (gpt-oss-120b) | BS1 1.29-1.59× → 1.46-1.66×; non-English 0.70-0.86× → 1.08-1.11× | weak off-domain (English-only data) | n/a |
| S TTS | frozen public draft vs per-request updates | AL +41% avg (DFlash), +34% avg (EAGLE-3); throughput 1.54× at S = 5 | weak: EAGLE-3 AL 1.2-1.7 | n/a |
| S AdaFlash | frozen DFlash vs OSD-style vs AdaFlash (Qwen3-8B) | τ 5.86 → 7.05 → 7.28 (3.53× → 3.95× → 4.06×) | medium in domain, weak off (ShareGPT τ 3.40) | EAGLE-3 has far lower domain variance (0.225 vs 1.115 Std τ) |
| S OnlineSPEC | frozen same-type = 1.00× vs OSD vs Ens (Vicuna-7B) | Ens-EAGLE 1.14-1.41×, OSD-EAGLE 1.07-1.28× | very weak: AvgLen 1.14-1.48 | n/a; Ens-vs-OSD gap 0.05-0.21× vs ±0.02-0.05 std |
| S 2503.07807 | frozen vs online (OSD replay) vs offline | online beats frozen +2.5-13.9% at LR 1e-6; offline beats online 11-25% | generic 1B draft | online needs a smaller LR; 1 vs 3 epochs, rejected tokens only |
| S ATLAS (grey) | static vs static + adaptive | up to 500 TPS vs lower for static (figure) | proprietary Turbo speculator | n/a |
| R FastGRPO | with vs without online learning (Qwen2.5-7B) | gen 1.94× → 2.78×; E2E 1.74× → 2.49× | weak for task: ShareGPT-trained on math | n/a |
| R ReSpec | frozen EAGLE-3 vs unweighted KD vs reward-weighted KD | reward curves only (Fig. 10); no AL table | n/s | n/a |
| R TLT | no clean frozen arm | AL 4.59 vs 6.53 (Tab. 6, labels ambiguous); +OSD loss 6.53 → 6.77 | AL ~6.5 | n/a |
| R NeMo RL SD | offline vs online, two inits (Tab. 5) | DAPO init 1.77× → 1.78×, 1.53× → 1.52×; UltraChat init 1.51× → 1.63× | strong (DAPO init, AL 3.32) | "insurance against distribution mismatch rather than a general improvement" |
| R SPARK | online drafter vs online drafter + fast correction | AAL 2.52 → 3.47 (EAGLE3-style); 2.46 → 2.82 (DFlash-style) | no frozen arm; base AAL ~2.5 | n/a |
| R Co-Training | none (vs no-SD) | AL 2.28 / 3.45 / 3.63 | no frozen arm | n/a |
| R GrowMTP | frozen pretrained head; offline-trained-then-frozen head | τ 2.65 → 3.22 vs pretrained; 2.92 offline vs 2.91 online | offline head is strong (same data, objective) | only gain is 9.4% GPU-h; App. H bounds drift (KL < 0.007) |
| R MTP-RL | frozen MTP vs naive CE vs detached vs MTP-RL (7B GRPO) | math τ 2.32 → 2.55, 1.38× → 1.60×; detached 2.31 (worse than frozen) | medium (τ 2.32) | n/a |
| R Bebop §6.3 | frozen TV checkpoint vs online CE / TV | "no significant improvement"; online CE degrades (Fig. 9a, figure only) | very strong: 75-99% acceptance | acceptance drift is driven by entropy; mismatch ≈ 0 (§5.1) |
| R Intern-S2 | none | acceptance "continues to improve" (no numbers) | n/s | n/a |
| R Forge (grey) | none | claim only | n/s | n/a |
| R slime (grey) | frozen vs online MTP | 1464 → 1667 tok/s (+14% avg); 143 → 148 s/step | native MTP | n/a |
| R veRL docs (grey) | with vs without MTP | acceptance +14%, throughput flat or down on H20 | n/a | docs advise not enabling it yet |
| R NeMo RL docs (grey) | none | none | n/a | online "when the policy is changing" |

- Large online gains come with weak frozen baselines: OnlineSPEC (AvgLen 1.14-1.48), TTS (EAGLE-3 AL 1.2-1.7), OmniDraft, FastGRPO (chat draft on math), TIDE off-language.
- With a strong frozen baseline the gain is small or zero: EvoSpec, NeMo RL (DAPO init), GrowMTP vs offline head, Bebop.
- Only four papers run an OSD-style online baseline on the same draft: EvoSpec, AdaFlash, OnlineSPEC, TLT (as a loss). Each beats OSD by 0.02-0.2 AL, or 0.05-0.21× speedup.
- Many RL papers have no frozen arm at all: SPARK, Co-Training, Intern-S2, TLT. Their speedups are against no-SD.
- Where authors explain small gains, they blame a good init (NeMo), entropy rather than mismatch (Bebop), or small drift (GrowMTP). Nobody tests forgetting under repeated shifts; TIDE says so outright (§VI-C).

## 5. Where our setup sits

| | Ours (`experiments/online-set/`) | Field pattern |
|---|---|---|
| Draft / target | EAGLE-1 heads, Vicuna-7B-v1.3 | EAGLE-1 on Vicuna-7B matches OnlineSPEC; most 2026 work uses EAGLE-3 or DFlash on Qwen3 |
| Init | `gsm_shift` warm-up (switch stream); official ShareGPT EAGLE head (mixed stream) | the field splits between weak starts and public checkpoints; we have one of each |
| Stream | 100 rounds × 40 prompts; GSM8K rounds 0-49, Spider 50-99; also a mixed stream | same benchmark-concat style as OSD, Aurora, OnlineSPEC; the switch is the serving-side shift type |
| Training | EAGLE loss, lr 3e-5, 5 epochs/round, batch 4, AdamW reset each round | cadence and LR match OnlineSPEC; loss form is rarely stated elsewhere |
| Metric | top-1/top-3 coverage and churn on a fixed held-out probe (200 GSM8K + 200 Spider), plus prequential chunk scores | field reports accepted length or speedup; no paper reports top-k coverage or churn |
| Decoding | replay of target text, no live tree decoding, no wall-clock | the field measures live decoding; serving papers mostly decode greedily |
| Training cost | equal-compute arm (`single3x`); no wall-clock | most papers ignore cost; we control it through epochs |
| Seeds | one | field norm is one; OnlineSPEC (3 runs) is the bar to meet for ensemble claims |

- Our probe-based forgetting read-out is rarer than our stream. Only OSD (A.6) checks the old domain after a switch.
- Coverage on a probe is not comparable to anyone's AL or speedup. A reviewer will ask for AL from live decoding on at least one arm.
- Our gaps between arms are 0.2-0.4 coverage points on one seed. Without a seed spread we cannot say whether they are real.
