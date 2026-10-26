# Datasets used in speculative-decoding papers (sweep 2026-10-25)

For the mixed-stream gate (`paper/QUEUE.md` item 3). Subagent sweep of arXiv HTML; items it could not confirm are marked unverified.

## Recommended mix

GSM8K + Spider + CNN/DM + WMT14 De→En, optionally a ShareGPT slice as in-distribution control.

- Translation and summarization are where one EAGLE head is weakest (Spec-Bench), and where specialists gain most (MetaSD).
- CNN/DM and Spider are copy-heavy, so lookup matters there.
- Explored: GSM8K + Spider + CodeSearchNet + Finance-Alpaca is the OSD/Aurora/OnlineSPEC mix. Spec-Bench tasks with offline labeled specialists is MetaSD.

## Specialists vs one general draft

| Paper | Setting | Result |
|---|---|---|
| MetaSD 2604.05417 | Vicuna-7B, EAGLE-style drafters, offline; specialist vs one drafter trained on all tasks | Speedup: math 3.90 vs 3.05, summarization 3.38 vs 2.64, QA 2.92 vs 2.45, translation 2.50 vs 2.14, code 3.93 vs 3.78. Equal capacity of the general drafter unverified |
| TaskSpec 2505.08600 | LoRA drafts, 4 task clusters | Acceptance +3 to +12 pts |
| OSD 2310.07177 | Online, LLaMA-160M drafts per topic | Acceptance +0.1 to 0.2 |
| TAPS 2603.27027 | HASS and EAGLE-2, math vs ShareGPT | HASS: mixed beats specialists; EAGLE-2: math specialist wins by 0.17–0.43 acceptance length |

## Candidate datasets

| Dataset (HF id) | Domain | Copy-heavy? | Used by | Note |
|---|---|---|---|---|
| openai/gsm8k | Math | Low | Nearly all | Keep |
| xlangai/spider | SQL | Yes | OSD, Aurora, OnlineSPEC | Keep |
| abisee/cnn_dailymail | Summarization | High | Spec-Bench, EAGLE-3, CopySpec, RASD, MetaSD | Add |
| wmt/wmt14 (de-en) | Translation | Low | Spec-Bench, HASS, MetaSD | Add; EAGLE's weakest task |
| openai_humaneval, mbpp, code_search_net | Code | Medium | EAGLE-3, OmniDraft, OSD, Aurora | Weak; specialists barely help |
| gbharti/finance-alpaca | Finance QA | Low | OSD, Aurora, OnlineSPEC | Probably close to ShareGPT |
| lmsys/lmsys-chat-1m, allenai/WildChat-1M | Real chat | Mixed | OSD | Realistic traffic; topics need inferring |
| LongBench MultiFieldQA, Qasper | Document QA | High | RASD | Long context; check EAGLE-1 limits |

## Datasets per paper

| Paper | Datasets | Mix/shift | Largest / smallest gains |
|---|---|---|---|
| Aurora 2602.06932 | GSM8K, Spider, CodeSearchNet, Finance-Alpaca, chatbot prompts | Ordered and shuffled streams | Shuffled Qwen3-8B: acceptance length 3.08 vs 2.63 static |
| OnlineSPEC / Ens-EAGLE 2603.12617 | GSM8K, MATH, MMLU-math, CodeSearchNet, Spider, MBPP, Finance-Alpaca | Per benchmark | Spider lowest (1.12x, Vicuna-7B) |
| OmniDraft 2507.02659 | GSM8K, MBPP+HumanEval, Alpaca, XSum | One shift | Largest GSM8K, smallest XSum |
| DVI 2510.05421 | ShareGPT online; Spec-Bench eval | No | vs EAGLE-2: +0.56x RAG, −0.67x MT-Bench |
| EAGLE-3 2503.01840 | ShareGPT, UltraChat; MT-Bench, HumanEval, GSM8K, Alpaca, CNN/DM | No | Largest HumanEval, smallest CNN/DM |
| HASS 2408.15766 | ShareGPT; MT-Bench, HumanEval, GSM8K, translation | No | Largest HumanEval |
| Medusa 2401.10774 / Hydra 2402.05109 | ShareGPT; MT-Bench, Spec-Bench | No | Hydra: RAG lowest |
| SuffixDecoding 2411.04975 | SWE-Bench, AgenticSQL, Spec-Bench | No | AgenticSQL 5.3x |
| SAM-Decoding 2411.10666 | Spec-Bench, HumanEval, HAGRID | No | Largest summarization |
| RASD 2503.03434 | HumanEval, CNN/DM, MultiFieldQA, Qasper, DPR, NL2SQL, MedQA | No | Largest NL2SQL, doc QA |
| CopySpec 2502.08923 | MT-Redundant, CNN/DM, GSM8K self-correction | No | CNN/DM up to 2.35x |
| TreeGraft 2608.26112 | GSM8K, Alpaca, NQ, HumanEval, CNN/DM, MT-Bench | No | Alpaca +26.6% |
| Spec-Bench 2401.07851 | MT-Bench, WMT14, CNN/DM, NQ, GSM8K, RAG; 80 each | Eval only | EAGLE Vicuna-7B: math 2.44x, translation 1.79x; PLD beats EAGLE on summarization |
