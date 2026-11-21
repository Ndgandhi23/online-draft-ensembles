# Merged candidates after discovery (2026-10-25)

Scope calls by the main thread, on agent evidence. "check" = settle in full text.

## In scope (papers)

| arXiv | Paper | Topic | Full text read? |
|---|---|---|---|
| 2310.07177 | OSD | T1/T4 | yes (seed-notes) |
| 2507.02659 | OmniDraft | T3 | yes |
| 2509.21792 | FastGRPO | T2 | yes |
| 2510.05421 | DVI | T3 | yes |
| 2510.26475 | ReSpec | T2 | yes |
| 2511.16665 | TLT | T2 | yes |
| 2602.05145 | TIDE | T1 | yes |
| 2602.06932 | Aurora | T1 | yes |
| 2603.12617 | OnlineSPEC / Ens-EAGLE | T4 | yes |
| 2604.26779 | NeMo RL SD | T2 | yes |
| 2605.09329 | Test-Time Speculation | T3 | yes |
| 2605.27390 | EvoSpec | T1 | yes |
| 2605.28184 | OCC (joint MTP in RL) | T2 | yes; **out on full text** (MTP never used as a draft) |
| 2605.29343 | Draft-OPD | T3 | yes; **settled: offline** post-SFT stage, frozen target → out |
| 2606.12370 | Bebop (Breaking Entropy Bounds) | T2 | yes; method offline (pre-RL), §6.3 online-vs-frozen evidence kept |
| 2607.19223 | AdaFlash | T3 | yes (full) |
| 2608.04962 | SPARK | T2 | yes (full) |
| 2609.07108 | Online Draft Co-Training | T2 | yes |
| 2609.16648 | GrowMTP | T2 | yes (full) |
| — | MTP-RL (ACL Findings 2026, 2026.findings-acl.1871) | T2 | yes (ACL Anthology PDF) |
| 2608.13505 | Intern-S2-Preview | T2 | yes; **settled: online** per RL iteration (one subsection, architecture not stated) |
| 2605.14978 | Performance-Driven Policy Optimization for SD (PPOW) | T3 | yes; **settled: offline** RL post-training → out |
| 2503.07807 | Domain draft models: best practices | T1 | yes; borderline: OSD-replay online arm loses to offline by 11-25% |

## Grey sources (no paper)

All read directly on 2026-10-25 (miles docs URL 404; its content is covered by the slime tutorial and docs). Full-text results: `architectures.csv`, corrections: `corrections.md`.

ATLAS (Together blog), MiniMax Forge (blog), slime/miles/vime online MTP, veRL MTP docs, NeMo RL Eagle3 docs.

## Excluded

| arXiv | Paper | Reason |
|---|---|---|
| 2511.13841 | DAS | suffix-tree drafter, no training (full text) |
| 2511.16193 | SpecActor | selects among fixed drafts (full text) |
| 2610.29527 | RCSD | offline training despite "continual" (full text; S2/arXiv abstracts said yes) |
| 2310.08461 | DistillSpec | offline on-policy KD |
| 2509.22134 | GTO | offline |
| 2610.02670, 2610.15246, 2607.25816 | LEAP, ObsSpec, tool-call speculator | speculate actions / tool outputs, not target tokens |
| T4 multi-draft (TABED, MetaSD, Not-a-Bandit, TAPS, …) | | select among fixed offline drafts |
