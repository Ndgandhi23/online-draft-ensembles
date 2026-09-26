# Sweep 3 (disprove) — OpenReview

Date: 2026-09-25. Owner: OpenReview only (no OpenAlex / S2 / arXiv calls). Followed `student-ensemble-empirical-study/literature/search-playbook.md`: every query logged with hit counts, vocabulary harvested from hits, stopped at saturation.

**Claim under attack:** no work trains several separate drafts or draft heads *jointly* with a loss defined over all of them (a coverage loss −log(1−Π_k(1−q_k(y*))), a WTA/MCL/oracle/min-over-drafts loss, or a cross-draft diversity/negative-correlation loss) for speculative decoding or another draft-then-verify setup (MTP heads, parallel decoding).

## Verdict

**DIRECT: none found. CLOSE: none found.** OpenReview contains no submission, including withdrawn, rejected and desk-rejected ones, and no review text that joint-trains multiple drafts or heads under a coverage, WTA/MCL/oracle, or diversity loss for draft-then-verify decoding.

Caveat on strength: abstract- and review-level only. PDFs could not be opened (see Access), so a loss that appears only in a method section and not in the abstract would be missed.

## Access / reachability

- v1 `api.openreview.net/notes/search`: reachable (200), but results are mostly DBLP/CoRR imports with OR-style term matching. It is poor for recent venues. Used for 6 queries, then dropped.
- api2 `api2.openreview.net/notes/search`: **reachable and the workhorse.** It covers ICLR 2024–2026, NeurIPS 2024–2026, ICML 2024–2026, COLM 2025/2026, TMLR, ACL ARR and workshops. It also returns review, comment and rebuttal notes (untitled), whose text I regex-scanned for leads. The `group=` parameter works as a **prefix** filter (e.g. `group=ICML.cc/2025` covers the conference and its workshops), and the scoped results include "Submitted to", "Withdrawn", "Desk Rejected" and "Rejected by TMLR" notes.
- api2 `/notes?invitation=...`, `/notes?content.venueid=...`, `/notes?id=`, `/notes?forum=`, and **all PDF endpoints** (`openreview.net/pdf`, `api.openreview.net/pdf`, `api2.openreview.net/pdf`): **403 ChallengeRequiredError** (bot challenge) from about the 20th minute of the session. So no exhaustive venue listing, no full review threads and no PDF quotes. Venue coverage is instead approximated by group-scoped search paged up to 1000 notes per query.
- **ICLR 2027:** the group `ICLR.cc/2027/Conference` exists, but group-scoped search returns 0 notes for "speculative decoding", "drafter", "multi-token prediction" and "draft model". Submissions are not public yet. **This is a gap; recheck once the ICLR 2027 submissions are released.**
- NeurIPS 2026: only 6–9 public notes match (submissions are mostly still private). Also a gap.
- ENLSP 2024 (`NeurIPS.cc/2024/Workshop/ENLSP`): 0 hits. The group id may be different; not resolved.

## Known-item validation (re-found on OpenReview)

| Known item | Forum | Venue (as listed) |
|---|---|---|
| SpecInfer | M9faBAM3A_ | CoRR 2023 (v1) |
| HASS | T9u56s7mbk | ICLR 2025 Poster |
| GTO | dwPdYFqVWO | ICLR 2026 Poster |
| Jakiro | fNIsoDWzGk | Submitted to ICML 2025 (rejected); CoRR j7Ty9nccKb |
| VSD | 7xO0ADKJu8 | ICML 2026 |
| MetaSD | 5haYLrlyGj (ICLR 2025 submission), 9UhD23nNnY / f1YNZZjmbf (ARR) | |
| TAPS | b3M22Zalih | SPIGM @ ICML |
| TreeGraft | 20izlaGfWU | CoRR 2026 |
| OnlineSPEC | atmmJEFuci | ICML 2026 ("When Drafts Evolve") |
| Medusa | PEpbUobfJv | ICML 2024 |
| Hydra | FbhjirzvJG | COLM |
| EAGLE-1 / EAGLE-3 | 1NdN7eXyb4 / 4exx1hUffq | ICML 2024 / NeurIPS 2025 |
| MTPC | i6nuapVUDZ (ICLR 2026 sub), 6kCEyw9god (ICML 2026) | |
| LoRA-MCL | SL8o2trbQN (found via review text; WTA over LoRA adapters for NTP, not SD) | |
| In-batch Ensemble Drafting | 8o7131Lm83 (ICLR 2025 withdrawn), ffDhpmwqdu (SCOPE) | |

Not re-found on OpenReview: 2410.17765, DBLast, D²SD, CONDOR, LiLiCorr, AngelSpec, WhiFlash, EAGLE-2. These may simply not be on OpenReview. This is not evidence of a vocabulary gap, because the queries did re-find every item that is on OpenReview.

## Candidates examined and rejected (closest first)

| Forum | Title / venue | Why not DIRECT/CLOSE |
|---|---|---|
| 0EP01yhDlg | Faster LMs with Better Multi-Token Prediction Using Tensor Decomposition (ICLR 2025 submission) | Rank-r CP mixture of MTP heads trained jointly under a **mixture likelihood**, used with self-speculative decoding. The loss is over all components, but the components form *one* mixture draft distribution, not separate candidates; no coverage, WTA or diversity term. Borderline NO. PDF blocked, so no verbatim quote. |
| i6nuapVUDZ / 6kCEyw9god | MTPC (known) | Same shape: a joint mixture/circuit over future tokens. Known item. |
| fNIsoDWzGk | Jakiro (known) | MoE experts give decoupled candidates; abstract claims "diverse predictions" but no set-level loss is named. Known item. |
| xaA5tlCHDi / ugRJVwcjbZ | PosS / SPEED: Position Specialists (ICLR 2026 sub; COLM 2026) | Multiple draft layers, but each specializes on a different **position**; no loss over the set of candidates for one token. NO. |
| 3V559xWIWc | SALF & TALF: tree-aware loss (ICLR 2026 sub) | Tree-aware loss over branches for a **single** draft model. NO. Tangential: a set-level loss, but over one drafter. |
| GJbrk55Bt8 | List-Level Distribution Coupling (NeurIPS 2025) | Maximizes P(at least one draft matches the target), but via **sampling/coupling (Gumbel)**, with no training. NO. It is the inference-side analogue of the coverage objective; cite as related. |
| N1L5TgtkAw, 9KxnxWOBA5, BhE1AvOT7s, gpsczXOsHn, sqZP2BlxRu, 5FAUpLjndj | Multi-draft speculative sampling theory / verification (ICLR 2025–26) | Verification or OT side only; drafts sampled i.i.d. from one drafter. NO. |
| ZqnVidXtxV, NLdAp0Oizb | LK losses; Halfway SD | Acceptance-rate loss for a single drafter (Halfway: drafter plus target jointly). NO. |
| 5haYLrlyGj, JMmljf895g, TABED, In-batch Ensemble, 20izlaGfWU | MetaSD, Not-a-Bandit, TABED, IbED, TreeGraft | Multiple drafters, but **pretrained separately**, then selected or combined at test time. NO (and not CLOSE, since they have no coverage or WTA loss). |
| lLAbJF3AGC, gKInyC9nlQ, 886MED3HTB, 0ObGn4e1IS, nBO9DnjNi0 | MTP-D; On MTP; Amphista; Gumiho; RLMedusa | Heads trained jointly, but each on its own position with per-head CE/distill/RL; no cross-head set loss. NO. |
| Kf5I0OrZrr | DistillBeam | Multi-trajectory distillation into a single drafter. NO. |
| yrkf0GxTe7 | DIVERSED | Ensemble in the *verifier*. NO. |

**Review-text leads:** 130 untitled review/comment notes matched the concept regex. The only ones in the SD domain are: a MetaSD reviewer calling it "an ensemble of draft models" (throughput critique; no prior-work claim); a SpecTr-GBV rebuttal on "negative correlations" between drafts (theoretical independence assumption, not a loss); and a GLS review ("boosting the probability that at least one draft matches the target", which is sampling). **No reviewer cited prior work doing joint set-level draft training.**

## Harvested vocabulary (fed back into queries)
"decoupling correlations among candidates" (Jakiro), "multi-draft speculative sampling", "block drafts / blockwise parallel", "specialized drafters", "alignment feedback", "position specialists", "tree-aware loss", "list matching", "at least one draft matches", "mixture of experts heads", "rank-r canonical decomposition".

## Saturation
The last 15 concept queries, group-scoped to ICLR 2026, NeurIPS 2025 and ICML 2026 ("draft diversity loss", "jointly train multiple drafters", "winner-take-all draft", "coverage draft heads", "complementary drafters"), and 14 workshop-scoped queries returned **0 new in-scope forums**. I stopped there.

## Gaps
1. ICLR 2027 and NeurIPS 2026 submissions are not yet public: **recheck ICLR 2027 after the public submission release (~Oct 2026).**
2. PDFs and full forum threads are blocked by the challenge, so screening is title/abstract plus whatever review notes search surfaced. Borderline 0EP01yhDlg is unverified at the loss level.
3. Private or non-released rejected submissions (e.g. ICML/NeurIPS rejections that are not made public) are invisible by construction.
4. ENLSP group id not resolved.

Totals: 141 logged queries; 5,969 unique forums harvested; 130 review-text regex leads screened.

## Query log
| # | API / scope | Query | Hits | New forums | Review-text leads | Err |
|---|---|---|---|---|---|---|
| 1 | v1 | speculative decoding | 100 | 100 |  |  |
| 2 | v1 | SpecInfer | 1 | 0 |  |  |
| 3 | v1 | Jakiro | 0 | 0 |  |  |
| 4 | v1 | HASS harmonized speculative sampling | 100 | 22 |  |  |
| 5 | v1 | GTO group tree optimization speculative | 100 | 52 |  |  |
| 6 | v1 | "speculative decoding" drafters | 100 | 0 |  |  |
| 7 | v2 | speculative decoding | 100 | 27 |  |  |
| 8 | v2 | "speculative decoding" multiple drafters | 100 | 18 |  |  |
| 9 | v2 | Jakiro | 12 | 4 |  |  |
| 10 | v2 | harmonized speculative sampling | 100 | 26 |  |  |
| 11 | v2 | speculative decoding | 300 | 177 | 1 |  |
| 12 | v2 | speculative decoding multiple drafters | 300 | 47 | 0 |  |
| 13 | v2 | multiple draft models speculative decoding | 300 | 48 | 0 |  |
| 14 | v2 | ensemble of drafters | 300 | 55 | 1 |  |
| 15 | v2 | draft heads jointly trained | 300 | 37 | 2 |  |
| 16 | v2 | multi-token prediction heads diversity | 300 | 58 | 0 |  |
| 17 | v2 | speculative decoding diversity loss | 300 | 26 | 0 |  |
| 18 | v2 | speculative decoding winner-take-all | 300 | 17 | 1 |  |
| 19 | v2 | speculative decoding multiple choice learning | 300 | 4 | 0 |  |
| 20 | v2 | draft tree coverage loss | 300 | 27 | 2 |  |
| 21 | v2 | multiple drafters jointly trained | 200 | 43 | 0 |  |
| 22 | v2 | diverse draft heads | 200 | 4 | 0 |  |
| 23 | v2 | complementary drafters speculative | 200 | 8 | 0 |  |
| 24 | v2 | cooperative drafters | 200 | 67 | 1 |  |
| 25 | v2 | co-training draft models | 200 | 37 | 0 |  |
| 26 | v2 | mixture of drafters | 200 | 27 | 0 |  |
| 27 | v2 | mixture of experts draft head speculative | 200 | 16 | 0 |  |
| 28 | v2 | multiple draft heads speculative decoding | 200 | 3 | 0 |  |
| 29 | v2 | multi-draft speculative decoding training | 200 | 1 | 0 |  |
| 30 | v2 | draft tree at least one token accepted | 200 | 5 | 0 |  |
| 31 | v2 | oracle loss multiple heads | 200 | 13 | 1 |  |
| 32 | v2 | multiple choice learning language model | 200 | 117 | 4 |  |
| 33 | v2 | winner-take-all multiple hypotheses language model decoding | 200 | 33 | 6 |  |
| 34 | v2 | diversity regularization draft model | 200 | 13 | 14 |  |
| 35 | v2 | negative correlation learning heads | 200 | 47 | 6 |  |
| 36 | v2 | set-level loss draft candidates | 200 | 38 | 1 |  |
| 37 | v2 | top-k coverage draft training | 200 | 83 | 3 |  |
| 38 | v2 | acceptance length training objective draft tree | 200 | 4 | 0 |  |
| 39 | v2 | tree-aware draft training loss | 200 | 5 | 0 |  |
| 40 | v2 | multi-head drafting decoupled heads | 200 | 32 | 0 |  |
| 41 | v2 | parallel decoding heads diversity | 200 | 34 | 0 |  |
| 42 | v2 | Medusa heads joint training | 200 | 17 | 0 |  |
| 43 | v2 | Hydra heads speculative | 200 | 39 | 0 |  |
| 44 | v2 | EAGLE draft training objective | 200 | 29 | 0 |  |
| 45 | v2 | ensemble speculative decoding | 200 | 5 | 0 |  |
| 46 | v2 | multiple small models draft verify | 200 | 23 | 0 |  |
| 47 | v2 | heterogeneous drafters | 200 | 15 | 1 |  |
| 48 | v2 | draft model specialization router | 200 | 13 | 0 |  |
| 49 | v2 | multi-drafter | 16 | 1 | 0 |  |
| 50 | v2 | multi-candidate speculative decoding | 200 | 0 | 0 |  |
| 51 | v2 | multi-draft speculative sampling drafter training | 200 | 9 | 0 |  |
| 52 | v2 | training drafts for multi-draft verification | 200 | 16 | 0 |  |
| 53 | v2 | draft candidate diversity speculative | 200 | 2 | 0 |  |
| 54 | v2 | decorrelate draft candidates | 200 | 10 | 0 |  |
| 55 | v2 | candidate correlation tree drafting | 200 | 32 | 0 |  |
| 56 | v2 | diverse proposals speculative sampling | 200 | 23 | 0 |  |
| 57 | v2 | specialized drafters domain experts speculative | 200 | 17 | 1 |  |
| 58 | v2 | drafter collapse identical candidates | 200 | 25 | 3 |  |
| 59 | v2 | multiple draft sequences acceptance probability optimize | 200 | 15 | 0 |  |
| 60 | v2 | learning to draft multiple candidates | 200 | 25 | 0 |  |
| 61 | v2 | optimal transport multi-draft | 200 | 24 | 0 |  |
| 62 | v2 | SpecTr drafter | 200 | 37 | 1 |  |
| 63 | v2 | draft distribution optimization acceptance rate multiple drafts | 200 | 4 | 0 |  |
| 64 | v2 | list decoding draft | 200 | 20 | 0 |  |
| 65 | v2 | beam drafting training | 200 | 105 | 0 |  |
| 66 | v2 | multi-token prediction multiple hypotheses | 200 | 33 | 1 |  |
| 67 | v2 | MTP heads winner-take-all | 200 | 35 | 0 |  |
| 68 | v2 | multi-head prediction diversity loss language model | 200 | 21 | 3 |  |
| 69 | v2 | parallel draft heads complementary | 200 | 3 | 0 |  |
| 70 | v2 | self-speculative decoding multiple exits jointly | 200 | 12 | 0 |  |
| 71 | v2 | early exit drafters joint training | 200 | 114 | 0 |  |
| 72 | v2 | cascade of drafters trained jointly | 200 | 128 | 0 |  |
| 73 | v2 | hierarchical drafting multiple drafters | 200 | 16 | 0 |  |
| 74 | v2 | federated drafters speculative | 200 | 14 | 0 |  |
| 75 | v2 | online distillation multiple drafters | 200 | 42 | 1 |  |
| 76 | v2 | draft ensemble distillation | 200 | 54 | 0 |  |
| 77 | v2 | knowledge distillation drafter ensemble | 200 | 11 | 0 |  |
| 78 | v2 | hedging draft | 200 | 53 | 0 |  |
| 79 | v2 | portfolio of drafters | 200 | 149 | 0 |  |
| 80 | v2 | multi-sample drafting | 200 | 52 | 0 |  |
| 81 | v2 group=ICLR.cc/2027 | speculative decoding | 0 | 0 | 0 |  |
| 82 | v2 group=ICLR.cc/2027 | drafter | 0 | 0 | 0 |  |
| 83 | v2 group=ICLR.cc/2027 | multi-token prediction | 0 | 0 | 0 |  |
| 84 | v2 group=ICLR.cc/2027 | draft model | 0 | 0 | 0 |  |
| 85 | v2 group=ICLR.cc/2026 | speculative decoding | 1000 | 60 | 1 |  |
| 86 | v2 group=ICLR.cc/2026 | drafter | 164 | 0 | 0 |  |
| 87 | v2 group=ICLR.cc/2026 | draft heads | 1000 | 39 | 0 |  |
| 88 | v2 group=ICLR.cc/2026 | multi-token prediction | 1000 | 54 | 2 |  |
| 89 | v2 group=ICLR.cc/2025 | speculative decoding | 1000 | 81 | 0 |  |
| 90 | v2 group=ICLR.cc/2025 | drafter | 104 | 0 | 0 |  |
| 91 | v2 group=ICLR.cc/2025 | draft heads | 1000 | 35 | 2 |  |
| 92 | v2 group=ICLR.cc/2025 | multi-token prediction | 1000 | 82 | 3 |  |
| 93 | v2 group=NeurIPS.cc/2025 | speculative decoding | 1000 | 194 | 3 |  |
| 94 | v2 group=NeurIPS.cc/2025 | drafter | 27 | 0 | 0 |  |
| 95 | v2 group=NeurIPS.cc/2025 | draft heads | 1000 | 124 | 1 |  |
| 96 | v2 group=NeurIPS.cc/2025 | multi-token prediction | 1000 | 460 | 0 |  |
| 97 | v2 group=NeurIPS.cc/2026 | speculative decoding | 6 | 6 | 0 |  |
| 98 | v2 group=NeurIPS.cc/2026 | drafter | 0 | 0 | 0 |  |
| 99 | v2 group=NeurIPS.cc/2026 | draft heads | 1 | 0 | 0 |  |
| 100 | v2 group=NeurIPS.cc/2026 | multi-token prediction | 9 | 9 | 0 |  |
| 101 | v2 group=ICML.cc/2026 | speculative decoding | 500 | 122 | 1 |  |
| 102 | v2 group=ICML.cc/2026 | drafter | 28 | 0 | 0 |  |
| 103 | v2 group=ICML.cc/2026 | multi-token prediction | 500 | 303 | 0 |  |
| 104 | v2 group=ICML.cc/2025 | speculative decoding | 500 | 120 | 0 |  |
| 105 | v2 group=ICML.cc/2025 | drafter | 23 | 0 | 0 |  |
| 106 | v2 group=ICML.cc/2025 | multi-token prediction | 500 | 270 | 0 |  |
| 107 | v2 group=colmweb.org/COLM | speculative decoding | 500 | 62 | 0 |  |
| 108 | v2 group=colmweb.org/COLM | drafter | 31 | 0 | 0 |  |
| 109 | v2 group=colmweb.org/COLM | multi-token prediction | 500 | 103 | 1 |  |
| 110 | v2 group=TMLR | speculative decoding | 500 | 103 | 4 |  |
| 111 | v2 group=TMLR | drafter | 7 | 0 | 0 |  |
| 112 | v2 group=TMLR | multi-token prediction | 500 | 192 | 0 |  |
| 113 | v2 group=ICLR.cc/2026 | draft diversity loss | 200 | 0 | 6 |  |
| 114 | v2 group=ICLR.cc/2026 | jointly train multiple drafters | 200 | 13 | 1 |  |
| 115 | v2 group=ICLR.cc/2026 | winner-take-all draft | 200 | 2 | 19 |  |
| 116 | v2 group=ICLR.cc/2026 | coverage draft heads | 200 | 1 | 0 |  |
| 117 | v2 group=ICLR.cc/2026 | complementary drafters | 200 | 11 | 3 |  |
| 118 | v2 group=NeurIPS.cc/2025 | draft diversity loss | 200 | 65 | 11 |  |
| 119 | v2 group=NeurIPS.cc/2025 | jointly train multiple drafters | 200 | 45 | 0 |  |
| 120 | v2 group=NeurIPS.cc/2025 | winner-take-all draft | 200 | 6 | 2 |  |
| 121 | v2 group=NeurIPS.cc/2025 | coverage draft heads | 200 | 4 | 0 |  |
| 122 | v2 group=NeurIPS.cc/2025 | complementary drafters | 200 | 9 | 1 |  |
| 123 | v2 group=ICML.cc/2026 | draft diversity loss | 200 | 92 | 4 |  |
| 124 | v2 group=ICML.cc/2026 | jointly train multiple drafters | 200 | 53 | 2 |  |
| 125 | v2 group=ICML.cc/2026 | winner-take-all draft | 200 | 38 | 8 |  |
| 126 | v2 group=ICML.cc/2026 | coverage draft heads | 200 | 66 | 0 |  |
| 127 | v2 group=ICML.cc/2026 | complementary drafters | 200 | 20 | 1 |  |
| 128 | v2 group=ICML.cc/2025/Workshop/ES-FoMo-III | speculative decoding | 19 | 0 | 0 |  |
| 129 | v2 group=ICML.cc/2025/Workshop/ES-FoMo-III | draft heads multi-token | 62 | 34 | 0 |  |
| 130 | v2 group=ICML.cc/2024/Workshop/ES-FoMo-II | speculative decoding | 7 | 4 | 0 |  |
| 131 | v2 group=ICML.cc/2024/Workshop/ES-FoMo-II | draft heads multi-token | 26 | 22 | 0 |  |
| 132 | v2 group=NeurIPS.cc/2024/Workshop/ENLSP | speculative decoding | 0 | 0 | 0 |  |
| 133 | v2 group=NeurIPS.cc/2024/Workshop/ENLSP | draft heads multi-token | 0 | 0 | 0 |  |
| 134 | v2 group=ICLR.cc/2025/Workshop/SCOPE | speculative decoding | 5 | 0 | 0 |  |
| 135 | v2 group=ICLR.cc/2025/Workshop/SCOPE | draft heads multi-token | 19 | 12 | 0 |  |
| 136 | v2 group=NeurIPS.cc/2025/Workshop | speculative decoding | 194 | 42 | 0 |  |
| 137 | v2 group=NeurIPS.cc/2025/Workshop | draft heads multi-token | 300 | 112 | 0 |  |
| 138 | v2 group=ICLR.cc/2026/Workshop | speculative decoding | 137 | 77 | 0 |  |
| 139 | v2 group=ICLR.cc/2026/Workshop | draft heads multi-token | 300 | 210 | 0 |  |
| 140 | v2 group=colmweb.org/COLM/2026/Workshop | speculative decoding | 54 | 23 | 0 |  |
| 141 | v2 group=colmweb.org/COLM/2026/Workshop | draft heads multi-token | 300 | 220 | 0 |  |
