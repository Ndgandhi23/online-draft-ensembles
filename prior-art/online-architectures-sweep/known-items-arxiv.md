# Known-item check: arXiv API leg (2026-10-25)

Database: export.arxiv.org/api/query, 2-3 ANDed terms, sorted by submittedDate desc, 3.2 s spacing. 132 logged queries (incl. 3 bulk pulls screened locally by keyword; `new_in_scope` counts included rows first found by that query). No citation graph in this database, so no snowball hops; recency covered by date-sorted queries plus a bulk pull of every `abs:"speculative decoding"` paper back to 2025-12 (~600 papers) screened by keyword.

| Topic | Known item | Found? | First query that hit |
|---|---|---|---|
| T1 | OSD 2310.07177 | yes | `abs:"speculative decoding" AND abs:"knowledge distillation" AND abs:"online"` |
| T1 | Aurora 2602.06932 | yes | `abs:speculator AND abs:online AND abs:adapt` (vocabulary: "speculator", not "draft") |
| T1 | TIDE 2602.05145 | yes | same as Aurora |
| T2 | ReSpec 2510.26475 | yes | `abs:"drafter" AND abs:"on-policy"` |
| T2 | Online Draft Co-Training 2609.07108 | yes | `abs:"speculative decoding" AND abs:"on-policy"` |
| T2 | FastGRPO | yes, ID **2509.21792** | `abs:speculator AND abs:online AND abs:adapt` |
| T3 | DVI 2510.05421 | yes | `abs:"drafter" AND abs:"on-policy"` |
| T3 | Draft-OPD 2605.29343 | yes | `abs:"speculative decoding" AND abs:"on-policy"` |
| T3 | OmniDraft 2507.02659 | yes | `abs:"draft model" AND abs:"online learning"` |
| T4 | OnlineSPEC 2603.12617 | yes | `abs:"speculative decoding" AND abs:"verification feedback"` |
| T4 | OSD multi-draft variant | yes (same record as OSD; abstract says "(multiple) draft model(s)") | as OSD |

Other already-known items, all re-found: EvoSpec 2605.27390, RCSD 2610.29527, Distribution-Aware SD 2511.13841, SpecActor 2511.16193.

No misses, so no vocabulary gaps or structural misses to report. Vocabulary that mattered: "speculator" (Aurora, TIDE, FastGRPO, Test-Time Speculation would be missed by "draft"-only queries), "verification feedback", "online distillation", "on-policy".

## Flags for the full-text phase

- **2511.13841 (DAS)** is on the known list, but its abstract describes a *nonparametric* suffix-tree drafter rebuilt from recent rollouts, with no parametric training. Under the brief's scope it reads as borderline/excluded; marked `no` in the CSV.
- **2511.16193 (SpecActor)**: abstract describes selection among draft methods (Fastest-of-N), with no draft training mentioned. Marked `no` pending full text.
- **2606.12370 (Bebop)**: tests online MTP updating during RL and concludes pre-RL TV-loss training makes it unnecessary. Included as evidence for T2, but it argues against online updating.
- **2610.28998 (FlashNext-RL)** keeps the MTP head frozen during agentic RL (counter-evidence, excluded).

## New in-scope items not on the known list

- 2605.09329 Test-Time Speculation (T3): online distillation of DFlash / EAGLE-3 / PARD speculators during long generations.
- 2607.19223 AdaFlash (T3): reverse-KL OPD that keeps adapting a diffusion drafter to the deployment distribution.
- 2609.16648 GrowMTP (T2): MTP draft head trained from scratch inside the RL loop.
- 2608.04962 SPARK (T2): verification feedback refines EAGLE3-/DFlash-style drafts during GRPO rollouts.
- 2511.16665 TLT (T2): adaptive drafter trained on idle GPUs during long-tail RL rollouts.
- 2606.12370 Bebop (T2): see flag above.

T4 note: no new papers with multiple drafts that are each trained online. Every multi-draft hit (TABED, MetaSD, Not-a-Bandit, TAPS, CoSine, TreeGraft, SpecRouter, BanditSpec) selects or ensembles among *fixed* drafts. These are logged as borderline rows with `included=no`.
