# Online draft architectures sweep (2026-10-25)

Question: which drafts do online draft-training methods use, and is our EAGLE-1 setup outdated?

Method: the empirical-study playbook (`brief.md`). One agent per database (S2, OpenAlex, arXiv, web) over 4 topics, with known-item checks and query logs (`query-log-*.csv`). Round 2 snowballed backward from OSD through reference lists (`edges.csv`, `lineage.md`) and forward through S2 citations (`edges-fwd.csv`, `connections.md`); the forward pass found nothing new in 596 papers. Every in-scope paper was read in full, and the earlier notes were re-checked against the sources (`corrections.md`, `fulltext-notes/`). Scope calls are in `merged.md`; the full table is `architectures.csv`.

## Result: 20 papers + 5 grey sources in scope

| Draft | Serving-time online | Online during RL |
|---|---|---|
| EAGLE-1 | OnlineSPEC (Ens-EAGLE) | FastGRPO, TLT (default) |
| EAGLE-2 | EvoSpec | |
| EAGLE-3 | Aurora, TIDE, TTS | ReSpec, NeMo RL, Co-Training, SPARK (EAGLE-3-style) |
| DFlash / diffusion | AdaFlash, TTS | Co-Training (DFlash, DSpark) |
| MTP heads | | MTP-RL, GrowMTP, Bebop (§6.3), slime, veRL, Forge |
| Independent small LM | OSD, OmniDraft, 2503.07807 (borderline) | |
| Self-speculative | DVI | |
| Not stated | ATLAS (blog) | Intern-S2 |

Out after full text: Draft-OPD, PPOW, RCSD, DistillSpec, GTO (offline); OCC (MTP head never used as a draft); DAS (suffix tree, no training); SpecActor (frozen drafts).

## What it means for us

- **EAGLE-1 is defensible, not outdated.** Our baseline OnlineSPEC uses it, as do FastGRPO and TLT. TLT picked it on purpose: EAGLE-1 reaches 6.53 accepted length at 1× training cost, HASS 6.67 at 3×, EAGLE-3 6.83 at 7× (TLT Table 7). Serving-time work since 2026 mostly uses EAGLE-3 or DFlash, so an EAGLE-3 check (queue 2c) still matters for reviewers.
- **Online ensembles are still almost empty.** OnlineSPEC averages 3 heads' parameters into one deployed head (§3.3). ATLAS has two speculators (one static, one adaptive), with the architecture and loss undisclosed. OSD's multi-draft variant routes whole queries to topic drafts.
- **Online updates mostly don't help a well-trained draft:**
  - NeMo RL: 1.77× → 1.78×
  - GrowMTP ties an offline head (2.92 vs 2.91)
  - Bebop finds no significant improvement
  - EvoSpec's frozen full-vocab draft beats all of its online variants
  - 2503.07807 has offline beating online by 11–25%

  Gains appear with a weak start or a domain shift (AdaFlash, TTS, FastGRPO, NeMo's weak init +0.07–0.12×). OnlineSPEC's gain over OSD (0.05–0.21×) is close to its run-to-run spread (±0.02–0.05).
- **The literature is split.** The serving-side and RL-side papers connect only through OSD, plus one citation from OnlineSPEC to ReSpec. Same-method groups never cite each other: Aurora and TIDE; Aurora, DVI and Draft-OPD (separate losses for accepted and rejected tokens); TLT, ReSpec and FastGRPO; the MTP-in-RL papers. AdaFlash and RCSD are isolated.

## Caveats

- Grey sources disclose little.
- S2 lacks reference lists for OnlineSPEC and AdaFlash.
- Sections and numbers come from agent reads checked against the full text. Only the TLT cost table was checked again by the main thread (in its notes, not the PDF).

## Other write-ups

- `variations.md`: how the papers differ in metrics, data and training
- `future-work.md`: every future-work item, quoted; `future-work-summary.md`: the short version
