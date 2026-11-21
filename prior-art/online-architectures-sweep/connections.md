# Connections: what the S2 forward pass adds to lineage.md (2026-10-25)

Source: S2 `/citations` and `/references` for all 23 in-scope seeds plus DAS, SpecActor, RCSD and EfficientRollout (55 calls, 596 unique papers; `query-log-fwd.csv`). `how` comes from S2 citation contexts. Where S2 gives no context it is `unknown`.
## New papers: none
- Out of 176 speculative/draft papers not seen before, none is in scope. All 17 borderline rows are in `candidates-fwd.csv`. The nearest misses: APEX 2610.07780 learns its router online but its drafts stay fixed, and ExitTrain 2610.11750 may train offline (check the full text).
- Since no new paper turned up, there was nothing to hop from. The forward pass is saturated after one hop.
- MTP-RL now has an S2 ID and a DOI (10.18653/v1/2026.findings-acl.1871). It has no abstract and no arXiv ID.
## New edges (not in edges.csv)
- **Seeds the backward pass never read, now connected:** SPARK cites FastGRPO (builds-on: it adopts FastGRPO's concurrency-aware budget), plus ReSpec, TLT, NeMo RL and Co-Training. SPARK→Co-Training breaks date order (2608 cites 2609), so it is probably a v2 revision or an S2 mismatch.
  - GrowMTP cites OSD, ReSpec, Draft-OPD, and OCC and Bebop as baselines (joint-CE and TV-loss strategies).
  - Intern-S2 cites FastGRPO, ReSpec and NeMo RL.
  - PPOW cites OSD (as a baseline, App. F) and ReSpec.
  - Domain-draft best practices (2503.07807) is cited by TIDE and EvoSpec.
- **Re-labelled as critiques:** Bebop→ReSpec ("significant memory and latency overhead and yields limited" gains); MTP-RL→ReSpec (EAGLE-derived drafts "limit generalization").
- **Gaps in S2:** no reference list for OnlineSPEC or AdaFlash; misses DVI→OSD, TLT→OSD, Co-Training→MTP-RL. So edges.csv is the stronger source for outgoing edges. S2 adds incoming edges from papers nobody read.
## Who cites whom (both files combined)
- **Hubs:** OSD has 12 in-scope citers and ReSpec has 9. NeMo RL and FastGRPO have 4 each.
- **Serving cluster** (OSD, OmniDraft, DVI, OnlineSPEC, Aurora, TIDE, TTS, EvoSpec): the only links inside it besides OSD: OnlineSPEC↔Aurora, OnlineSPEC→DVI, TIDE→{OmniDraft, OnlineSPEC, TTS}.
- **RL cluster:** everything converges on ReSpec, FastGRPO and NeMo RL. The latest papers (Co-Training, SPARK, GrowMTP) cite 5 to 6 in-scope papers each. Nothing cites GrowMTP, SPARK, Intern-S2, PPOW or EvoSpec yet.
- **Bridges between the clusters** are still only OSD, and OnlineSPEC→ReSpec. GrowMTP→Draft-OPD and Bebop→Draft-OPD are the only RL papers citing a serving-side distillation paper. No RL paper cites Aurora, TIDE, OnlineSPEC, DVI or TTS.
## Similar methods, no citation either way
- **Separate losses for accepted and rejected tokens:** Aurora, Draft-OPD, DVI. Still no cross-citations.
- **Hot-swapped EAGLE-3 with an asynchronous trainer:** Aurora and TIDE. TIDE cites neither Aurora nor any RL paper.
- **Online LoRA on the draft:** EvoSpec and DVI.
- **EAGLE-family drafts trained during RL:** FastGRPO, TLT and ReSpec still do not cite one another. Later papers cite all three.
- **MTP heads trained during RL:** OCC and MTP-RL cite no other MTP paper; Bebop cites neither of them. Only Co-Training and GrowMTP link the MTP group.
- **The two continual-learning serving papers:** TIDE and EvoSpec share a reference (2503.07807) but do not cite each other.
## Isolated or near-isolated
- **AdaFlash 2607.19223:** no in-scope edge either way. S2 has no reference list for it, and its 5 citers are all offline parallel-draft papers.
- **OCC:** cites nothing in scope, though Co-Training and GrowMTP cite it. **FastGRPO:** cites nothing, but is cited 4 times.
- **Leaves with nothing citing them yet:** EvoSpec, TIDE, PPOW, Intern-S2, SPARK, GrowMTP.
- **RCSD:** S2 shows 0 citers and 11 references, none in scope. This confirms it is isolated.
- **Borderline seeds:** DomainBP is cited by two serving papers and cites nothing in scope.
