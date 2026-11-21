# Known items, Semantic Scholar leg (2026-10-25)

All 14 known items are in S2. Keyword queries (bulk, CS, 2023 on) re-found every one, so this leg has no vocabulary gap and no structural miss.

| Item | arXiv | Re-found by | Notes |
|---|---|---|---|
| OSD (incl. multi-draft variant) | 2310.07177 | T1 queries (`"online speculative decoding"`, `+ online + distill*`) | The multi-draft variant is inside the OSD paper; S2 has no separate record |
| Aurora | 2602.06932 | T1 queries; cites OSD and OnlineSPEC | |
| TIDE | 2602.05145 | T1 queries (`continual`, `self-improving`) | |
| EvoSpec | 2605.27390 | T1 queries; in the cached OSD citers | 0 citations so far, so no forward hop |
| RCSD | 2610.29527 | T1 queries (`continual learning`, `rejection`) | Not linked to any seed in the citation graph |
| ReSpec | 2510.26475 | T1/T2 queries (`stale`, `evolving`) | |
| Online Draft Co-Training | 2609.07108 | T1 queries; cites ReSpec | |
| FastGRPO | 2509.21792 | T1 queries (`online + distill*`, `drift`) | Not in any cached seed's citers, a citation-graph gap |
| DAS for RL | 2511.13841 | broad sweep (`"speculative decoding"` sweep) and `continual` | Its drafter is a suffix tree with no parametric training, so I marked it borderline |
| SpecActor | 2511.16193 | T2 rollout query and broad sweep only | Its abstract says "decoupled" and "fastest-of-N", never "online". Abstract shows selection among draft methods only, so borderline pending full text |
| DVI | 2510.05421 | T1 queries (`continual`, `drift`) | Not in any cached seed's citers |
| Draft-OPD | 2605.29343 | broad sweep and T2 `on-policy distillation` query | It says "on-policy distillation", never "online", so T1 phrasings miss it |
| OmniDraft | 2507.02659 | T1 queries (`online`, `serving`) | |
| OnlineSPEC (Ens-EAGLE) | 2603.12617 | T1 queries (`online`, `evolving`, `verification feedback`) | Has only 5 citers in S2 and is cited by none of the other seeds |

## S2 quirks that mattered

- In S2's bulk index, `"speculative decoding"` returns only 973 papers (CS, 2023 on). I pulled all of them plus the `speculative sampling`, `drafter/speculator/draft model + LLM`, `multi-token prediction` and speculative-rollout sets (about 3,700 records in all), then screened them for online-training terms. This broad sweep is why I'm confident about saturation.
- Bare `drafter`, `speculator` and `hedge` match education, finance and design papers even with the CS filter. Pair them with `"speculative decoding"` or `LLM`.
- The citation graph is incomplete. FastGRPO, DVI, OnlineSPEC, RCSD and TLT (2511.16665, new) are each linked to few or none of the other in-scope papers. Keyword search found them where snowballing did not.
- The S2 record for MTP-RL (no arXiv ID) has an empty abstract, so its row rests on the title alone.
