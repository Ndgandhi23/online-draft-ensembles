# Known-item checks: OpenAlex

48 of 150 requests used (2026-10-25). Topic order: T2, T3, T4, T1. Mailto set, 1.6 s spacing.

## Structural finding: no usable citation graph

OpenAlex barely links citations for 2025-26 arXiv work in this area:

- Every known item except OSD has `cited_by_count` 0. OSD shows 5; S2 has hundreds.
- Forward citations of all 20 in-scope items: 6 hits, none in scope.
- Backward refs: only TLT has any `referenced_works` (4). The other 19 have none.
- `related_works` hop: 16 works, all noise (ship hulls, token classification).

So the brief's preferred snowball (`cites:W<id>,title_and_abstract.search:<term>`) gave nothing here. Coverage came from boolean `title_and_abstract.search` queries with "speculative" or "drafter" as an anchor term. The S2 agent's citation hops are the real snowball for this sweep.

## Per topic

| Topic | Known item | Found? | Query that found it | Miss type |
|---|---|---|---|---|
| T1 | OSD 2310.07177 | yes (W4387596095) | t1_q1 domain shift; t1_q7 | - |
| T1 | Aurora 2602.06932 | yes (W7128386444) | t1_q1, t1_q3 "training-serving" | - |
| T1 | TIDE 2602.05145 | yes (3 duplicate records) | t3_q2 self-improving; t1_q2 incremental | - |
| T2 | ReSpec 2510.26475 | **no** | DOI lookup, title.search, relevance search all fail | structural (not indexed) |
| T2 | Online Draft Co-Training 2609.07108 | yes (W7212081978) | t2_q1, t2_q5, t2_q14 | - |
| T2 | FastGRPO | **no** | title.search FastGRPO / "concurrency-aware speculative decoding", relevance search | structural (not indexed); arXiv ID still unknown |
| T3 | DVI 2510.05421 | yes (W4414976588) | t2_q9, t3_q4 | - |
| T3 | Draft-OPD 2605.29343 | yes (W7162753994) | t2_q10, t3_q3 | - |
| T3 | OmniDraft 2507.02659 | yes, no arXiv DOI on record (W7196947171) | t3_q6 "adaptive drafter"; t1_q5 on-device | DOI lookup misses it (record has no arXiv DOI); keywords find it |
| T4 | OnlineSPEC 2603.12617 | yes (W7136242041) | t3_q1, t4_q3 "online learning" | - |
| T4 | OSD multi-draft variant | via OSD record | - | It is a section of OSD, so there is no separate record |

Other already-known items: DAS 2511.13841, SpecActor 2511.16193, EvoSpec 2605.27390 and RCSD 2610.29527 were all re-found by keyword queries.

## New in-scope items, none of them in the brief's known list

These rows are marked included=yes in candidates-openalex.csv:

- TLT / Adaptive Drafter ("Taming the Long-Tail", mit-han-lab/fastrl). T2. The drafter keeps training on idle GPUs during RL. The OpenAlex record has no arXiv ID.
- GrowMTP 2609.16648. T2. An MTP draft head trained from scratch inside the RL loop.
- MTP-RL. T2. Advantage-aware MTP training during RL. No arXiv ID on record.
- Bebop / "Breaking Entropy Bounds" 2606.12370. T2. Compares online MTP update strategies during RL; it concludes that pre-RL TV-loss training removes the need for online updates.
- SPARK 2608.04962. T2. Uses verification feedback to update EAGLE3- and DFlash-style drafts during GRPO rollouts.
- Test-Time Speculation 2605.09329. T3. Online distillation of the speculator at test time, for long generations.
- AdaFlash 2607.19223. T3. On-policy distillation (reverse KL) that keeps adapting a diffusion drafter to the deployment distribution.
- Domain draft models 2503.07807. T1. Borderline-in: a study comparing online and offline distillation on historical user queries.

## Vocabulary notes

- Terms that worked: "adaptive drafter", "evolving target", "verification feedback", "on-policy distillation" (works only next to "speculative"), "self-improving", "continual" + serving.
- Hyphenated terms ("on-policy", "co-training") split into separate tokens, so they flood results with policy documents and flight papers. "draft" alone floods with legislation and genomes; always pair it with "speculative".
