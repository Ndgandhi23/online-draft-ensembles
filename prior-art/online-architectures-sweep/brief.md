# Brief: online draft architectures sweep

Read this whole file before your first query. Started 2026-10-25.

## Question

Which draft architectures do online draft-training methods for speculative decoding use? What do they update online, with what loss, on which targets? Our own experiments use EAGLE-1 heads on Vicuna-7B; we need to know if that is outdated relative to the online literature.

## Rules (from `~/Documents/Research/student-multiplicity/student-ensemble-empirical-study/literature/search-playbook.md` and `sweep-lessons.md`; read both)

- You own exactly one database. Do not touch the others (parallel agents on one API throttle each other).
- Search **every topic** below, in the order given in your prompt. Take each topic to saturation before starting the next.
- Saturation: stop a topic when consecutive new queries and citation hops return nothing new in scope, not when your list runs out.
- Log **every query** with its hit count and number of new in-scope papers, from the first query, in `query-log-<db>.csv` (columns: topic,query,hits,new_in_scope).
- Citation snowballs (forward citations of known items, term-filtered) beat keyword search. Do second hops from every new in-scope hit.
- Harvest vocabulary from every confirmed hit and feed it back into queries (e.g. "drafter adaptation", "speculator", "self-evolving", "continual", "test-time training", "on-policy distillation", "rollout acceleration").
- Known-item checks: your queries must re-find the known items per topic. If you miss one, record whether it was a vocabulary gap (fix queries) or structural (database lacks it).
- Collect evidence only; do not rank or score. Dedupe by arXiv ID.
- Write everything to files in this folder. Your final message: at most 8 lines.
- Never paste the S2 key anywhere; read it at call time: `curl -H "x-api-key: $(cat ~/.s2_api_key)"`. S2: 1 req/s, space 1.3 s. OpenAlex: space 1.5 s, add `mailto=ndgandhi23@gmail.com`, cap 150 requests. arXiv API: one query at a time, 3 s apart, 2–3 terms per query. Web search: cap 50 searches.

## Scope

**Include** (2023 on): methods where a speculative-decoding draft (any architecture) is **trained or updated while the system serves or while the target trains**, using the target's outputs or verification feedback. Includes continual / periodic retraining from serving logs, test-time training of drafts, drafts co-trained during RL rollouts, online selection among drafts that are themselves trained online.

**Exclude**: offline-only draft training; training-free methods (n-gram, lookup, layer-skip with no training); online *selection* among fixed drafts with no draft training (log these as borderline with reason). Borderline cases still get a row with `excluded=yes` and a one-line reason.

## Topics

- **T1 Serving-time adaptation**: draft updated from live traffic / distribution shift. Known items: OSD 2310.07177, Aurora 2602.06932, TIDE 2602.05145.
- **T2 Drafts during RL post-training**: draft kept in sync with a changing policy during rollouts. Known items: ReSpec 2510.26475, Online Draft Co-Training 2609.07108, FastGRPO (find ID).
- **T3 On-policy / feedback distillation and test-time training of drafts**: learn from rejections, self-distillation loops. Known items: DVI 2510.05421, Draft-OPD 2605.29343, OmniDraft 2507.02659.
- **T4 Online ensembles / multiple online-trained drafts**. Known items: OnlineSPEC (Ens-EAGLE) 2603.12617, OSD multi-draft variant.

Already known (still record them if found, but the value is in what's new): OSD, OmniDraft, DVI, OnlineSPEC, ReSpec, Online Draft Co-Training, Draft-OPD, Distribution-Aware SD for RL 2511.13841, Aurora, TIDE, EvoSpec, RCSD, FastGRPO, SpecActor 2511.16193. Cached S2 citing papers for 7 of these: `../online-problems-check/raw/s2.json` (S2 agent: start from it instead of refetching).

## Output per discovery agent

`candidates-<db>.csv` with columns: arxiv_id,title,year,topic,included(yes/no),reason,draft_architecture_from_abstract,source_query_or_hop

Leave detailed architecture extraction to the full-text phase.

## Round 2: snowball from what we found, and connect the papers

After discovery, every included paper is a seed.

- **Backward:** read the paper's reference list (arXiv HTML full text) and its related-work section. Every cited paper that is in scope is a candidate.
- **Forward:** papers citing each seed (S2 `/paper/{id}/citations`, then OpenAlex `cites:`), term-filtered. One agent per API, run after discovery finishes.
- **Connections:** record every in-scope citation edge as `citing,cited,how` in `edges.csv`. `how` is one of: builds-on (extends its method), baseline (compares against it), related-work-only, critiques. Note shared lineages: which papers descend from OSD, which from EAGLE, which from RL rollout work, and which cite nothing else in scope (isolated).
- Repeat on new finds until a hop adds nothing in scope.
- Seed order: the OSD paper and its direct descendants first, then the other known items, then the new discovery finds.
