# Lookup drafter vs. EAGLE head: is there room to complement?

Queue item 2 (`paper/QUEUE.md`), from TreeGraft's future work (arXiv 2608.26112): train an EAGLE head to cover what a free lookup drafter misses. This first check asks whether the lookup drafter is right where the head is wrong.

## Setup

- **Lookup drafter:** prompt-lookup decoding. Match the last 3, 2 or 1 context tokens (prompt included) against earlier context and propose what followed; up to 3 candidates; no model. `code/lookup_overlap.py`.
- **Head:** the online-set `set` arm's head 1 on the held-out probe (200 GSM8K + 200 Spider prompts) at the warm-up (`init`), after GSM8K (`round_049`) and after Spider (`round_099`).
- **Positions:** exactly the probe positions the heads are scored on (47,741). The target's token matches the logged next token at 99.1% of them.

## Results (2026-10-25, one head, one probe)

| Head state / domain | Lookup top-1 | Head top-1 | Head top-3 | Lookup right, head top-3 wrong | **3 slots: head top-3** | **3 slots: head top-2 + lookup** | 4 slots: head top-3 + lookup |
|---|---|---|---|---|---|---|---|
| after GSM8K / GSM8K | 0.519 | 0.687 | 0.825 | 0.093 | 0.825 | **0.894** | 0.918 |
| after Spider / Spider | 0.397 | 0.616 | 0.761 | 0.104 | 0.761 | **0.837** | 0.865 |
| after Spider / GSM8K | 0.519 | 0.573 | 0.745 | 0.129 | 0.745 | **0.841** | 0.873 |
| warm-up / Spider | 0.397 | 0.100 | 0.146 | 0.345 | 0.146 | **0.478** | 0.491 |

- **The two drafters are complementary, unlike two heads.** At equal slots, swapping the head's 3rd guess for lookup's first adds 7–10 points of coverage. A second EAGLE head added 0.2–0.4 (`../online-set/`).
- **More than half of the trained head's top-3 misses are copyable from context:** 9.3 of 17.5 points on GSM8K, 10.4 of 23.9 on Spider.
- **Lookup covers an unseen domain:** before any Spider training it gets 0.40 top-1 on Spider, where the head gets 0.10. It also limits forgetting: after Spider training, head + lookup keeps GSM8K at 0.841.

## What this does and doesn't show

- Shows: a real, large complementarity between a lookup drafter and an EAGLE head, measured as single-position coverage.
- Doesn't show: our idea. Combining lookup and neural drafts at inference is **explored** (TreeGraft; SAM-Decoding, 2411.10666, a suffix automaton with EAGLE-2; Snowflake Arctic). Training the head to complement the lookup drafter is what looks open; its room is the gain from the head getting better on non-copyable tokens, which this check doesn't measure.
- Caveats: one head, one probe; coverage at one position, not accepted length or tokens/s (lookup proposes whole continuations, which may help accepted length more).

## Prior-art status (sweep 2026-10-25)

| Paper | Neural draft trained? | Trained aware of lookup? |
|---|---|---|
| TreeGraft 2608.26112 | No (small pretrained LM, not EAGLE) | No; "trained draft sources" named as future work |
| SAM-Decoding 2411.10666 | No (EAGLE-2 default) | No; heuristic switch; learned selector named as future work |
| SuffixDecoding 2411.04975 | No (EAGLE-3 fallback) | No; score threshold switch |
| Snowflake Arctic (docs) | Separately | Not stated; picks the better proposal |
| RASD 2503.03434 | EAGLE-2, standard training | No; draft prunes the retrieval tree, then merge |
| ReSpec 2511.01282 | No | No; entropy switch; lossy verification |
| Graft 2605.20104 | No (EAGLE-3) | No; training-free |
| SwitchSD 2609.20186 | Probes on the target, not a draft | No (abstract only) |
| CopySpec 2502.08923 | No | No |
| OmniDraft 2507.02659 | Yes, online | Partly: masks loss by n-gram-cache membership, but the cache bridges vocabularies and the loss pushes the draft *toward* it |
| OSD, DVI, OnlineSPEC, Aurora | Yes, online | No lookup component (abstract only) |

- **Explored:** combining lookup and neural drafts at inference (crowded).
- **Open:** training the neural draft to complement lookup, offline and online. Closest is OmniDraft, which differs in purpose and direction. Not yet searched: Semantic Scholar, OpenReview.
- **Reported hybrid gains:** accepted length +3–6% on general chat and math (SAM, Graft), large only on copy-heavy work (SuffixDecoding AgenticSQL 3.16 → 7.50; RASD document QA +10–50%). Our coverage gain is a different metric; GSM8K may land at the small end, Spider nearer the copy-heavy end.

## Next

Done: complement training (loss weight 0.1 or 0 on tokens lookup gets) gave no hybrid gain and cost the head alone 2–6 points of top-1. See `EXPERIMENT.md`. The complementarity is real, but it comes for free at inference; training the head for it adds nothing here.
