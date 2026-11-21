# Sanity check: is "what goes wrong when drafts train online" open?

Run on 2026-10-23.

## Verdict

Mostly not open. The main problems are already measured, some in exactly our setup. The idea should not go forward as stated.

## Method

- Full-text reads (arXiv HTML) of 8 papers on online draft training:
  - OSD (2310.07177)
  - OmniDraft (2507.02659)
  - DVI (2510.05421)
  - OnlineSPEC (2603.12617)
  - ReSpec (2510.26475)
  - Online Draft Co-Training (2609.07108)
  - Draft-OPD (2605.29343)
  - Distribution-Aware SD for RL (2511.13841)
- Every paper citing those 8 papers in Semantic Scholar: 193 citing papers in total, 136 of them citing OSD.
- 12 keyword searches, 50 results each, from 2023 on, such as "speculative decoding catastrophic forgetting", "speculative decoding continual learning", "drafter adaptation stale" and "speculative decoding distribution shift drafter".
- Raw results are in `raw/s2.json`.

## What is already measured

| Problem | Already measured by | What they did |
|---|---|---|
| **Forgetting** | OSD 2023, Appendix A.6 | GSM8K then Alpaca-finance. "the rate for Gsm8k remains consistent, suggesting that the draft model retains its learned knowledge without showing signs of forgetting" |
| **Slow recovery, hard switch** | OSD 2023, Appendix A.8 | GSM8K then Spider with no transition, the same stream as ours. "a notable dip in the token acceptance rate at the juncture ... However, the acceptance rate quickly recovers" |
| **Gradual drift** | OSD 2023, Appendix A.8 | A linear blend from GSM8K to Spider. "the decline in the token acceptance rate is much less discernible" |
| **Recovery after a data shift and after a target-model shift** | OmniDraft 2025, Appendix B.6 | GSM8K to MBPP+HumanEval, and switching the target between Qwen2.5 7B and 14B. Shows the drop and the recovery, and that a cache speeds recovery |
| **Staleness during RL training** | ReSpec 2025; FastGRPO 2025; Distribution-Aware SD 2025; Online Draft Co-Training 2026 | ReSpec: "We identify three critical gaps ... diminishing speedups at large batch sizes, drafter staleness under continual actor updates, and drafter-induced policy degradation" |
| **Staleness under traffic shift** | Aurora (2602.06932, 2026); TIDE (2602.05145, 2026); DVI 2025 | Aurora lists "domain-drift degradation, as the target model is repurposed to new domains and the speculator becomes stale" as one of three named problems |

## What is still not measured

| Problem | Status |
|---|---|
| **Churn**: tokens right before an update and wrong after | Not found in the online-drafting papers |
| **Ensemble collapse** | Only in Ens-EAGLE, the one online ensemble. Our notes trace it to ordinary causes: the learning-rate grid, a warm-up that restarts every round, and Hedge locking on |
| **Stability–plasticity tradeoff for drafts** | Not measured as a tradeoff. OSD found no forgetting, which suggests there may be little to trade off |

## Corrections to what I said earlier

- **"Nobody measured forgetting" was wrong.** OSD measured it in 2023 and found none.
- **"About 6–8 papers do online draft training" was too low.** This check found at least 15, including Aurora, TIDE, EvoSpec, RCSD, FastGRPO, ReSpec, OmniDraft, DVI and Draft-OPD. The area is more active than I said.
- **The earlier search missed these because it read abstracts only.** OSD's forgetting and shift results are in its appendix. This is the same failure as SpecInfer in the earlier sweep: keyword and abstract searches are not enough to show a gap.

## What is left

The open pieces are small:
- churn in online drafts
- the collapse of one specific method

Neither is enough for a paper on its own.
