# Prior art: has complementary draft training been done?

Searched 2026-09-23. Four parallel sweeps (Semantic Scholar, OpenAlex, arXiv, web including OpenReview, ACL Anthology and GitHub), then full-text checks of the closest papers.

## Verdict

**The core idea has been done once, in a basic form, in 2023.** SpecInfer (Miao et al., arXiv 2305.09781; ASPLOS 2024) trains a pool of small drafts one after another, each on the prompts the earlier drafts got wrong, and merges their candidates into one token tree.

**No later paper extends it.** None of SpecInfer's 459 citing papers builds on its boost-tuning, and no paper found trains drafts at the token level on each other's rejections. What's still open is the token-level, modern-draft, equal-compute version.

## The prior work you must cite and beat

### SpecInfer, "collective boost-tuning" (direct precedent)

Verified in the arXiv version 1 text, section 3.1:

> "SpecInfer first fine-tunes one SSM at a time to the fullest and marks all prompt samples where the SSM and LLM generate identical subsequent tokens. Next, SpecInfer filters all marked prompt samples and uses all remaining samples in the corpus to fine-tune the next SSM to the fullest. By repeating this process for every SSM in the pool, SpecInfer obtains a diverse set of SSMs whose aggregated output largely overlaps with the LLM's output on the training corpus."

SSM means small speculative model, i.e. a draft.

| Aspect | SpecInfer |
|---|---|
| When drafts are trained | Offline, on OpenWebText |
| Unit that gets filtered | Whole prompt samples: drop the prompts a draft already matches |
| Weighting | Hard filtering, not weighted boosting |
| Draft type | Standalone small LMs (OPT-125M, LLaMA-160M) |
| How drafts are combined | Candidates merged into one token tree, verified in one pass. A learned scheduler picks which drafts to run and their beam settings. |
| Result | 26.4% (OPT-13B target) and 24.8% (LLaMA-7B target) more verified tokens per step |
| Baseline | One pre-trained draft that was not fine-tuned |
| Published version | ASPLOS 2024 keeps it as "merge-based token tree construction" and points to the arXiv version for the boost-tuning details. It lists voting, bagging and stacking as future work. |

### D²SD (closest recent work, arXiv 2606.04446, June 2026)

A second, differently built drafter proposes alternatives at the first drafter's most likely rejection point, and both feed one shared tree. The second drafter is **not** trained on the first one's failures. Its training samples "a prefix length from a truncated geometric prior". So the two drafters complement each other only at inference.

This paper uses the same motivation, "the second draft covers where the first fails", so the paper must compare against it.

### Token-level boosting of language models outside speculative decoding (method lineage)

| Paper | What it does |
|---|---|
| EnsemW2S (arXiv 2505.21959, ACL) | "a token-level ensemble strategy that iteratively combines multiple weak experts, systematically addressing the shortcomings identified in preceding iterations". This is AdaBoost-style boosting over tokens, used for weak-to-strong training. |
| LLMBoost (arXiv 2512.22309) | A chain of models, "each model rectifies the mispredictions of its predecessor" |

Token-level boosting of LMs is an existing technique. The new part is applying it to drafts, where the target's verification labels every token as accepted or rejected for free.

## Papers checked and ruled out as direct precedent

Every one of these uses several drafts or deliberate diversity, but none trains drafts on each other's failures. Items marked "full text" were checked in the method section, not just the abstract.

| Paper | Source of diversity | Checked |
|---|---|---|
| TAPS (2603.27027) | Different training data per draft | full text |
| MetaSD (2604.05417) | Drafters "fine-tuned on separate task-specific datasets" | full text |
| TreeGraft (2608.26112) | "drafter training-free" | full text |
| Minions (2402.15678) / Smurfs (SC 2025) | Drafts distilled on separate datasets, then majority vote | full text |
| Jakiro (2502.06282) | Mixture-of-experts architecture; no loss that makes the experts complementary | full text (arXiv sweep) |
| PosS (2506.03566) | One draft layer per draft position | full text (arXiv sweep) |
| TaskSpec (2505.08600) | One draft per task cluster | full text (arXiv sweep) |
| Multilingual specialized drafters (2406.16758) | One draft per language | abstract |
| CoSine (2503.10325) | Specialized drafters with confidence fusion | abstract |
| DASD (ISDFS 2026) | Learned router over existing drafts | abstract |
| Hydra, Medusa-2, Cascade Speculative Drafting, ReDrafter, Faster Cascades, Staged SD, Clover, Gumiho, HASS, EAGLE-3 | No objective between heads or drafts | full text (web sweep) |
| ResDecode (BDMA 2025) | "Residual" means an architectural head for long-range context | abstract (web) |

## What is still open

| Gap | Status |
|---|---|
| Per-token weighting on the tokens earlier drafts get rejected on | Not found |
| Soft boosting or negative-correlation loss across drafts | Not found in speculative decoding (0 hits for diversity, negative correlation or decorrelation losses) |
| Complementary training of EAGLE-style heads that read the target's hidden states | Not found |
| Learned per-token routing or mixing over a complementary cohort | Not found |
| Complementary cohort vs one strong draft at equal compute | Not found. SpecInfer only compared against an untuned pre-trained draft. |
| A modern re-evaluation of SpecInfer's boost-tuning against EAGLE-3-era drafts | Not found |

## How the paper's claim has to change

It can't say "the first to train drafts to cover each other's failures". It can say:

> SpecInfer showed that sequentially filtering prompts across small drafts helps. We make it token-level, apply it to modern draft heads, and show when a complementary cohort beats one strong draft at equal compute.

That's a "done right, at modern scale" contribution. It's publishable if the equal-compute result holds and it clearly beats SpecInfer-style prompt filtering, which must be a baseline.

## Limits of this search

- Three of the four keyword sweeps missed SpecInfer, even though its 2023 abstract says "collectively boost-tuned". Only the web sweep caught it. Keyword search is not proof that something doesn't exist.
- OpenAlex's citation data is sparse (4 citing papers for DistillSpec), and it rate-limited the sweep before it finished. The SpecInfer citation check was done on Semantic Scholar instead (459 citing papers, 88 matching ensemble terms, none extending boost-tuning).
- Semantic Scholar indexes August–September 2026 papers thinly.
- Most "partial" ratings rest on abstracts. The papers marked "full text" above are the ones that matter most, and those were checked.

## Search volume

| Sweep | Queries | Citation snowballs |
|---|---|---|
| Semantic Scholar | 35 | 13, plus SpecInfer (459 citing papers) |
| OpenAlex | 30 | 72 term-filtered |
| arXiv | 87 | none (arXiv has no citation index) |
| Web / OpenReview / ACL / GitHub | 46 | none |

The raw reports from each sweep, with every query and every candidate quote, are in the `search-reports/` folder next to this file.
