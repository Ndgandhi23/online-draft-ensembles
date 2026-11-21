# Lead overview

Written 2026-10-24. Every lead here is something a paper itself says is open or left for future work. Each one comes with the paper's own words.

## How this was made

- **Papers read:** the 24 ensemble speculative decoding papers from October 2025 on that have an arXiv HTML version.
- **What was read:** each paper's limitations, future-work, discussion and conclusion sections, in full text.
- **What counts as a lead:** something the paper says it did not do or leaves open. It also has to fit the proposal, which trains several draft heads together so they cover each other's misses in one shared tree, offline and then online.
- **Quotes:** copied from the arXiv HTML text, so math symbols may be missing.
- **Not checked:** whether a later paper has already done any of these.

The proposal's terms, briefly:
- **Draft:** a small model or head that guesses the target's next tokens.
- **Shared tree:** all drafts' guesses checked by the target in one pass.
- **Online:** the drafts keep training while in use.

## Leads that fit the proposal

### 1. Train the drafts that feed a shared tree

**TreeGraft: Adaptive Multi-Drafter Grafting for Tree-Based Speculative Decoding** (arXiv 2608.26112, August 2026)

TreeGraft combines two existing drafts into one shared tree. It does not train them.

> "TreeGraft is drafter training-free and does not train additional draft heads or auxiliary draft modules."

> "Combining TreeGraft with trained draft sources is therefore a natural direction for future work."

**Fit:** close. The proposal trains heads for exactly this kind of shared tree.

### 2. A learned routing policy, and end-to-end speed for merged trees

**TAPS: Task Aware Proposal Distributions for Speculative Sampling** (arXiv 2603.27027, March 2026)

TAPS trains one draft on math and one on chat, then combines them by confidence routing or by merging their trees.

> "The routing policy is intentionally simple and confidence-based rather than learned or cost-aware."

> "Acceptance length is our primary metric, so this paper does not establish end-to-end deployment trade-offs for routing or merged-tree verification."

> "We evaluate one target model, two source domains, two speculative backbones, and four benchmarks."

**Fit:** medium. The proposal's primary metric is tokens per second for a merged tree, which TAPS says it did not measure. TAPS's drafts are specialists trained on different data, while the proposal's are trained together.

### 3. Better rules for weighting drafts over time

**TABED: Test-Time Adaptive Ensemble Drafting for Robust Speculative Decoding in LVLMs** (arXiv 2601.20357, January 2026)

TABED weights several drafts at test time by how far each was from the accepted tokens in recent steps. Its drafts are not trained.

> "TABED can also leverage trained draft models"

> "A more theoretically grounded approach to modeling the relationship between the past time-step window and the dynamic ensemble weights could further improve the method."

**Fit:** medium, for the online part. Ens-EAGLE's weighting rule (Hedge) locks onto one head early. TABED says its own weighting rule could be improved.

### 4. Draft selection when the input keeps changing

**MetaSD: Multi-Drafter Speculative Decoding with Alignment Feedback** (arXiv 2604.05417, Findings of ACL 2026)

MetaSD uses a bandit, an online rule that learns which option pays off, to pick one of several drafts at each step.

> "While we briefly discuss handling non-stationarity in Appendix H, more sophisticated techniques could be investigated. This could involve incorporating change detection mechanisms or developing MAB algorithms specifically tailored to the non-stationary nature of language generation."

> "the computational overhead associated with evaluating multiple drafters at each step could potentially outweigh the speedup benefits."

**Fit:** medium, for the online part. "Non-stationary" means the input changes over time, like the GSM8K → Spider switch in our runs. MetaSD picks among fixed drafts; the proposal trains them.

### 5. Start online drafter selection from an offline router

**Not-a-Bandit: Provably No-Regret Drafter Selection in Speculative Decoding for LLMs (HedgeSpec)** (arXiv 2510.20064, October 2025)

HedgeSpec picks among drafts online, scoring every draft from the target's own outputs at no extra cost.

> "offline routing could complement HedgeSpec by providing a 'warm start' in the initial steps, which we leave for future investigation."

**Fit:** weak to medium. It is about selection among fixed drafts, not training. It is the closest stated lead to the start of an online run, where Ens-EAGLE's selection goes wrong.

### 6. Acceptance-aligned training objectives for several heads

**DBLast: Dependent Block Drafting for Stochastic Speculative Decoding** (arXiv 2608.05448, August 2026)

DBLast trains several "category" heads, each a different way the text could continue, with an objective aimed at acceptance.

> "It does not, however, provide the formal guarantees of an unbiased estimator or lower bound, leaving tighter acceptance-aligned objectives as an interesting direction for future work."

> "A formal characterization of the relationship between the soft training distribution and the resulting greedy-branch proposal remains open."

**Fit:** medium. The proposal's coverage loss is also an acceptance-aligned objective over several heads. DBLast's heads produce one sampled continuation per step, not a multi-draft tree.

### 7. Multi-draft verification when the drafts are different models

**Global Resolution: Optimal Multi-Draft Speculative Sampling via Convex Minimization** (arXiv 2511.15898, November 2025)

> "Future work could examine the efficacy of this algorithm in the multi-step setting, or extend it to non-i.i.d. draft settings."

"Non-i.i.d. drafts" means drafts that don't all come from the same distribution, for example from different heads.

**Fit:** weak. This is theory about verifying the drafts, while the proposal is about training them. It matters only if the proposal runs with sampling instead of greedy decoding.

### 8. Online adaptation starting from released checkpoints

**OnlineSPEC: When Drafts Evolve: Speculative Decoding Meets Online Learning** (arXiv 2603.12617, ICML 2026)

> "Our experiments train initial draft models from scratch on offline data, rather than directly adopting publicly released checkpoints."

**Fit:** weak. It is a stated limitation, not a direction. It would matter if the online part started from a public EAGLE checkpoint.

## Papers checked with no stated lead that fits

| Paper | arXiv | What its limitations or future work say instead |
|---|---|---|
| D²SD | 2606.04446 | No future-work statement found; the "Limitation" paragraph motivates its own method |
| WhiFlash | 2606.07710 | Memory overhead, larger models, continuous batching |
| DIVERSED | 2604.07622 | Block-level relaxed verification, cross-task transfer of its verifier |
| UniVer | 2605.04543 | Co-designing sampling, verification and tree structure |
| HyCo | 2610.21436 | Deployment scope, judge quality, statistics, device requirements |
| Hierarchical SD | 2510.19705 | Combining with single-draft techniques |
| PyramidSD | 2510.12966 | No explicit future-work direction found |
| SpecActor | 2511.16193 | None found |
| MemSpec, SpecQuant, GoodSpeed, TSLT | various | Edge memory, quantization, fairness, communication, vocabularies |
| SpecTr-GBV, ResiSpec, Watermarkable multi-draft, CoSpec | various | None found that touches draft training |
