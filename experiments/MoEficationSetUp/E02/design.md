# Experiment 2: does a larger, specialized MoE give better draft candidate sets?

Written 2026-10-20, after experiment 1 failed (see `roadmap.md`, "Outcome"). All rules below are fixed before any E0–E2 result is seen.

## Why experiment 1 could not test the intuition

The intuition: a larger MoE whose experts specialize automatically produces more diverse, task-spanning candidates than one draft's top-N, so fewer positions are missed by every draft.

Experiment 1 did not test this:

1. **Not larger.** MoEfication split the same FFN. Each pass used 1/4 of it and three passes used 3/4, against a dense head whose top-N is free.
2. **Nothing to specialize on.** Training was GSM8K only; Spider was zero-shot. Experts could not learn tasks they never saw.
3. **Lossy construction.** SiLU MoEfication loses signal at 4/16 experts (the oracle-routing check showed it is the sparsity, not the router).

## Framing

Coverage@N is set-level. A single calibrated draft's top-N is already a diverse set, and it is the best N-set given what that draft knows. Other drafts help only when they know something it does not (capacity, different data or specialization) **and** are individually competent. In the ensemble decomposition, set error = mean member error − diversity, so diversity bought with member accuracy is a wash; arm A of experiment 1 showed exactly that. The target is **union coverage** (competent members with uncorrelated errors), not maximal disagreement.

Fair cost axes for a draft are active compute per step (latency) and parameters (memory). Comparing against a total/k-sized model would make the baseline artificially weak. Every result is reported at matched active compute, with parameters listed.

## E0: complementarity ceiling (existing checkpoints, eval only)

For pairs of existing drafts (B0 general, B1 GSM-tuned, S1b R0, A pass 1/2/3), on gsm_test and spider:

- **union@2:** top1(M1) ∪ top1(M2), compared with top2(M1) and top2(M2).
- **union@4:** top2 ∪ top2 (deduplicated, then filled), compared with top4 of each.
- **rescue rate:** P(top1(M2) = y* | y* ∉ top2(M1)).
- **oracle selector:** for each position, whichever model's top-N hits. This is the ceiling for a router that always knows the right expert.

Also run these by entropy quartile.

**Rule:** complementarity is "present" if some pair's union@2 exceeds the better single model's top-2 by at least 1 point on some set. The key pair is B0 ∪ B1 on Spider (generalist vs GSM specialist).

## E1: capacity headroom (one training run)

Train a dense FFN at 2× width (function-preserving init: duplicate the neurons and halve `W_down`) on the same data with the same epochs as B1.

**Rule:** if its val top-1 is less than 0.5 points above B1, FFN capacity is not the bottleneck, and any MoE gain has to come from specialization rather than size.

## E2: multi-domain upcycled MoE (the direct test)

**Data.** Training is GSM8K train (cached, 1200 prompts) plus Spider train (1200 new prompts, different databases from Spider dev). Evaluation sets:

- gsm_test (300)
- spider dev (300)
- **MBPP** (about 400 prompts, code, zero-shot third domain)

Validation uses the last 100 prompts of each training domain.

**Arms.** All are FFN-only on cached features, with the same total optimizer steps as D1 unless noted.

| Arm | What | Active FFN compute | FFN params | Readouts |
|---|---|---|---|---|
| D1 | dense, fine-tuned on mix | 1× | 1× | top-N |
| D1-set | dense, plus a set-aware loss (WTA over its own top-N / rank loss) | 1× | 1× | top-N |
| D1w | dense, 3× wide (function-preserving init) | 3× | 3× | top-N |
| DE | 3 dense heads, different seeds and data order, on mix | 3× | 3× | pooled |
| BTX | experts = {B0, GSM-only dense, Spider-only dense} + learned top-1 router, short joint fine-tune (T1 + load balance) | 1× / 3× | 3× | top-1-expert top-N; K=3 passes pooled |
| BTX-oracle | BTX with the expert chosen by the true domain label (GSM→GSM expert, Spider→Spider expert, MBPP→B0) | 1× | 3× | top-N (specialization upper bound) |
| UP | sparse upcycling: E=4 copies of the dense FFN plus small noise, top-1 router, T1 + load balance on mix | 1× / K× | 4× | top-1-expert top-N; K=3 passes pooled |
| UP-set | UP plus the WTA set term (β=1) | same | same | same |

**Primary comparisons** (coverage@2, then @4; paired bootstrap over prompts, 95% CI):

1. At 1× active compute: BTX and UP top-1-expert top-N vs D1 and D1-set. This is the "more parameters for free" claim.
2. At 3× active compute: BTX and UP pooled vs DE and D1w. This is the "diverse routes beat equal-cost alternatives" claim.

The intuition is supported if comparison 2 is at least +1 point with the CI excluding 0 on at least two of the three sets, or on MBPP (the zero-shot "span more tasks" set).

**Secondary:**

- coverage by entropy quartile
- rescue rate of passes 2..K
- router–domain mutual information (does specialization emerge?)
- per-pass top-1
- BTX vs BTX-oracle (how much specialization a learned router recovers)

**Stated prior (so the result can surprise me):** most of any MoE gain will come from the 1×-compute readout (capacity plus specialization). Pooled vs DE will be about a tie in-domain, with a small win, if any, on MBPP and in entropy Q4.

## Not doing (and why)

- **An existing MoE LLM as a draft:** its tokenizer does not match Vicuna, it was not trained as a drafter, and it is expensive. Little information per GPU-hour.
- **Deeper MoEfication fine-tuning:** the 4/16 loss is structural; upcycling avoids it.

## Deferred

- Tree-depth effects (diversity may matter more at depth ≥ 2).
- Real speculative-decoding speedup (only if coverage gains appear).

## Results

### E0 and E1 (2026-10-20)

- **E0: complementarity is not present.**
  - Comparing two drafts' top-1s (filled to 2 unique tokens) against the better draft's own top-2, the gain is at most +0.4 points (S1b with B0, GSM).
  - The key pair, B0 with B1 on Spider, gains +0.11 points [+0.02, +0.19].
  - A perfect per-position choice between two drafts adds only about 1–2 points at N=2 (GSM 93.3 vs 91.5).
  - Drafts trained differently miss mostly the same positions. Full tables are in `results/e0_complement.json` and `logs/e0_complement.log`.
- **E1: capacity is not the bottleneck.**
  - The 2× wide dense FFN reaches val top-1 0.8193, against B1's 0.8194.
  - On test it is slightly below B1 (`results/B1w2_s0.json`).
- **Reading.** The misses are set by what the draft sees, not by its parameters. Every draft sees the same teacher last-layer feature and token, so their errors are correlated. Diversity in parameters (MoE experts, seeds, fine-tunes) cannot decorrelate them.
- **Revised prior for E2.**
  - UP and D1w will be about equal to D1.
  - BTX (specialists trained on different data) is the only arm with a plausible small gain.
  - E2 still runs as pre-registered, because it is cheap and the data is cached.

### Proposed E3: diversity of information, not parameters

Drafts would read different teacher layers (low, mid and high, as EAGLE-3 does), so each draft misses for a different reason.

- **Gate:** an E0-style complementarity check across views. Union@2 must beat the best top-2 by at least 1 point.
- **Only if the gate passes:** build a mixture or MoE over views.
- **Cost:**
  - caching hidden states at 3 layers;
  - training fc + attention + FFN per view, not just the FFN, about 10–20 minutes each.

### E2 result (2026-10-23): not supported

Full tables are in `results/e2_report.txt`; the figure is `results/fig_e2.png`.

- **Pooled MoE routes vs the deep ensemble, at 3× compute:** UPset(b) − DE at N=2 is −0.02 / +0.00 / +0.13 (GSM / Spider / MBPP). Nothing reaches +1.
  - The UP and UPset wins over D1w on MBPP are an artefact: D1w is itself 1.1 points worse than D1 there.
- **At 1× compute:** every MoE readout is at most D1. D1set is about equal to D1.
- **Specialization does not emerge in sparse upcycling.** Router–domain MI is 0.014 bits for UP and 0.039 for UPset.
  - The BTX router does specialize on seen domains (MI 0.6 bits), but it never routes to the generalist B0.
- **Key finding:** every arm fine-tuned on GSM + Spider loses 2–3 points of top-1 on unseen MBPP (B0 82.6 → D1 79.5).
  - BTX with oracle routing gets the best of both: specialists on seen domains, the untouched generalist on unseen ones.

| | GSM @2 | Spider @2 | MBPP @2 |
|---|---|---|---|
| BTX, oracle routing | 91.2 | 94.0 | 91.6 |
| D1 | 91.5 | 94.3 | 90.2 |
| B0 | 89.3 | 91.1 | 91.6 |

  - So specialization pays when experts are trained on different data. What's missing is knowing when *not* to use a specialist.
- **Next (E5):** a generalist plus specialists found without labels from broad data, routed per request by the loss on the first verified tokens, so that unseen tasks fall back to the generalist. Tested on the held-out EAGLE suite.
