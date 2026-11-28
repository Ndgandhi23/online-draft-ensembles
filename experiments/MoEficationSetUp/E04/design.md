# Experiment 4: online, self-specializing draft adapters (and a confidence-aware combiner)

Pre-registered 2026-10-23, before any E4 result.

## The intuition, from experiments 1–3

| Finding | Source |
|---|---|
| Drafts that differ only in parameters (seeds, MoE experts, fine-tunes) miss the same tokens | E0, E3 seeds, exp1 |
| Drafts that read different information do miss different tokens, but each is weaker, so pooling loses | E3 views |
| FFN capacity does not help | E1 |
| **In-domain data is the largest lever:** full-head fine-tuning gives Spider top-1 81.9 → 87.7, but unseen MBPP drops 82.6 → 81.5 (forgetting) | E3 side result; B1 on Spider |
| Choosing the right draft per position would be worth 1–2 points, but round-robin pooling wastes it | E0, E3 |

So drafts that are both **competent and different** come from training on **different data**. At serving time, the target verifies every drafted token, which is free supervision on the live distribution. The proposal:

> Keep the EAGLE head frozen. Keep a small bank of K LoRA adapters. Train them online from verification feedback with **competitive updates**: only the adapter that is currently best on a request gets updated. Route each request to the adapter with the best recent acceptance, and spawn a new adapter when none fits. The adapters then specialize to domains automatically (the MoE-specialization intuition, applied over time instead of across candidates). Each one serves at about 1× draft compute (LoRA adds about 0.3% FLOPs), so in-domain gains come without the forgetting a single online-tuned draft suffers.

## Prior-art positioning (from `prior-art/`)

| Prior work | How it differs from E4 |
|---|---|
| **OSD** (2310.07177) | Online distillation, plus a multi-draft variant whose topics are assigned from outside |
| **OnlineSPEC Ens-EAGLE** (2603.12617) | Every head gets every update; heads differ only by learning rate; heads are averaged into one |
| **TaskSpec** (2505.08600) | Offline clusters plus a classifier |

The prior-art notes list "online update of only the winning draft" as not done. E4's claim is **unsupervised online specialization through competitive updates, compared at equal draft compute against OSD-style online baselines with and without replay**.

## E4: protocol (cached FFN-only features, prequential)

**Stream.** Prompts are drawn from held-out sets in domain segments: GSM (gsm_test 0–149) → Spider (spider 0–149) → MBPP (mbpp 0–149) → GSM (gsm_test 150–299) → Spider (spider 150–299) → MBPP (mbpp 150–299). That is 900 prompts. The return segments measure forgetting. A second stream order (Spider → MBPP → GSM → …) is the robustness check.

**Prequential (test-then-train).** Each prompt is first scored with the current weights, then used for training. Only verified (teacher) tokens of that prompt are used. No test token is ever seen before it is scored.

**Base.** The frozen public EAGLE head FFN (B0). Adapters are LoRA rank 16 on `W_gate`, `W_up` and `W_down`, initialised to zero (so they start exactly at B0). Each update is one Adam step on the prompt's positions, with the T1 loss.

**Hyperparameters** (lr, steps per prompt, replay size, routing window, spawn threshold) are tuned on a **dev stream** built from the val splits (last 100 prompts of train and spider_train) plus mbpp 300–399. They are never tuned on the test stream.

### Arms

| Arm | Description | Serving compute | Params |
|---|---|---|---|
| B0 | Frozen EAGLE (the paper's setting) | 1× | 1× |
| OSD-1 | One adapter, updated on every prompt | 1× | +LoRA |
| OSD-1+R | OSD-1 plus a replay buffer (uniform reservoir of 2000 past positions, mixed 1:1 into each step) | 1× | +LoRA |
| OSD-full | The full FFN updated online, no adapter | 1× | 1× |
| MIX-K (ours) | K ≤ 4 adapters plus the base. A request is routed by the lowest loss on its first m = 8 positions. Those m positions are counted under the previously used adapter. Only the routed adapter is updated. A new adapter is spawned when the best loss exceeds the base's loss minus a margin and slots remain. | 1× | +K·LoRA |
| ORACLE-D | One adapter per true domain, routed by the label | 1× | +3·LoRA |
| V_final-offline (reference) | Domain-matched offline training (from E3, different cache) | 1× | 1× |

V_final-offline is reported for scale only, not compared statistically.

### Metrics

- **Prequential coverage@1 and @2**, an acceptance proxy, over the whole stream and per segment.
- **Forgetting:** coverage on the return segments, compared with the first visit.
- **Recovery:** the number of prompts after each switch until a rolling coverage@1 reaches 95% of the segment's final level.
- **Specialization:** mutual information between domain and adapter, in bits, plus the contingency table.
- **Online training cost:** backward FLOPs per verified token, reported separately from serving cost.

### Hypotheses and rules

Each is tested with a paired bootstrap over prompts, 95% CI.

| Hypothesis | Rule |
|---|---|
| **H1** online adaptation helps at this scale | OSD-1 beats B0 by ≥ 1.5 points of coverage@1 over the stream |
| **H2** self-specialization reduces forgetting | MIX-K beats OSD-1+R by ≥ 1 point of coverage@1 on the return segments, and is no more than 0.5 points worse elsewhere |
| **H3** specialization emerges | Domain–adapter MI ≥ 0.5 bits (the maximum is log2 3 ≈ 1.58) |
| **H4** routing is near oracle | MIX-K is within 0.5 points of ORACLE-D |

If H1 fails, online adaptation does not help at this scale, and H2–H4 are moot.

**Stated prior:** H1 passes, by about +2–4 points (B1's FFN-only tuning gave GSM +2.8). H3 passes. H2 is the uncertain one: replay is a strong baseline.

## E4a: confidence-aware combiner on saved E3 outputs (CPU, side test)

Using the E3 top-64 ids and probabilities (views and seeds), learn a per-token scorer on val. The features are each draft's probability for the token, its rank in each draft, and each draft's entropy, combined by logistic regression. The scorer is trained to predict "token = teacher token". Take the top-N tokens by score.

On test, compare the scorer against round-robin pooling, the B3 average, V_final top-N and the oracle selector.

**Rule:** the combiner recovers at least 30% of the gap between V_final and the oracle selector at N = 2 on at least 2 of 3 test sets.

It is a side result. It costs K× draft compute, so it is reported against V_fused at 1×.

## E4a result (2026-10-23): FAIL

- **Rule:** the combiner must recover ≥ 30% of the V_final → oracle gap at N=2 on 2 of the 3 test sets. It reaches that on none, for either draft set.
- **Gap recovered at N=2** (GSM / Spider / MBPP):

| Draft set | GSM | Spider | MBPP |
|---|---|---|---|
| views | 9% | 1% | −16% |
| seeds | 17% | 5% | 11% |

- **Views:** the scorer learns "trust V_final". It lands within about 0.2 points of V_fused while costing 3× the compute, and it hurts MBPP: weights fitted on GSM/Spider val do not transfer to it.
- **Seeds:** the scorer reduces to plain averaging (B3).
- **Reading:** post-hoc combination of fixed drafts can't capture the headroom an oracle selector has. That headroom is mostly selection noise. Specialization has to come from training and data, which is the premise of the main E4 experiment.

Details: `results/e4a_report.md`.

## Planned generalization phase (added 2026-10-23, before E4 results)

GSM8K, Spider and MBPP are narrow, cleanly separated domains. Whichever approach turns out competitive (E4's MIX-K, or an E2 arm) is re-tested on broad data before any claim is made:

- **Caching:** cache teacher responses for EAGLE's evaluation suite: MT-Bench (80 multi-turn questions), HumanEval, Alpaca, CNN/DailyMail and Natural Questions, plus GSM8K. Each set is subsampled to roughly 100–300 prompts.
- **Stream data:** ShareGPT-style chat is the broad source for training and streaming. It is B0's own training distribution, so this is a fair home-turf test for EAGLE.
- **Measures:**
  - gain over B0 on domains seen in the stream vs domains never seen;
  - forgetting;
  - whether specialization still emerges (domain–adapter MI) when there are many fuzzy domains instead of 3 clean ones.
- **Pass bar:** the approach must keep a gain of at least 1 point over B0 on the broad stream, and lose no more than 0.5 points on unseen sets.
- **Clarification (2026-10-23):** both the fine-tuning data and the test data were narrow. Any approach that looks competitive must be **trained or streamed on broad data (ShareGPT)** and compared with B0 on held-out broad sets. Gains from narrow fine-tuning that is then tested on the same narrow domains count only as mechanism evidence, not as a result. The broad cache is being built now (`cache/sharegpt*.pt` plus the EAGLE eval suite).

## E4 result (2026-10-23)

These are narrow streams with FFN-only LoRA (rank 16), scored prequentially. Full tables are in `results/e4_report.md`; the figure is `results/fig_e4.png`.

| Hypothesis | Stream A | Stream B | Verdict |
|---|---|---|---|
| H1: OSD-1 − B0, coverage@1 | +1.16 [1.05, 1.27] | +1.21 [1.09, 1.32] | FAIL (real gain, but below the 1.5 bar) |
| H2: MIX-K − OSD-1+R, return segments | +0.29 | +0.17 | FAIL |
| H3: domain–adapter MI | 0.44 bits | 1.12 bits | split |
| H4: MIX-K vs ORACLE-D | within 0.1 | within 0.1 | PASS |

- **No forgetting at this scale.** Return segments score about the same as first visits for every online arm, so MIX-K's anti-forgetting advantage had nothing to correct. Replay was slightly worse than plain OSD-1. All online arms land within 0.3 points of each other.
- **Specialization partly emerges.** GSM gets its own adapter on both streams. Spider and MBPP share one adapter on stream A. The spawn rule is degenerate: all 4 slots fill early with near-copies. Routing costs about 26% extra FFN compute.
- **Reading.** One or two FFN-only LoRA steps per prompt move the draft too little to produce either big gains or forgetting. For comparison, offline full-head tuning on in-domain data gave +4 to +6 points (E3).
- **Next: E5, on broad data** (the user's concern that fine-tuning and test data are too narrow):
  - **E5a:** offline emergent specialization (adapters routed by clusters of hidden states, and an upcycled MoE) trained on ShareGPT and tested on the held-out EAGLE suite.
  - **E5b:** an online broad stream, with a fixed spawn rule and stronger adapters.
