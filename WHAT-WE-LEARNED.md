# What we learned so far

Everything established between 2026-09-23 and 2026-09-24 about online draft ensembles, prior work, and the paper direction. Numbers marked "measured" come from our own runs. Everything else comes from papers we read, with the level of checking stated.

## Background in one paragraph

In speculative decoding, a small draft model guesses the next few tokens and a large target model checks them all in one pass, keeping the ones it agrees with. With a draft tree, several candidate tokens are checked at once, and a position counts as accepted if any candidate matches the target. The more guesses the target accepts, the faster generation runs. For a single draft, acceptance at a token equals 1 − TV(p, q), where p is the target's distribution, q is the draft's, and TV is total variation distance.

## 1. The Ens-EAGLE reproduction

Ens-EAGLE comes from OnlineSPEC ("When Drafts Evolve", arXiv 2603.12617, ICML 2026). It keeps three EAGLE draft heads that train online on the target's verification feedback, each with its own learning rate. Every round, Hedge weights each head by its cumulative training loss, the heads' parameters are averaged with those weights, and the single averaged head is served. It is the only published online ensemble of trained drafts.

### Setup

| Item | Value |
|---|---|
| Target | Vicuna-7B-v1.3 |
| Drafts | 3 EAGLE heads, same warm-up checkpoint |
| Streams | GSM8K (100 rounds); GSM8K then Spider, switching at round 50 |
| Round | 40 prompts |
| Code | Upstream's `pipeline_ens.py` algorithm, with our per-head measurement added |

### Run 1: the paper's Appendix B.10 settings (measured, complete)

Learning rates 3e-5, 6e-5, 1.2e-4; 5 epochs per round; Hedge ε = 10.

| Finding | Value |
|---|---|
| Rounds led by the highest-learning-rate head (head 3) | 99 of 100, both streams |
| Hedge weight on head 3 | 0.946 at round 1, 0.999 at round 2, never recovers |
| Served (merged) head | Identical to head 3 from round 2 on |
| Perfect per-position routing vs head 3 alone, round 99 GSM8K | 0.546 vs 0.517 (about +6%; 4–9% across rounds) |
| Positions where head 3 fails and another head succeeds | 1.3–3.8% |
| Acceptance at the domain switch | 0.471 → 0.011, all three heads at once |

The ensemble collapsed to one draft. The other two heads cost training compute and contributed nothing.

### Why it collapsed: configuration, not a bug

Our code matches upstream's `pipeline_ens.py`: same training command, same weight-averaging merge, same Hedge on cumulative loss. The differences are configuration.

| Setting | Our run (paper B.10) | Upstream's own script for Vicuna + GSM8K |
|---|---|---|
| Learning rates | 3e-5, 6e-5, 1.2e-4 | 5e-4, 1e-3, 1e-1 (single-draft best: 1e-2) |
| Epochs per round | 5 | 1 |
| Pipeline | `pipeline_ens.py` | `pipeline_hedge.py`, which re-copies every head from the merged head each round |
| Meta-learner | ε = 10 on cumulative loss | softmax at temperature 1.2 on last round's loss |

Two more causes sit in the code:

- **Warm-up restarts every round.** Upstream's `train.py` ramps the learning rate over 2000 steps and restarts that ramp each round, but a round is only about 10–50 steps. Heads reach roughly 0.5–2.5% of their nominal rate.
- **Hedge saturates.** Cumulative loss grows without bound (about 1.7 nats per round). With ε = 10, the weights go all-or-nothing within two rounds.

### Run 2: upstream's own settings (measured; switch run complete, GSM8K run in progress)

Learning rates 5e-4, 1e-3, 1e-1; 1 epoch per round; ε = 10; on Amarel. The switch run finished all 100 rounds. The GSM8K run was at round 38 when last checked, running on a slower GPU.

| Finding | B.10 switch | Upstream-settings switch |
|---|---|---|
| Rounds each head was most accurate (1 / 2 / 3) | 0 / 0 / 99 | 1 / 39 / 59 |
| Changes of leader | none | 34 |
| Rounds with more than 99% of the weight on one head | nearly all | 95 of 100 (head 2 after the first few rounds) |
| Rounds where the served head was the best head | nearly all | 42 of 99 |
| Positions where heads pick different top tokens | about 20–40% | about 65–95% |
| Served head's top-1 agreement with target, rounds 50–99 | 0.40 | 0.29 |
| Accepted tokens per step, rounds 1–49 / 50–99 | 1.57 / 1.55 | 1.46 / 1.41 |
| Accepted tokens per step, round 99 | 1.68 | 1.55 |

The GSM8K run at round 38 shows the same pattern: heads 2 and 3 split the lead (20 and 17 rounds), with 15 changes of leader, and more than 99% of the weight on one head in 33 rounds.

What it shows:

- **The lead now changes hands.** B.10's fixed leader was a settings artifact.
- **The highest-rate head (1e-1) is unstable, not better.** It is the most accurate head in most rounds, but it has occasional loss spikes (20.4 at round 20, 18.7 at round 99) and accuracy crashes (0.043 at round 21).
- **Hedge locked onto the wrong head.** Head 3's spikes pile up in its cumulative loss, so Hedge stays on head 2 for the rest of the run, even while head 3 is more accurate. Right after the switch (round 51), head 3 was at 0.29 while the served head was at 0.106.
- **Training loss and accuracy disagree.** Head 3 has the lower training loss in only 19 of rounds 21–99, but the higher accuracy in 59 rounds overall. Hedge weights by a loss that doesn't track what matters for speed.
- **Weight averaging helped only while the weights were mixed.** At round 2 the merged head (0.264) beat every individual head (best 0.228), and again at round 4.
- **Overall it is slower than B.10.** Higher learning rates made the heads different, not better.
- **Caveat:** the two runs share their first 50 rounds of data but diverge from round 1. The likely cause is different GPUs amplified by the high learning rate.

### Is Ens-EAGLE's Hedge actually Hedge?

Our code matches the paper and upstream's code exactly: p ∝ exp(−ε · Σ past fₛ(wₛ)), with fₛ "the training loss of iteration s" and ε = 10 (paper Appendix B.10). But that is not textbook Hedge (Freund & Schapire).

| | Textbook Hedge | Ens-EAGLE (paper and code) |
|---|---|---|
| Loss | Each expert's loss on this round's data, before it learns from it | `total_loss` logged while training on that chunk; with 5 epochs, the last epoch's loss after 4 passes over the same data |
| Scale | Bounded in [0, 1], with ε ≈ √(8 ln N / T), about 0.3 for 3 experts over 100 rounds | A sum over about 10 batches, roughly 11–20 per round, unbounded, with ε = 10 |
| What it measures | The quantity that matters (here, acceptance) | A training surrogate: feature regression plus 0.1 × token cross-entropy |
| How experts are combined | Guarantees for averaging decisions assume convex losses | Averages neural heads' parameters, which are not convex |

ε = 10 times a loss gap of about 0.5 multiplies the weights by e⁻⁵ in one round, which is why every run goes all-or-nothing by round 2.

### Does a correct Hedge rescue it? (replayed on saved logs)

In this pipeline the heads train independently of the weights; Hedge only decides what is served. We logged each head's accuracy on each chunk before it trained on that chunk, so a correct Hedge can be replayed exactly: loss = 1 − accuracy, in [0, 1].

Top-1 agreement with the target served each round, averaged (rounds 1–49 / 50–99):

| Selection rule | B.10 GSM8K | B.10 switch | Upstream switch |
|---|---|---|---|
| Paper's Hedge (what was served) | 0.400 / 0.502 | 0.400 / 0.402 | 0.286 / 0.290 |
| Textbook Hedge (ε = 0.30) | 0.362 / 0.481 | 0.362 / 0.380 | 0.274 / 0.283 |
| Correct loss, ε = 2 | 0.389 / 0.502 | 0.389 / 0.402 | 0.279 / 0.294 |
| Correct loss, ε = 10 | 0.398 / 0.502 | 0.398 / 0.402 | 0.282 / 0.297 |
| Correct loss, ε = 10, only the last 5 rounds counted | 0.394 / 0.498 | 0.394 / 0.398 | 0.292 / 0.297 |
| Follow the leader | 0.400 / 0.502 | 0.400 / 0.402 | 0.286 / 0.297 |
| Best head each round (oracle ceiling) | 0.400 / 0.502 | 0.400 / 0.402 | 0.307 / 0.321 |

- **B.10:** the paper's Hedge served the best possible head every round. Head 3 was always best, so snapping to it instantly was right. Textbook Hedge would have done worse by hedging toward weaker heads.
- **Upstream settings:** the best correct variant gains at most about 0.006–0.007. The oracle is 0.02–0.03 higher, but no rule based on past rounds can reach it, because the lead flips unpredictably.
- **The selector is not the bottleneck; the heads are.** Either one head always wins (nothing to select) or the lead flips at random (nothing to learn).
- **Caveats:** the replay scores selection as the expected accuracy of a head drawn with the Hedge weights, while the paper serves a parameter-averaged head, which can differ. Accuracy here is top-1 agreement on the served text, not accepted tokens per step.

### Conclusion from both runs

Diversity that comes only from learning rate is either ordered (too low) or unstable (too high). Either way Hedge collapses to one head. Correcting Hedge doesn't fix this, because selecting among these heads has almost nothing to gain. Diversity has to be built into the training objective, and every draft should contribute to the tree instead of one being picked.

## 2. Prior work

Two literature sweeps, each across Semantic Scholar, OpenAlex, arXiv and the web (including OpenReview, ACL Anthology, GitHub and engineering blogs): over 500 queries in total, forward-citation checks, and dozens of full-text reads of method sections.

### The direct precedent: SpecInfer

SpecInfer (arXiv 2305.09781, 2023; ASPLOS 2024) trains small drafts one after another. Each new draft trains only on the prompts the earlier drafts got wrong, and all candidates are merged into one tree. Checked in the full text (v1, section 3.1).

| Aspect | SpecInfer |
|---|---|
| Unit | Whole prompts, dropped or kept |
| Training | One draft after another, hard filtering |
| Drafts | Standalone small LMs (OPT-125M, LLaMA-160M) |
| Result | 26.4% and 24.8% more verified tokens per step than one untuned pre-trained draft |
| Premise | "the alignment between the SSM and LLM is inherently bounded by the model capacity gap" |

Its boost-tuning is prompt-level specialization. None of its 459 citing papers extends it.

### What the rest of the field does with several drafts

| Category | What it does | Examples |
|---|---|---|
| Build a set by training | Almost always different data per draft | TAPS, MetaSD, Minions, OSD, TaskSpec, multilingual drafters |
| Select among drafts | Bandits and routers; no draft training | BanditSpec, MetaSD, Not-a-Bandit |
| Combine at inference | Merged trees, voting, routing over fixed drafts | TreeGraft, TABED, WhiFlash, D²SD |
| Several heads in one draft | Every loss read is per-head | Medusa, Hydra, Jakiro, Gumiho |
| Verification theory | Verify several drafts exactly; no training | SpecTr, SpecHub, Towards Optimal MDSD |
| Cascades | Chains of drafts of different sizes | Cascade Speculative Drafting, PyramidSD |
| One draft, set-level objective | Train one draft over its own candidates | GTO (closest), VSD, HASS (coverage loss as an ablation only; no clear gain) |

### Close calls checked in full text

| Paper | Why it isn't the idea |
|---|---|
| D²SD (2606.04446) | A second drafter aims at the first one's likely rejection points, but only at inference. Its training uses random prefix lengths, not the first drafter's failures. |
| OSD (2310.07177) | One online draft per topic or language, whole queries routed to one draft |
| Tensor-decomposition MTP (2410.17765) | Several heads trained jointly with a mixture loss. Reports "one expert ... dominates the others" and adds a load-balancing loss. |
| HASS (2408.15766) | Tried a top-k coverage loss on one draft as an ablation; it did not beat HASS's own loss |

### Outside speculative decoding (method lineage to cite)

| Work | Relevance |
|---|---|
| Boosting, negative correlation learning, D-BAT | Diversity terms for ensembles: the general recipe |
| Multiple choice learning (2012, 2016), LoRA-MCL (2507.10419), CONDOR (2609.06324) | Winner-take-all training, including for language models, but not as drafts |
| EnsemW2S (2505.21959) | Token-level boosting of small LMs |
| "Joint Training of Deep Ensembles Fails Due to Learner Collusion" (2301.11323) | Risk: jointly trained members can collude, each individually worse |
| AdaHedge / FlipFlop (JMLR 2014) | Standard fix for a Hedge that saturates on one expert |

### Also ruled out earlier: training losses built around acceptance

At least five 2026 papers already weight draft training by position in the block or by acceptance length (VAT, Acceptance-Aware Training, D-PACE, Spec-AUF, LK Losses). That direction is taken.

## 3. The idea: Rashomon drafts

### Principle

A draft tree accepts a position if any candidate matches, so drafts should be trained jointly for coverage, not independently.

### Loss

For each draft k:

lossₖ = KL(p ‖ qₖ) + λ · coverage

| Term | Meaning |
|---|---|
| KL(p ‖ qₖ) | Standard distillation toward the target. Keeps every draft individually good at everything. |
| coverage = −log(1 − Πₖ(1 − qₖ(y\*))) | y\* is the target's token. (1 − qₖ(y\*)) is the chance draft k misses it. The product is the chance all drafts miss. Minimizing the loss lowers that shared miss chance. |
| λ | Trade-off between each draft's own accuracy and the set's coverage |

Where the target is confident, the KL term dominates and all drafts agree. Where the target is uncertain, the coverage term spreads the drafts' guesses across the plausible tokens.

The gradient of the coverage term for draft k is scaled by Πⱼ≠ₖ(1 − qⱼ(y\*)), how badly the others miss that token. It acts as automatic, token-level, soft boosting without sequential stages.

### Use

| Setting | How |
|---|---|
| Inference | All drafts contribute candidates to one shared tree, at a fixed tree size |
| Offline | Train the set jointly on target-generated text |
| Online | Every draft keeps training on every verified token. The labels are free, because the target's output is the verified text. |
| Cost | One shared trunk with K small heads, so training costs little more than one draft |

### Why not winner-take-all

Winner-take-all (train only the draft that best predicted each token) is cheaper online, but it produces specialists. Each draft becomes good at a slice of tokens and worse elsewhere, and one draft can win everything and starve the rest. The owner chose against specialization. Rashomon drafts keep every draft a good all-rounder.

### Relation to SpecInfer

Both start from the same premise: one draft can't close the capacity gap. SpecInfer answers with prompt-level specialists trained one after another. Rashomon drafts answer with jointly trained all-rounders that differ only where the target is uncertain. The claim is a better way to build the set, not a new concept.

## 4. Theory to develop

- **One draft has a ceiling.** Acceptance ≤ 1 − δ, where δ is the smallest TV the draft's capacity allows.
- **A set can beat it.** With a shared tree, a position is accepted if any candidate matches, so K drafts that miss in different places can exceed any single draft's acceptance.
- **The capacity gap is the diversity budget.** If every draft is within δ of the target in TV, any two drafts are at most 2δ apart (triangle inequality). Weak drafts have room to differ usefully; near-perfect drafts don't.
- **Testable prediction:** the set's gain over one draft should shrink as drafts improve. Plot coverage gain against each draft's own acceptance across draft sizes or training checkpoints.

## 5. Risks

| Risk | How it would show | Mitigation |
|---|---|---|
| Drafts fail on the same tokens because they are small | Coverage-trained set's routing ceiling no better than independent drafts | First experiment tests this directly |
| Little room under greedy decoding | Target is confident on most tokens | Measure on tasks with more uncertainty; report per-task |
| Collusion | Set looks good, each draft individually weak | KL term; report each draft's own acceptance |
| Bigger trees cost time | Acceptance up, tokens per second flat | Compare at equal tree size; report several batch sizes |
| One bigger draft beats K small ones | Equal-compute baseline wins | Must be a baseline; if it wins, no full paper |
| Seen as "SpecInfer with a smoother loss" | Reviewer framing | Head-to-head against SpecInfer-style boosting on the same drafts |

## 6. Is it a paper

The loss alone is too small; a reviewer would call it an application. With the rest of the package it is a real contribution:

- the principle (train the set for the verifier);
- the capacity-gap framing and its testable prediction;
- the diagnosis of why the published online ensemble collapses;
- results offline and online;
- fair baselines at equal compute and tree size.

| Outcome | Likely venue |
|---|---|
| Offline only, one model, about +5% | Workshop |
| Offline and online, two models, about +10%, clear equal-compute win | ACL/EMNLP Findings or a systems-leaning main track |
| All of that plus the capacity-gap prediction confirmed at modern scale | Credible main-track ICLR/NeurIPS/ICML submission |

Published multi-draft work reports roughly +5% to +15% average over one draft (TABED, TreeGraft), with larger gains on some task categories (WhiFlash).

### Define success before running

- ≥10% more tokens per second than an EAGLE-3-style single draft at equal tree size and training compute
- Beats SpecInfer-style boosting and independently trained drafts
- Each draft's own acceptance stays within a few points of a normally trained draft
- Online, the drafts don't collapse into copies

## 7. Next steps

1. **Offline test (about two weeks):** 3 EAGLE heads on GSM8K, trained independently, with SpecInfer-style filtering, and with KL + coverage. Compare the share of tokens covered by at least one draft, shared-tree acceptance at equal size, and tokens per second against one strong draft.
2. **If it clears the bar:** a capacity sweep for the δ prediction, then the online version on the GSM8K → Spider stream against Ens-EAGLE.
3. **Before writing:** full reads of SpecInfer, D²SD, TAPS, GTO and HASS, and a re-run of the search.

## 8. Infrastructure notes

| Item | Status |
|---|---|
| TraceAI | Unusable. GPUs 0–3 dead, and CUDA won't start on the whole node. Needs an admin reset. |
| Amarel | Working. Runs launched with `infra/run_rashomon_amarel.slurm` and `GRID=upstream`. One node (gpuk007) had an uncorrectable ECC error and is excluded. |
| Access | Both clusters need password SSH. Open `ssh -MNf ndg53@iLab3.cs.rutgers.edu`, then `ssh -MNf amarel`. |
| Disk | TraceAI `/common/users` quota ~100GB (65GB used). Each 100-round run peaks near 21GB. |
