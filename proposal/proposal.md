# Rashomon Drafts: Jointly Training Draft Ensembles for Speculative Decoding

Neil Gandhi, Daniel Kushnir · Project proposal, September 2026

## Research question

Does training $K$ draft heads *jointly*, to teach each head to catch the tokens the others miss, make speculative decoding faster than one strong draft or $K$ independently trained drafts, at equal tree size and training compute?

- **Positive answer:** the jointly trained set generates at least 10% more tokens per second than EAGLE, a leading single-draft method, and beats the two existing ways to build a set of drafts: training each draft separately, and SpecInfer's boosting, which trains each new draft on the prompts earlier drafts got wrong. Each draft stays within a few points of a normally trained draft's acceptance rate.
- **Negative answer:** the jointly trained drafts miss the large model's token as often as separately trained ones, or a single draft given the whole set's training compute is just as fast. We would then report which of the two holds: whether small drafts can't be pushed into making different mistakes, or whether they can but the extra coverage isn't worth its cost.

## Motivation and prior work

In speculative decoding, a small draft proposes tokens and a large target verifies them in one pass; with a draft tree, any matching candidate is accepted. Every multi-draft method trains its drafts separately, so their candidates overlap. No set can beat a perfect single draft's top-$K$ guesses, so a set must get closer to that ideal more cheaply than one larger draft.

- **OnlineSPEC** (ICML 2026) proposes Ens-EAGLE, the only online draft ensemble.
  - **Reproduced** on Vicuna-7B: one head was best in 99 of 100 rounds.
- **SpecInfer** (ASPLOS 2024) trains each new draft on the prompts earlier drafts got wrong, but only at prompt level.
- **D²SD** and **TAPS** (2026) diversify drafts at inference or through different data, not through training.

**What we add:** a training loss that looks at all drafts at once, and an equal-compute comparison.

## Data, compute, and method

**Method.** Each draft $k$ minimizes $\mathcal{L}_k = \mathrm{KL}(p\,\|\,q_k) + \lambda\,[-\log(1-\prod_j(1-q_j(y^*)))]$, where $p$ is the target distribution, $q_k$ is draft $k$'s distribution, and $y^*$ is the target's token. The KL term keeps every draft a good all-rounder. The coverage term lowers the chance that *all* drafts miss $y^*$; its gradient for draft $k$ scales with how badly the others miss, which acts as soft, token-level boosting. All drafts feed one shared tree. We use EAGLE heads on a shared trunk so training costs little more than one draft. Offline first; if it passes, online on a stream that switches domain.

**Other losses.** The loss above is our starting point. We will also try others that reward the set rather than each draft: coverage over each draft's top few guesses instead of its top one, training each draft on what the others leave uncovered, and reweighting each draft's loss toward tokens the others miss.

**Data.** Target-generated responses to ShareGPT and GSM8K train prompts; evaluation on GSM8K test, Spider dev, and MT-Bench.

**Models.** Vicuna-7B-v1.3 target with EAGLE-1 heads (EAGLE-3 / Qwen3-8B if time allows).

**Compute.** One online run takes about 10 A100-hours.

## Evaluation plan

- **Metrics:** wall-clock tokens/s (primary), mean accepted length per step, set coverage (share of positions where some draft proposes $y^*$), each draft's own acceptance, rejection overlap between drafts, training hours. Online: recovery time after the domain switch.
- **Baselines:**
  1. One EAGLE draft
  2. One draft trained with $K\times$ the steps (equal compute)
  3. $K$ independently trained drafts ($\lambda = 0$)
  4. SpecInfer-style prompt-level boost-tuning on the same heads
  5. Ens-EAGLE online, paper and upstream configs
- **Ablations:** $\lambda$ sweep; $K \in \{2, 3, 4\}$; coverage term without KL; shared trunk vs. separate drafts; draft capacity sweep.
- **Avoiding leakage:** test prompts share no questions with training data; all settings are tuned on a validation split and the test set is run once. Online, each round is scored before the drafts train on it.

## Risks and fallback

**Most likely failure:** small drafts miss the same tokens, so joint training adds little coverage. In our reproduction, another head caught the best head's misses on only 1.3–3.8% of positions.

**Fallback:** a negative result on when draft ensembles pay off: why Ens-EAGLE collapses to one draft, and how coverage changes as drafts get bigger. Most of this data already exists.

**Secondary risk:** GPU time. We limit runs to one target model and one seed until the main result is in.

## Plan and roles

| Week | Work |
|---|---|
| 1 (9/29) | Finish the $\lambda$ sweep: joint vs. independent 3-head sets; coverage vs. one head's top-3. **Go/no-go gate.** |
| 2–3 | Shared-tree decoding and tokens/s; equal-compute single draft and SpecInfer-style baselines |
| 4–5 | Other losses; ablations ($K$, no-KL, capacity sweep). If the gate failed: fallback analysis instead |
| 6–7 | Online version on GSM8K → Spider vs. Ens-EAGLE; second seed |
| 8 | Final test-set runs and figures |
| 9–10 | Buffer; report |

**Roles.**
- *Neil:* the theory: the joint loss, why it should spread drafts apart, and when it can beat a single draft; the shared-tree design; which baselines are fair.
- *Daniel:* data preparation, training runs, coverage and speed measurements, the Ens-EAGLE reproduction, the online experiments, figures.
- *Both:* analysis and writing.

**LLM use.** Claude Code for coding, debugging and cluster scripts. All results come from our own runs; we read every cited paper and review LLM-written code.
