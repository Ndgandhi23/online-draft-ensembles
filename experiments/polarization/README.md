# Is selector polarization specific to Ens-EAGLE, or common in multi-draft speculative decoding?

Ens-EAGLE serves one head: with the paper's settings (B.10), one head leads 99 of 100 rounds and its Hedge weight is 0.999 by round 2. With the upstream settings, more than 99% of the weight sits on one head in 95 of 100 rounds, and that head is the best one in only 42 of 99 (`notes/WHAT-WE-LEARNED.md`, `../homogenization/summary.md`). This experiment asks how often that happens with other draft pools and other selectors, and whether it costs speed when it does.

## Polarization isn't always a failure

A good selector should settle on one draft when that draft is always best. That is what regret minimization is designed to do. So every run reports two things:

- **Polarization:** how much of the selection goes to one draft.
- **Headroom:** how much acceptance an oracle that picks the best draft per request (or per token) gains over the best single draft.

| | Small headroom | Large headroom |
|---|---|---|
| **Polarized** | Benign: there was nothing else worth picking (Ens-EAGLE B.10) | **Harmful:** the selector throws away drafts that would have helped |
| **Not polarized** | Lead changes on noise (Ens-EAGLE upstream) | Selection is working |

"Frequent" means many cells of the grid below land in *harmful*, not just *polarized*.

## Design

### 1. Draft pools (the source of diversity)

| Pool | Drafts | Diversity from | Training cost | Matches |
|---|---|---|---|---|
| P1 lr-only | 3 EAGLE heads, lr 3e-5/6e-5/1.2e-4 | Learning rate | Already have (Ens-EAGLE logs) | Ens-EAGLE |
| P2 order-only | 5 EAGLE heads, same lr | Data order | Already have (v2 logs) | Independent ensembles |
| P3 specialists | 3 EAGLE heads fine-tuned from `gsm_shift` on GSM8K / Spider / ShareGPT | Domain data | 3 short fine-tunes | MetaSD, TAPS, OSD, CoSine |
| P4 heterogeneous | EAGLE head, a small LM (vicuna-68m), prompt lookup (n-gram) | Architecture | None (off the shelf) | BanditSpec, Not-a-Bandit, Context-Aware Assistant Selection |
| P5 jointly trained | The `mcl` set from `../joint-coverage/` | Training objective | Already have | Ours |

All pools use Vicuna-7B-v1.3 as the target.

### 2. Selectors (replayed offline, so they cost nothing)

- Ens-EAGLE's Hedge (ε = 10 on cumulative training loss)
- Textbook Hedge on 1 − acceptance
- AdaHedge
- EXP3 (bandit feedback: only the served draft's reward is seen)
- UCB1
- Thompson sampling
- Full-information per-request choice, Not-a-Bandit style
- Oracle per round, per request and per token

### 3. Workloads

- **Stationary:** GSM8K
- **Shift:** GSM8K → Spider at round 50
- **Mixed:** GSM8K, Spider and MT-Bench prompts interleaved at random. Specialist pools should need to switch here.

## The trick that makes the grid cheap

With greedy decoding, a draft's acceptance at a step depends only on the target's greedy text, not on which draft was served before. So:

1. Generate the target's greedy text once per workload.
2. For each draft, draft k = 5 tokens autoregressively from every prefix, teacher-forced. EAGLE also needs the target's hidden states, which this pass collects. Record `A[draft, request, position]` = accepted length.
3. Replay every selector on `A`.

This needs one GPU pass per pool and workload. Every selector and granularity is then a CPU replay. For online pools (P1, P2), the per-round, per-position scores already exist. They measure next-token top-1 accuracy rather than accepted length, so stage 0 uses them as a proxy.

## Metrics

**Polarization:**
- 1 − max weight
- Selection entropy
- Share of rounds with more than 99% of the weight on one draft
- Number of lead changes

**Correctness:**
- Share of rounds where the served draft was the best draft
- Regret against the best fixed draft

**Headroom:** acceptance of the oracle per request and per token, minus the best single draft's acceptance.

**Outcome:** accepted tokens per step for the served draft, compared with the best single draft.

## Stages

0. **Free.** Replay all selectors on the existing logs: P1 (Ens-EAGLE B.10 and upstream) and P2 (v2). This extends the three-selector replay already in `notes/WHAT-WE-LEARNED.md`.
1. **No training.** Run P4 on the three workloads. This is the closest match to how the published selection papers use drafts.
2. **Three fine-tunes.** Run P3 on the mixed workload. If the problem is general, this is where harmful polarization should show up: the specialists really differ, while a selector like Ens-EAGLE's locks on within two rounds.
3. Run P5 for comparison.

## Predictions (each falsifiable)

- Pools whose drafts are ordered or interchangeable (P1, P2) polarize under every selector, and harmlessly, because headroom is small. If so, polarization is a property of the pool.
- Ens-EAGLE's Hedge polarizes on every pool, including P3 and P4 on the mixed workload, while UCB, EXP3 and AdaHedge don't. If so, it is a property of the selector: cumulative loss plus a large ε.
- Request-level selectors leave per-token headroom unused on every pool. Combining drafts in one tree is the only way to capture it.

## Prior-art status

| Piece | Status | Closest work |
|---|---|---|
| A bandit settling on its best arm | **Explored:** expected bandit behavior, not a finding | Standard regret theory |
| Hedge saturating on one expert | **Explored:** the known fix is AdaHedge / FlipFlop | de Rooij et al., JMLR 2014 |
| Collapse onto one expert among jointly trained heads | **Explored** for one paper | Tensor-decomposition MTP (2410.17765), which adds a load-balancing loss |
| Measuring how often draft selectors polarize, and whether it costs speed | Open per `prior-art/`. None of the selection papers test whether selection helps when one draft dominates | BanditSpec, MetaSD, Not-a-Bandit (and their citing papers) |
| Polarization vs. headroom, across pools and selectors | Not found | |

**To do before stage 1:** read the full text of MetaSD, BanditSpec and Not-a-Bandit for any reported arm-selection frequencies. If they report them, cite them as evidence instead of rerunning.
