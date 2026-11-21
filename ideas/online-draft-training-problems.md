# Idea: what goes wrong when draft models train online

Written 2026-10-23. A plain explanation of a possible paper, what we would do, and how much to trust the idea.

**Status: failed the prior-art check on 2026-10-23.** Forgetting, recovery after a shift, gradual drift and staleness are already measured, by OSD 2023 (its appendix, on the same GSM8K → Spider stream), OmniDraft 2025, ReSpec 2025 and Aurora 2026. OSD found no forgetting. Only churn and Ens-EAGLE's collapse remain unmeasured. The claim below that "no paper sets out to name them and measure them" is wrong.

## Background in plain words

### Speculative decoding

A big language model writes one token at a time, which is slow. Speculative decoding speeds this up with a small helper model called the **draft**.

1. The draft quickly guesses the next few tokens.
2. The big model, called the **target**, checks all the guesses in one pass.
3. Guesses that match what the target would have written are kept. At the first wrong guess, the target writes the right token and the process repeats.

The final text is always exactly what the target would have written alone. The draft only changes the speed. A good draft gets more guesses accepted, which means a bigger speedup.

The **acceptance rate** is the share of the draft's guesses that the target keeps. It is the main measure of how good a draft is.

### Online training

A draft is normally trained once, before use. But the text people ask for changes over time: one week math questions, the next week database queries. A draft trained on math gets worse on databases.

**Online training** keeps training the draft while it is in use, on the text the target is producing right now. The target's checks give free training labels: every rejected guess shows the draft what it should have said.

### Draft ensembles

Some systems keep several drafts at once instead of one. Ens-EAGLE (OnlineSPEC paper, ICML 2026) is the only published system that trains several drafts online. It keeps 3 drafts and gradually puts more weight on whichever one is doing best.

## The problem this paper would study

Online training sounds simple, but several things can go wrong. Papers mention some of them in passing, but no paper sets out to name them and measure them.

| Problem | What it means | Simple example |
|---|---|---|
| **Slow recovery** | After the text changes, the draft takes many rounds to become good again | Math switches to databases; for 20 rounds almost no guesses are accepted |
| **Forgetting** | Learning the new kind of text makes the draft worse on the old kind | After adapting to databases, the draft is bad at math again |
| **Churn** | An update breaks guesses that used to be right | The draft guessed a token correctly yesterday; after today's update it gets it wrong |
| **Ensemble collapse** | A set of drafts ends up acting like one draft | 3 drafts, but the system only ever uses one of them |

The first three pull against each other. A draft that changes fast recovers quickly but forgets and churns more. A draft that changes slowly forgets less but recovers late. This is called the **stability–plasticity tradeoff**, and it is well known in general machine learning, but nobody has measured it for drafts.

## What we already saw in our own runs

These come from our reproduction of Ens-EAGLE on Vicuna-7B with GSM8K math text that switches to Spider database text at round 50.

| Observation | Number |
|---|---|
| Acceptance right at the switch | Fell from 0.471 to 0.011, for all three drafts at once |
| Weight on one draft | 0.999 by round 2, never recovered |
| Rounds where the same draft was best | 99 of 100 |

So in the one published online ensemble, slow recovery and ensemble collapse both happen clearly.

## What the paper would do

### Step 1: define the problems as numbers

For each problem above, write down one clear measurement:
- **Recovery time:** rounds after a shift until acceptance returns to near its old level.
- **Forgetting:** acceptance on a fixed set of old-domain text, measured again after the draft adapts to the new domain.
- **Churn:** share of tokens the draft got right before an update and wrong after.
- **Collapse:** how evenly the work is spread across the drafts in a set.

### Step 2: measure them across several systems

Run the measurements on more than one online method, so the result is about online training in general and not about one paper's bug:
- Online Speculative Decoding (OSD, the original 2023 method, one small draft model)
- Ens-EAGLE (several drafts, the one we already reproduced)
- If time allows, one more recent method such as DVI or OmniDraft

Use at least two target models, so the result is not tied to Vicuna-7B.

### Step 3: use more than one kind of shift

- **Hard switch:** one domain, then a different one, as in our current runs.
- **Gradual drift:** the mix of text slowly changes over time.
- **RL training, if affordable:** while a model is trained with reinforcement learning, it changes a little every step, so its draft keeps going out of date. This is where online drafts matter most right now, and several 2025–2026 papers work on it.

### Step 4: test one fix

Show that the measurements point to something fixable. The candidate already designed is **verification-routed training**: with several drafts, the target's check shows which draft guessed right. That draft trains on the token, and tokens no draft got go to the least-used draft, which becomes the one that learns the new domain. The idea is that one draft adapts fast while the others keep the old knowledge.

The experiment comparing this against the other setups (`set`, `merge`, `single3x`, `routed`, `hedge`) has been submitted on the cluster; its results have not been pulled yet.

## Why it might be a good paper

- **The gap looks real.** Searches found papers that fix one problem, but none that measures all of them together.
- **We have a strong starting result.** The ICML 2026 online ensemble collapses to one draft.
- **Much of the work is done.** The pipeline, the reproduction and the measurement code already exist.
- **There is a growing audience.** Drafts that go out of date during RL training are an active topic.

## Why it might not be

- **The direct audience is small.** About 6–8 papers do online draft training. Only the original OSD paper is widely cited (136 citations).
- **Analysis papers are hard to sell.** Without a fix that works, reviewers may call it a list of observations. That usually means a workshop paper.
- **The collapse has ordinary causes.** Our notes trace Ens-EAGLE's collapse to its learning-rate settings, a warm-up that restarts every round, and a weighting rule (Hedge) that locks on too early. Standard fixes exist for these, so the collapse alone is not new.
- **One setup is not enough.** With only Vicuna-7B and one artificial switch, a reviewer can say the problems are specific to that setup.
- **RL experiments are expensive.** They are the most convincing setting and the most costly.

## Likely outcome

| What we deliver | Likely level |
|---|---|
| Ens-EAGLE only, one model, one switch | Workshop |
| Several methods, two models, two kinds of shift, named metrics | ACL/EMNLP Findings |
| All of that plus a fix that clearly beats the others | Stronger venue possible |

## How to check whether this is a good idea

The judgment above is mine and could be wrong. Ways to check it without needing to know the field deeply:

1. **Read three short sections.** The introductions of OSD (arXiv 2310.07177), OnlineSPEC (arXiv 2603.12617) and OmniDraft (arXiv 2507.02659). If any of them already measures forgetting or churn, the gap is smaller than stated here.
2. **Ask someone in the area.** Daniel, or Lesia, can say in a few minutes whether "measuring what goes wrong in online drafts" sounds useful to them.
3. **Pull the online-set results first.** If the problems don't show up clearly in our own runs, the paper has nothing to stand on. If they do, and routing helps, it is worth continuing.
