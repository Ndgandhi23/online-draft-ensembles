# Online draft ensembles for speculative decoding

## Quick overview

Can a set of draft models, trained together so they cover the target's plausible tokens, speed up speculative decoding more than one strong draft given the same compute? The method has to win offline, where most drafts are trained today, but it is built for online, where drafts keep learning from live traffic.

The only published online ensemble is Ens-EAGLE, from OnlineSPEC ("When Drafts Evolve", arXiv 2603.12617, ICML 2026). Reproduced in its published configuration, it collapses to a single draft: one head leads every round, and the Hedge weights go all-or-nothing by round 2.

Online is where a jointly trained set should matter most. Every verification step labels the target's token for free, so every draft can keep learning. Every draft contributes to the shared tree instead of being averaged away, so there are no weights to collapse. And after a domain shift, a set kept diverse should still cover several plausible continuations while it adapts.

This repo builds the paper that fixes that. The target is at least a workshop paper, and a full conference paper if the set beats strong single-draft baselines at equal compute.

## Background

In speculative decoding, a small draft model guesses the next few tokens and a large target model checks them all in one pass, keeping the ones it agrees with. The more guesses it keeps, the faster generation runs.

With a draft tree, several candidates are checked at once, and a position counts as accepted if any candidate matches. Drafts trained the normal way all learn the same thing, so their candidates overlap and extra drafts add little.

## What we found in Ens-EAGLE

We reproduced Ens-EAGLE on Vicuna-7B with three EAGLE heads, on a GSM8K stream and a GSM8K-to-Spider stream that switches domain halfway.

| Setting | What happened |
|---|---|
| Paper's settings (low learning rates) | One head led 99 of 100 rounds. The other two cost training and added nothing. |
| Upstream code's settings (high learning rates) | The lead changed hands 34 times, but only because the fastest head was unstable. The ensemble got slower overall. |
| Domain switch | Acceptance fell from 0.471 to 0.011 for every head at once. |

Its Hedge weighting is not textbook Hedge: it uses a training loss logged while learning, unbounded, with a very large step size. But replaying a correct Hedge on the saved logs gains almost nothing. The problem is the heads, not the selector: learning rate alone makes them either ordered or erratic.

## The idea: Rashomon drafts

Train the drafts jointly with two goals. Each draft stays close to the target on everything, so none becomes a specialist. Together, the set is rewarded whenever at least one draft puts probability on the target's token.

Where the target is confident, the drafts agree. Where it is uncertain, they spread their guesses across the plausible tokens, so the shared tree covers more of what the target might say. The result is a set of drafts nearly tied on quality but different in behavior, built on purpose.

## Offline and online

Offline is the fair test. Train the set once, then compare it with one strong draft at the same tree size and training compute, with independently trained drafts, and with SpecInfer-style boosting. If it loses here, the online story doesn't matter.

Online is what it is built for. Every draft learns from every verified token, the set stays in the tree instead of being averaged into one, and the joint objective keeps the drafts from collapsing into copies after a shift. A shared trunk with small heads keeps training close to the cost of one draft.

## Why it could work

A small draft can't match the target exactly; the gap is set by its capacity. That gap is also the room for useful diversity: drafts that each sit within δ of the target can differ by at most 2δ.

This gives a testable prediction. The set's advantage over one draft should shrink as drafts get better, and online it should be largest right after a domain shift, when every draft is far from the target again.

## What's already been done

SpecInfer (2023) built a set of drafts on purpose, training each new draft on the prompts the earlier ones got wrong. Almost everything else combines drafts trained separately, picks one draft per request, or trains a single draft. The exception we found is tensor-decomposition multi-token prediction (arXiv 2410.17765), which trains several heads jointly with a mixture likelihood; it collapsed onto one head.

No paper found trains several drafts jointly so that together they cover the target's tokens, offline or online.

## Status

- Ens-EAGLE reproduction: done for the paper's settings; upstream-settings switch run done, GSM8K run in progress
- Literature: two full sweeps done; the idea's core part is open
- Next: an offline test with three EAGLE heads on GSM8K, trained independently, with SpecInfer-style boosting, and with the joint objective

## Where the existing evidence lives

- `prior-art/`: what has already been done with ensembles in speculative decoding, and the verdict on novelty
- `../student-multiplicity/onlinespec-rashomon-experiment/`: the Ens-EAGLE reproduction, per-round logs, and the patch that measures each head separately
- `../student-multiplicity/student-ensemble-empirical-study/writing/`: the earlier prior-art checks behind this direction
