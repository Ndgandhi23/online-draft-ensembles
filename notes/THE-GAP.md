# The gap

## In one sentence

No paper we found trains several drafts together so that at least one of them covers the target's token in a shared draft tree. Most methods with more than one draft train them separately and only combine them afterward; the one joint loss we found (a mixture likelihood, arXiv 2410.17765) rewards the heads' average probability, not coverage.

## What exists

| Existing work | How its drafts are trained |
|---|---|
| TAPS, MetaSD, Minions, OSD | Each draft alone, on its own data or topic |
| TreeGraft, TABED, WhiFlash | Not trained; existing drafts are combined at inference |
| SpecInfer (2023) | One after another, each on the prompts the earlier ones missed |
| Ens-EAGLE | At the same time, but each on its own loss, with nothing linking them |
| Medusa, Hydra, Jakiro | Several heads in one draft, each on its own loss |
| Tensor-decomposition MTP (2410.17765) | Jointly, with a mixture likelihood over all heads; collapsed onto one head and needed a load-balancing loss |

Apart from that mixture loss, no training loss we found in speculative decoding looks at all the drafts at once, and none targets coverage.

## Our version: Rashomon drafts

Every draft trains on every token with two goals: stay close to the target, and, as a set, cover the target's token with at least one draft. Drafts agree where the target is confident and spread out where it is uncertain.

## Closest work, and why it isn't this

| Work | Why it isn't this |
|---|---|
| Tensor-decomposition MTP (2410.17765) | Joint loss across heads, but a mixture likelihood (average probability), not coverage; one head took over |
| HASS | Tried a coverage-style loss, but on one draft's own top candidates, as an ablation |
| GTO | Rewards the best branch of one draft's tree |
| SpecInfer | Builds a set on purpose, but by prompts, one draft at a time, making specialists |
| Jakiro | Diverse candidates come from its architecture, not its loss |
| Diversity terms for ensembles (negative correlation learning, D-BAT) | Well known in general machine learning, but not applied across drafts in speculative decoding |

## The related gap we are not taking

Winner-take-all training, where only the draft that predicted a token best learns from it, is also unused for drafts. It makes drafts specialize, so it serves as a baseline, not the method.

## Caveat

This rests on two completed literature sweeps (September 2026) across four sources, with full-text reads of the training losses of the closest papers. New papers appear monthly, and the most recent ones are thinly indexed, so repeat the search right before submitting.
