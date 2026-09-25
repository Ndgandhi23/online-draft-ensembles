# The gap

## In one sentence

Nobody trains several draft models together, for the shared draft tree. Every method with more than one draft trains them separately and only combines them afterward.

## What exists

| Existing work | How its drafts are trained |
|---|---|
| TAPS, MetaSD, Minions, OSD | Each draft alone, on its own data or topic |
| TreeGraft, TABED, WhiFlash | Not trained; existing drafts are combined at inference |
| SpecInfer (2023) | One after another, each on the prompts the earlier ones missed |
| Ens-EAGLE | At the same time, but each on its own loss, with nothing linking them |
| Medusa, Hydra, Jakiro | Several heads in one draft, each on its own loss |

No training loss in speculative decoding looks at all the drafts at once.

## Our version: Rashomon drafts

Every draft trains on every token with two goals: stay close to the target, and, as a set, cover the target's token with at least one draft. Drafts agree where the target is confident and spread out where it is uncertain.

## Closest work, and why it isn't this

| Work | Why it isn't this |
|---|---|
| HASS | Tried a coverage-style loss, but on one draft's own top candidates, as an ablation |
| GTO | Rewards the best branch of one draft's tree |
| SpecInfer | Builds a set on purpose, but by prompts, one draft at a time, making specialists |
| Jakiro | Diverse candidates come from its architecture, not its loss |
| Diversity terms for ensembles (negative correlation learning, D-BAT) | Well known in general machine learning, but not applied across drafts in speculative decoding |

## The related gap we are not taking

Winner-take-all training, where only the draft that predicted a token best learns from it, is also unused for drafts. It makes drafts specialize, so it serves as a baseline, not the method.

## Caveat

This rests on two completed literature sweeps (September 2026) across four sources, with full-text reads of the training losses of the closest papers. New papers appear monthly, and the most recent ones are thinly indexed, so repeat the search right before submitting.
