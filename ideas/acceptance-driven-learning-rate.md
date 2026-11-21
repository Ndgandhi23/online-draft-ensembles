# One online head whose learning rate follows acceptance (2026-10-29)

## The idea

Ens-EAGLE trains 3 heads at learning rates $\times 1$, $\times 2$, $\times 4$ and lets Hedge pick, because online the right step size is unknown and changes: large right after a domain shift, small while traffic is stable. Instead, train **one head** and set its learning rate from verification feedback:

- Acceptance drops sharply (short-term average well below long-term average) → raise the learning rate.
- Acceptance is stable or recovering → decay it back to a gentle base rate.

Acceptance is a better signal than the head's own uncertainty. It comes free with every verification step and measures what matters (accepted tokens). Uncertainty can be high where a bigger learning rate doesn't help: on German and Chinese the head puts low probability on the target's token, but that domain is limited by learning, not step size (`milestone-2-midpoint/init-results/08-hard-domains.md`).

## Why we think it could replace the learning-rate ensemble

- Hedge doesn't track the best learning rate: it locks onto the $\times 2$ head whatever the data order, and that head isn't the best (`init-results/09-hedge-data-order.md`).
- One head given the learning-rate set's total training matches the set (`init-results/08-hard-domains.md`). The set's gain was extra training, not several learning rates.
- The ensemble costs 3$\times$ the training for heads that are never served.
- A shift is easy to detect: acceptance fell from 0.47 to 0.01 at the GSM8K → Spider switch (`init-results/01-ens-eagle-reproduction.md`).

## Where a fixed learning rate falls short

A gentle fixed learning rate ($3 \times 10^{-6}$, 1 epoch) only works when the domain is easy for the head. On near-ShareGPT traffic, code and MATH it's the best fixed choice and barely forgets (`init-results/04`, `06`, `07`). On hard domains it falls behind (probe top-3, `init-results/08-hard-domains.md`):

| | code | MATH | En→De | En→Zh |
|---|---|---|---|---|
| Gentle (lr $3 \times 10^{-6}$, 1 epoch) | 0.960 | 0.948 | 0.541 | 0.590 |
| Aggressive (lr $3 \times 10^{-5}$, 5 epochs) | 0.937 | 0.942 | 0.563 | 0.633 |

No single fixed rate wins everywhere: aggressive gains 2–4 pts on German and Chinese but costs 2.3 pts on code. That is the case for a learning rate that rises only when acceptance says the traffic is hard.

The baseline to beat is one head at the gentle rate with more epochs: at 6 epochs it matched the learning-rate set on every domain (0.584 / 0.650 on En→De / En→Zh). So the adaptive head has to win at equal training, not just beat the 1-epoch gentle head.

## Has it been done? (quick check, 2026-10-29; not a full sweep)

| Work | What it does | Same as this? |
|---|---|---|
| **TIDE** (2602.05145) | Turns draft training **on** when a short-term average of acceptance falls below the long-term average by $\varepsilon$ (shift detected), **off** when a trained model stops beating the old one; deploys a new draft only if its acceptance is higher | **Closest.** Acceptance-triggered *when* to train, not *how large* a step. Learning rate not stated |
| **OnlineSPEC / Ens-EAGLE** (2603.12617) | Several heads at different learning rates + Hedge; theory is dynamic regret with an unknown step size | The thing this would replace |
| **OSD** (2310.07177) | Updates the draft when a buffer of wrong predictions fills | Fixed trigger, fixed learning rate |
| **OmniDraft** (2507.02659), **EvoSpec** (2605.27390), **Aurora** (Together AI blog, 2026) | Online draft adaptation from live traffic | No acceptance-driven learning rate found |
| General online / continual learning | Adaptive step sizes (AdaGrad-style; MetaGrad runs several step sizes as experts, which is what Ens-EAGLE does), drift detectors such as ADWIN that trigger adaptation | **The general idea is well explored.** Applying it to online draft heads, driven by acceptance, is the only possibly-new part |

**Verdict:** using acceptance to decide *when* to train online drafts is done (TIDE). Scaling the *learning rate* by acceptance drift wasn't found in two web searches plus our own notes (`prior-art/online-architectures-sweep/`), but it's a small step from TIDE and from standard drift-adaptive learning rates, so it would be an engineering contribution, not a new idea. A full sweep is needed before claiming it.

## If we test it

- Stream: the recurring workload (`make_recurring.py`) and the hard stream, where shifts are sharp.
- Arms: gentle fixed lr; aggressive fixed lr; acceptance-driven lr (base $3 \times 10^{-6}$, raised to $\sim 3 \times 10^{-5}$ on a drop); one head at the same total training; Ens-EAGLE (3 lrs + Hedge).
- Score: probe top-3 and rounds to recover after each switch.
- Gate: dead if it doesn't beat the best fixed lr at equal training by ~0.5 pts on the hard domains without losing on the easy ones.

**Status:** running (2026-10-29).
