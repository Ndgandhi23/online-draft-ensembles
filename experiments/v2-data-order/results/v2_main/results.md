# v2 main run: results

Five EAGLE-1 students of a frozen Vicuna-7B teacher, identical except for data order, trained online for 100 rounds: GSM8K for rounds 0 to 49, then Spider (text to SQL) for rounds 50 to 99. Learning rate 3e-5, with the token-pairing and learning-rate-schedule fixes. The run finished all 100 rounds with no skipped training batches.

## Headline

Data order alone makes a Rashomon set on both domains. The switch to Spider widens the set, and it stays wider even after accounting for accuracy.

| Condition | GSM8K (rounds 1 to 49) | Spider (rounds 55 to 99) |
|---|---|---|
| Equally good: all 5 within 2 acceptance points | 96% of rounds | 47% of rounds (89% within 5) |
| Same-seed control | exactly 0 | exactly 0 |
| Pairwise JSD vs noise floor | 59× median, 25× minimum | 42× median, 18× minimum |
| Pairwise ambiguity vs noise floor | 7.6× median, 4.7× minimum | 6.8× median, 4.1× minimum |
| Lasting: ambiguity where at least one student is wrong | flat, 0.275 over the last 20 rounds | flat, 0.372 over the last 20 rounds |

Rounds 50 to 54 are the switch transient and are left out of the Spider steady state.

## Against the success criteria

**Equally good: passes on GSM8K, weaker on Spider.** On GSM8K the acceptance gap averages 0.9 points and never exceeds 2.9. On Spider it averages 2.8 points and reaches 10.4 in one round. Mean acceptance per student is still near-identical on Spider (0.581 to 0.585), and the best student keeps changing, so no student is consistently better.

| | GSM8K | Spider |
|---|---|---|
| Mean acceptance per student | 0.630, 0.630, 0.630, 0.630, 0.629 | 0.583, 0.583, 0.585, 0.581, 0.584 |
| Rounds each student was best | 8, 11, 12, 5, 13 | 12, 9, 10, 7, 7 |
| Windowed KL within 5% of the best | 100% of rounds | 87% of rounds |

**Actually different: JSD passes the 10× threshold, top-1 ambiguity does not.** Students' next-token distributions differ 18× to 59× more than noise-injected copies at the same weight distance. Their top-token disagreement is 4× to 8× the noise floor, below the proposed 10×.

The same-seed control never differed from student 1, so training is exactly deterministic and all of the divergence comes from data order.

**Lasting: passes on both.** Where at least one student is wrong, disagreement over the last 20 rounds has no significant trend: −0.006 ± 0.006 per 10 rounds on GSM8K, +0.013 ± 0.010 on Spider.

## The GSM8K decline is accuracy, not collapse

Overall pairwise ambiguity falls from 0.147 to 0.108 across GSM8K. Over the same rounds, the share of positions where all five students are right rises from 0.49 to 0.61, and those positions have zero disagreement by construction.

| Rounds | Acceptance | All 5 right | Ambiguity, all positions | Ambiguity, at least one wrong |
|---|---|---|---|---|
| 1 to 9 | 0.551 | 0.489 | 0.147 | 0.287 |
| 10 to 19 | 0.613 | 0.547 | 0.128 | 0.283 |
| 20 to 29 | 0.645 | 0.579 | 0.122 | 0.290 |
| 30 to 39 | 0.662 | 0.601 | 0.110 | 0.276 |
| 40 to 49 | 0.670 | 0.608 | 0.108 | 0.275 |

On the positions still in play, disagreement holds at 0.28 to 0.29 for all 50 rounds.

## The domain switch widens the set

At the switch, acceptance drops from 0.67 to 0.11 and disagreement jumps. Both recover partly, but disagreement settles well above its GSM8K level.

| Rounds | Acceptance | Ambiguity, all positions | Ambiguity, at least one wrong | Pairwise JSD, at least one wrong |
|---|---|---|---|---|
| 40 to 49 (GSM8K) | 0.670 | 0.108 | 0.275 | 3.4 × 10⁻² |
| 50 to 54 (switch) | 0.408 | 0.247 | 0.386 | 7.7 × 10⁻² |
| 55 to 64 | 0.536 | 0.227 | 0.402 | 8.7 × 10⁻² |
| 75 to 84 | 0.591 | 0.187 | 0.361 | 6.8 × 10⁻² |
| 95 to 99 | 0.589 | 0.194 | 0.369 | 7.7 × 10⁻² |

Spider accuracy ends lower than GSM8K accuracy, which by itself would raise disagreement. To remove that, the after-switch positions are reweighted to the before-switch mix of how many students are right.

| Rounds 40 to 49 vs 90 to 99 | Before | After | After, at before's accuracy mix |
|---|---|---|---|
| Pairwise ambiguity | 0.108 | 0.189 | 0.139 |
| Pairwise JSD | 1.8 × 10⁻² | 4.5 × 10⁻² | 3.6 × 10⁻² |

At matched accuracy, top-1 ambiguity is 28% higher after the switch and JSD is twice as high. The JSD increase shows up at every level of how many students are right.

The clearest change is where all five students are wrong. Before the switch they pick different wrong tokens at 17% of pairs. After, it is 27%.

## Speed

Served acceptance length, the tokens accepted per draft from head 1, rose from 2.03 at round 0 to 2.83 by the end of GSM8K. It fell to 1.14 at the switch and recovered to 2.89 by the end of Spider.

## Caveats

**Switch versus domain.** The run cannot tell whether Spider's wider set is caused by the switch, or whether Spider simply produces a wider set than GSM8K. A Spider-only run from the same warm-up would separate the two.

**One-step measurement.** Students are compared on their first guess only. Real drafting chains several guesses, so disagreement there is likely larger.
