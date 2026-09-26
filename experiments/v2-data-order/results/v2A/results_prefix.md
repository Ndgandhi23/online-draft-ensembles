# Run A results, before the token-pairing and learning-rate-ramp fixes

These results come from the first run A (results/v2A), trained with upstream's token pairing and its never-finishing learning-rate ramp. Both were later fixed and the run repeated, so these numbers are superseded. They are kept as a record.

## Early signal from the smoke test

Two rounds at a placeholder learning rate of 1.2e-4.

| | Round 0 | Round 1 |
|---|---|---|
| Ambiguity (any pair) | 0 | 0.070 |
| Pairwise JSD | 0 | 3.9 × 10⁻⁴ |
| Noise floor, pairwise JSD | 0 | 4.6 × 10⁻⁷ |
| Acceptance across students | 0.210 (identical) | 0.214 to 0.216 |

Students are exactly identical at round 0. After one chunk they disagree on 7% of positions, about 800× the noise floor, while staying equally accurate.

This shows the pipeline works and the effect exists. It says nothing yet about size or persistence, and the same-seed control was not part of this run.

## Run A

Run A finished all 50 rounds. The five students form a usable Rashomon set: equally good, clearly different, and the difference does not collapse.

### Verdict against the success criteria

| Condition | Result | Pass |
|---|---|---|
| Equally good | all 5 within 2 acceptance points of the best in 90% of rounds | yes |
| Different from the same-seed control | control disagreement is exactly 0 every round | yes |
| Different from the noise floor | pairwise JSD 77× to 2,494× the floor; pairwise ambiguity 14× | yes |
| Lasting | pairwise ambiguity 0.137 over the last 20 rounds; the decline is explained by rising accuracy | yes |

### Training is exactly deterministic

The same-seed control never differed from student 1. Its disagreement was 0 and its JSD stayed at numerical zero (at most 5 × 10⁻⁹).

So GPU numerics add nothing. Every bit of divergence between students comes from the order they saw the data in.

### The students are equally good

| Definition | Result |
|---|---|
| A: acceptance gap | mean 1.1 points, median 0.9, worst 7.3 (round 38) |
| A: rounds with all 5 within 1 / 2 / 5 points | 61% / 90% / 98% |
| B: 5-round windowed KL, gap best to worst | mean 1.1%, worst 4.4% |
| B: rounds with all 5 within 1% / 2% / 5% | 65% / 90% / 100% |
| C: mean acceptance per student | 0.514, 0.514, 0.514, 0.515, 0.514 |

No student is secretly better. The best student changes from round to round: students 1 to 5 were best in 9, 11, 6, 16 and 7 rounds.

### The students are clearly different

Students identical at round 0 already disagree on 18% of positions per pair after one chunk.

| Rounds | Pairwise ambiguity | Pairwise JSD | Mean acceptance |
|---|---|---|---|
| 1 to 9 | 0.169 | 1.57 × 10⁻² | 0.407 |
| 10 to 19 | 0.151 | 1.82 × 10⁻² | 0.497 |
| 20 to 29 | 0.145 | 1.89 × 10⁻² | 0.536 |
| 30 to 39 | 0.144 | 2.04 × 10⁻² | 0.554 |
| 40 to 49 | 0.130 | 1.72 × 10⁻² | 0.567 |

Noise-injected copies at the same parameter distance disagree on 1.0% of positions per pair, against 14.7% for the real students.

The students also keep moving apart in parameter space without behaving more differently. The noise floor is sized to their parameter distance, and it grew about 40× over the run (5.3 × 10⁻⁶ to 2.1 × 10⁻⁴) while their disagreement stayed flat.

### The slow decline is rising accuracy, not collapse

Pairwise ambiguity fell from 0.151 (rounds 10 to 19) to 0.130 (rounds 40 to 49). A naive trend line would reach zero in about 100 more rounds.

That reading is wrong. Positions where all five students match the teacher have zero disagreement by construction. As the students improve, more positions fall into that group.

Splitting positions by how many students are right shows the disagreement itself is steady.

| Rounds | Share where all 5 are right | Ambiguity on the rest | Where all 5 are wrong | Where some are right |
|---|---|---|---|---|
| 1 to 9 | 0.354 | 0.262 | 0.208 | 0.530 |
| 10 to 19 | 0.435 | 0.266 | 0.196 | 0.525 |
| 20 to 29 | 0.470 | 0.276 | 0.196 | 0.522 |
| 30 to 39 | 0.485 | 0.279 | 0.193 | 0.526 |
| 40 to 49 | 0.506 | 0.264 | 0.181 | 0.524 |

Overall ambiguity equals the share of positions not all right, times the ambiguity on those positions.

| From rounds 10 to 19 to rounds 40 to 49 | Overall ambiguity |
|---|---|
| Observed | 0.150 → 0.130 |
| If only accuracy had changed | 0.150 → 0.131 |
| If only disagreement had changed | 0.150 → 0.149 |

Accuracy alone accounts for nearly all of the decline. On the positions still in play, the students disagree as much at round 49 as at round 10.

The one real, slow shrink is where all five are wrong: they increasingly pick the same wrong token (0.208 → 0.181).

### What this means

Data order alone, with one teacher, one starting point and one learning rate, is enough to make a Rashomon set of draft students. It forms within one round and survives 50 rounds of online training on the same teacher's text.
