# Experiment v2: can one teacher's students form a Rashomon set from data order alone?

## The question

Train several draft students from one frozen teacher with the same starting weights, data and learning rate. Only the order each student sees the data in differs.

Do they become a Rashomon set, equally good but behaving differently, or stay clones? And when the data switches domain, does that set widen, hold or collapse?

## Why v2

The first experiment ran OnlineSPEC's system unchanged, and its draft heads differed only in learning rate, so one rate dominated and the heads were a hyperparameter sweep rather than equally good models. v2 keeps the teacher and the online stream but makes the students identical except for data order.

## Setup

| Role | Model |
|---|---|
| Teacher | Vicuna-7B-v1.3, frozen |
| Students | 5 EAGLE-1 draft heads, sharing one warm-up checkpoint |
| Control | 1 EAGLE-1 head with student 1's exact seed, not part of the set |

| Phase | Data |
|---|---|
| Warm-up | 800 GSM8K problems, offline |
| Rounds 0 to 49 | GSM8K, 40 prompts per round |
| Rounds 50 to 99 | Spider (text to SQL), 40 prompts per round |

Each round every student trains on the same teacher-generated text, 5 epochs, one shared learning rate. Students never interact: no weighting, no merging.

**Diversity source.** Student k's seed reshuffles the round's data every epoch. Nothing else is random: shared warm-up, no dropout, no noise augmentation.

## Metrics

All students are scored every round on the same teacher-verified positions.

| Metric | What it is |
|---|---|
| Pairwise ambiguity: pairwise top-1 disagreement (headline) | fraction of positions where two students' top tokens differ, averaged over the 10 pairs |
| Pairwise discrepancy: pairwise JSD | Jensen-Shannon divergence between two students' next-token distributions, averaged over pairs |
| Top-1 acceptance: greedy acceptance rate | fraction of positions where a student's top token matches the teacher's |
| KL to the teacher: forward KL | KL(teacher ‖ student), scored before the student trains on that round's data |

When all five students are right they cannot disagree, so disagreement also drops as accuracy rises. It is therefore also reported on positions where at least one student is wrong.

## Controls

| Control | Rules out |
|---|---|
| Same-seed control: JSD vs student 1 | divergence from GPU numerics alone |
| Noise floor: pairwise JSD among noisy copies of student 1, sized to the students' weight differences | disagreement from random weight jitter |
| Drift floor: JSD of each student vs itself one round later | students differing no more than one student changes per round |

## Success

The students count as a Rashomon set if all three hold.

| Condition | Check |
|---|---|
| Equally good | acceptance within X points of the best, or KL within a tolerance, or all five with the spread reported; the definition is picked after the run |
| Actually different | disagreement at least 10× the same-seed control and the noise floor |
| Lasting | holds over the last 20 GSM8K rounds, on positions where at least one student is wrong |

If the students are equally good but sit at the floors, they are clones: order alone cannot create a set. That triggers run B, where each student gets its own warm-up and seed.

## Limits

**One-step measurement.** Students are compared on their first guess only. Real drafting chains several guesses, so disagreement there is likely larger.

**No stakes on the output.** Speculative decoding returns the teacher's exact output whichever draft runs, so disagreement changes speed, not answers.
