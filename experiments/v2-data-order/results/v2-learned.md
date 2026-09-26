# Experiment v2: everything learned

Five EAGLE-1 draft students of one frozen Vicuna-7B teacher, identical except for the order they see the data in, trained online on a stream of prompts. Written 2026-09-26.

## The answer

Data order alone makes a Rashomon set: students that are equally good but behave measurably differently. It forms within one round, persists for 100 rounds, and appears on both GSM8K (math) and Spider (text to SQL).

After the stream switches from GSM8K to Spider, the set is wider, even at matched accuracy. Whether that comes from the switch itself or from Spider as a domain is not separated.

## Headline numbers

From the main run (fixed training code, learning rate 3e-5, 100 rounds).

| | GSM8K, rounds 1 to 49 | Spider, rounds 55 to 99 |
|---|---|---|
| All 5 within 2 acceptance points of the best | 96% of rounds | 47% of rounds (89% within 5) |
| Mean acceptance per student | 0.629 to 0.630 | 0.581 to 0.585 |
| Same-seed control disagreement | exactly 0 | exactly 0 |
| Pairwise JSD vs noise floor | 25× to 59× | 18× to 42× |
| Pairwise top-1 ambiguity vs noise floor | 4.7× to 7.6× | 4.1× to 6.8× |
| Ambiguity where at least one student is wrong, last 20 rounds | 0.275, flat | 0.372, flat |

| Rounds 40 to 49 vs 90 to 99 | Before switch | After switch | After, at before's accuracy mix |
|---|---|---|---|
| Pairwise top-1 ambiguity | 0.108 | 0.189 | 0.139 |
| Pairwise JSD | 1.8 × 10⁻² | 4.5 × 10⁻² | 3.6 × 10⁻² |
| Ambiguity where all 5 are wrong | 0.171 | 0.274 | — |

Served acceptance length (tokens accepted per draft) rose from 2.03 to 2.83 on GSM8K, fell to 1.14 at the switch, and recovered to 2.89. The paper's headline is 1.77.

## What the numbers mean

**Training is exactly deterministic.** A sixth head trained with student 1's exact seed never differed from it by a single top token in 100 rounds. So GPU numerics contribute nothing, and every bit of divergence comes from data order.

**Disagreement is far above weight jitter.** Copies of one student with random noise matched to the students' weight distances disagree 18× to 59× less in JSD. The students are functionally different, not just numerically different.

**Falling overall disagreement is rising accuracy.** Where all five students are right they cannot disagree. On GSM8K, overall ambiguity fell from 0.147 to 0.108 while the share of all-right positions rose from 0.49 to 0.61. On the positions where at least one student is wrong, ambiguity held at 0.28 to 0.29 for all 50 rounds.

**Weights drift apart faster than behavior does.** The noise floor, sized to the students' weight distances, grows steadily over the run. Their functional disagreement does not grow with it.

**The switch leaves a lasting mark.** At matched accuracy, top-1 ambiguity is 28% higher and JSD twice as high after the switch. The biggest change is where all five are wrong: they increasingly pick different wrong tokens.

## Scoping for presentation

**Say "after the switch to Spider, the set is wider at matched accuracy."** Not "the switch widens the set." A Spider-only run would be needed for the causal version.

**Use JSD for the 10× bar.** JSD clears it on both domains. Top-1 ambiguity, a coarse measure, sits at 4× to 8× and is reported as is.

**Report equal-goodness on Spider honestly.** Students are near-identical on average but diverge more round to round than on GSM8K.

## Bugs found in OnlineSPEC's released code

Two were fixed for v2. Each fix is an environment switch in the EAGLE training script that defaults to the released behavior.

### Token pairing (fixed, EAGLE_SHIFT=1)

A draft head predicts the teacher's next hidden state from the current state and the token chosen next. Drafting feeds it the state at position j with the token at j + 1. The released training script pairs the state at j with the token at j, which the state already encodes.

On unseen GSM8K text, heads trained the released way scored 4 to 6 points lower in top-1 acceptance under the drafting pairing than under the training pairing. Original EAGLE shifts the tokens; OnlineSPEC's script dropped the shift.

### Learning-rate ramp (fixed, EAGLE_WARMUP_RATIO=0.1)

The released script ramps the learning rate linearly over 2,000 steps, a setting from offline training. It is rerun every round, and a round is about 50 steps, so the ramp restarts each round and never gets past 2.5% of the intended rate. The warm-up reached only 17% training accuracy under it.

The fix ramps over the first 10% of each round's steps and then holds constant. The short per-round ramp is kept on purpose: the optimizer is rebuilt every round, and its first steps after a reset are erratic. Without the ramp those steps would land on whichever batches the shuffle puts first, inflating order-driven divergence.

| Warm-up head | Training accuracy | Top-1 acceptance, round 0 | Acceptance length, round 0 |
|---|---|---|---|
| Released code | not recorded | 0.21 | 1.38 |
| Pairing fix only | 17% | not run | not run |
| Both fixes | 42% | 0.455 | 2.03 |

### Also found

**The reproduction scripts run a different algorithm from the paper.** The shipped ensemble script rebuilds every head from the merged model each round. The algorithm the paper describes exists in the repository but no script calls it. v1 used the paper's version.

**Out-of-memory errors silently skip training batches.** The training script catches out-of-memory errors and moves on. On a 24 GB GPU one sweep lost 238 batches and then hung. Every job now refuses to start on a GPU under 36 GiB.

**The released data format does not match its own training script.** Without a converter, the offline warm-up silently skips every sample.

## Design decisions and why

| Decision | Why |
|---|---|
| One shared learning rate | different rates make a hyperparameter sweep, not equally good models |
| Diversity from data order only | the simplest controllable source; training is otherwise deterministic |
| Shared warm-up | matches the released system; asks whether online training alone creates a set |
| Hidden-state noise off | leaves order as the only difference between students |
| No weighting or merging | students never interact, so no student's data depends on another |
| 5 students | 10 pairs, enough to tell a set from one outlier, about 1.7× the cost of 3 |
| Same-seed control head | the one control that isolates GPU numerics |
| Headline metrics are pairwise | any-pair and max-pair measures grow just from adding students |
| Accuracy-split reporting | all-right positions have zero disagreement by construction |
| Equal-goodness judged three ways after the run | acceptance gap, windowed KL, and no cutoff; a cumulative-loss band empties by arithmetic in a stream |
| One run covers both domains | the switch stream's first 2,000 prompts are byte-identical to the GSM8K stream and training is deterministic, so rounds 0 to 49 are the single-domain run |

## Learning-rate sweeps

Each sweep trains 3 heads, one per rate, for 25 GSM8K rounds and scores mean top-1 acceptance over rounds 5 to 25.

| Code | Rates tried | Winner | Acceptance of winner |
|---|---|---|---|
| Released, 5 epochs per round | 3e-5 to 8e-3 | plateau from 1e-3 to 8e-3; 1e-3 chosen | 0.483 |
| Released, 1 epoch per round | 5e-4, 1e-3, 1e-1 | 1e-3 | 0.291 |
| Both fixes, 5 epochs per round | 1e-5, 3e-5, 1e-4 | 3e-5 | 0.609 |

Under the released code the best nominal rates were 30 to 100 times higher, because the unfinished ramp hid most of the rate. Five epochs per round clearly beat one.

## The pre-fix run A

Before the bugs were found, the same design ran for 50 GSM8K rounds on the released training code at learning rate 1e-3. It reached the same qualitative answer: a set forms in one round, the same-seed control is exactly 0, pairwise JSD is 77× to 2,494× the noise floor, and falling disagreement is explained by rising accuracy.

That makes the order-alone result robust to the training recipe. Its absolute numbers are superseded.

## Limits

**One-step measurement.** Students are compared on their first guess at each position. Real drafting chains several guesses, each on the draft's own previous guess, so real disagreement is likely larger.

**No stakes on the output.** Speculative decoding returns the teacher's exact text whichever draft runs. Student disagreement changes speed, not answers.

**One model pair.** Vicuna-7B with EAGLE-1 only.

## Infrastructure lessons

**Check the GPU, not the node label.** Amarel's "ampere" feature includes 24 GB RTX 3090s. A100 40 GB cards report 39.4 GiB, so the size check uses 36 GiB.

**Run a watchdog.** A background check every 20 minutes caught the out-of-memory skips, the hang, and dropped SSH connections. SSH to Amarel drops every few hours.

**Snapshot before training each round.** Pre-training snapshots let crashed rounds replay exactly and allowed a mid-run move between clusters with no discontinuity.

**Keep deterministic streams.** Rebuilding the warm-up data on a new cluster was verified byte-for-byte against the existing online stream.

## Where everything is

| Item | Location |
|---|---|
| Per-round data, per-position scalars, summaries for every run | results/runs/ in this repository |
| All job logs | results/logs/ in this repository |
| Main run write-up and analysis output | results/v2_main/ in this repository |
| Pre-fix run A write-up and analysis output | results/v2A/ in this repository |
| Analysis scripts | analysis/v2_main_analysis.py, analysis/v2A_analysis.py, analysis/check_alignment.py |
| Model checkpoints, generated text, top-k dumps | Amarel, /scratch/ndg53/onlinespec-rashomon/results/ (about 110 GB) |
| Fixed warm-up checkpoint | Amarel, /scratch/ndg53/onlinespec-rashomon/ckpts/vicuna/gsm_shift |

### Runs

| Local folder | Job | What | Status |
|---|---|---|---|
| run_switch_v2A_fix | 61863382 | main run, both fixes, 3e-5, 100 rounds GSM8K then Spider | valid, headline |
| run_gsm_sweep3 | 61861341 | sweep with both fixes: 1e-5, 3e-5, 1e-4 | valid |
| run_gsm_v2A | 61845918 | pre-fix run A, 1e-3, 50 GSM8K rounds | superseded, kept as a robustness check |
| run_switch_v2A | 61852642 | pre-fix switch run, cancelled at round 21 | superseded |
| run_gsm_v2smoke | 61840622 | 2-round pipeline smoke test | superseded |
| run_gsm_sweep, run_gsm_sweep2 | 61839866, 61841006 | released-code sweeps, 5 epochs | superseded |
| run_gsm_upstreamgrid, run_switch_upstreamgrid | 61798528, 61802930 | released-code sweep at upstream's own 1-epoch grid | superseded |
| run_gsm_b10, run_switch_b10 | v1 | first experiment: 3 heads at 3 learning rates, Hedge weighting | v1 reference |
