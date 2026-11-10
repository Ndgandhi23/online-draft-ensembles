# Experiment v3 (proof of concept): can forced routing diversity inside one MoE draft beat a single draft's top-N?

This is the pruned version. It answers one question with as few runs as possible. The full design is in `experimentv3-full.md` and runs **if and only if** this proof passes.

## The question

Replace the dense FFN in one EAGLE draft head with a mixture of experts. At each position, run the expert layer K = 3 times, each pass on a different set of experts, and pool the candidates.

**Does the pooled set contain the teacher's token more often than the top-N of one good dense draft at the same N?**

That's the only claim the proof has to establish. Whether the gain comes from routing specifically, rather than from set-level training, is a question for the full run.

## Why v3

v1's heads differed only in learning rate, so one dominated. v2's students differed only in data order. [Fill in v2 result.]

Both tried to get diversity while training every model for the same single-model objective. v3 gets diversity from routing paths inside one model and rewards it directly in the loss.

## What is and is not the claim

Different routes and different tokens are easy to guarantee: mask used experts, deduplicate candidates. Neither is the claim. The claim is that the other routes' candidates beat the single draft's own 2nd to Nth guesses.

## Setup

| Setting | Value |
|---|---|
| Teacher | Vicuna-7B-v1.3, frozen |
| Starting draft | public EAGLE-1 Vicuna-7B head |
| Frozen in every run | attention, `fc`, embeddings, LM head |
| Trained | the FFN (dense baseline) or experts + router (MoE) |
| Experts | 16, built by MoEfication of the head's FFN (688 neurons each); all 16 on equals the dense head |
| Experts per pass k | 4 |
| Passes K | 3, fixed |
| Training data | teacher responses to GSM8K train (7,473), features cached once |
| Eval | GSM8K test (in-domain), Spider dev (zero-shot, shift proxy) |
| Decoding | greedy only |

Attention runs once per position. Only the expert layer repeats, so 3 passes cost 3/4 of one dense FFN.

### Building the experts (MoEfication)

The head's FFN is SwiGLU: `W_down · (SiLU(W_gate · x) ⊙ (W_up · x))`. Each of its 11,008 intermediate neurons uses only its own row of `W_gate`, its own row of `W_up` and its own column of `W_down`, and the output is a sum over neurons. So partitioning the neurons into 16 groups turns the FFN into 16 experts whose sum is exactly the original FFN. The split involves no training.

1. **Collect co-activation statistics.** Run the dense head over a few thousand cached training positions and record each neuron's activation `SiLU(W_gate · x) ⊙ (W_up · x)`.
2. **Cluster.** Group the 11,008 neurons into 16 balanced clusters of 688 by their activation patterns (balanced k-means), so neurons that fire together share an expert.
3. **Slice.** Expert e takes rows `idx_e` of `W_gate` and `W_up` and columns `idx_e` of `W_down`.
4. **Check.** Summing all 16 experts must reproduce the dense head's output up to float error.

Cost: one forward pass over cached features plus a few minutes of clustering.

**Known risk.** MoEfication was designed for ReLU models, where unrouted neurons are mostly exact zeros. SiLU never outputs exactly zero, so a single pass with 4 of 16 experts loses real signal and starts well below the dense head. Step 1's fine-tune is there to recover it, and the proof compares 3 passes against one dense pass at matched compute, not one pass against the dense head.

## Routing and objectives

Only three pieces are kept.

| Name | Definition |
|---|---|
| R1 hard exclusion | pass j takes the top-4 among experts no earlier pass used; disjoint by construction |
| R4 learned gate | pass j's router logits `z_j = r(h) − λ(h) · u_<j`, where `u_<j` is the routing mass earlier passes gave each expert and `λ(h) = softplus(w·h + b)`; trained with a straight-through top-k |
| T1 per-pass quality | EAGLE loss (feature regression + token CE) averaged over passes |
| T3 joint | `T1 + β · WTA`, where `WTA = (1 − ε) · CE(best pass) + ε/2 · Σ CE(other passes)`, ε = 0.1 |

With β = 0, T3 reduces to T1, so the β = 0 run of the gate doubles as the collapse control. The prediction is that λ goes to 0 there.

## Steps

### Step 0: headroom (no training)

Fine-tune the dense head's FFN on the training data. This run is the baseline B1. On both eval sets, measure coverage@N for N = 1 to 8 and the teacher token's rank on positions missed by top-4.

**Stop if** `1 − coverage@4` is under about 5 points on **both** GSM8K and Spider, or if the misses are mostly rank above 50. Diversity has nothing to win.

### Step 1: ordinary MoE

1. Build the 16 experts by MoEfication (see above) and confirm all-on matches the dense head.
2. Pretrain the router to predict which groups have the largest activation norm.
3. Fine-tune experts and router with the standard EAGLE loss on pass 1 plus a load-balancing loss.

**Stop and fix if** all-on is more than about 1 point of top-1 acceptance below B1.

### Step 2: forced routing, no retraining

On the Step 1 model, run R1 with K = 3, plus a noise floor (Gumbel noise on router logits, scaled to match R1's expert overlap). Record per-pass acceptance by pass index, disagreement against the floor, and coverage@4.

This is free and labels the failure mode (garbage or clones) before training.

### Step 3: train the passes as a set

Five runs, one seed each, all starting from the Step 1 model.

| Run | Routing | Objective | Purpose |
|---|---|---|---|
| A | R1 | T1 | disjoint routes, each trained alone |
| G0 | R4 | T3, β = 0 | collapse control |
| G1 | R4 | T3, β = 0.25 | main proposal |
| G2 | R4 | T3, β = 1 | main proposal |
| G3 | R4 | T3, β = 4 | main proposal |

### Step 4: confirm

Rerun the best Step 3 run with a second seed. One run.

## Metrics

| Metric | Role |
|---|---|
| **coverage@4 (headline)** | fraction of positions where the teacher's greedy token is in the 4-token candidate set; candidates are built round-robin over passes, deduplicated |
| coverage@2, coverage@8 | free; checks the result isn't specific to N = 4 |
| unique hits | positions where passes 2 and 3 contain the teacher token and pass 1's top-4 does not |
| per-pass acceptance | each pass's own top-1 match with the teacher |
| disagreement | pairwise top-1 disagreement on positions where at least one pass is wrong, against the noise floor |
| λ(h) | its mean over training, and against teacher entropy at the end |

Report all metrics by teacher-entropy quartile.

## Baselines

Every one of these except B1 comes from the same trained model at no extra cost.

| Baseline | What it rules out |
|---|---|
| B1 dense head, fine-tuned the same way, top-4 | "just take more candidates from one good draft" |
| B3 top-4 of the average of the 3 passes' distributions | gains from averaging rather than from the set |
| B4 all 16 experts on, one pass, top-4 | gains from simply using more experts |

## Cost

| Item | Runs |
|---|---|
| Teacher generation and feature caching | once |
| B1 | 1 |
| Step 1 | 1 |
| Step 3 | 5 |
| Step 4 | 1 |
| **Total** | **8 training runs**, each a fine-tune of the FFN only on cached features |

Steps 0 and 2 are evaluation only.

## Success (frozen before Step 3)

The proof passes if **all** of these hold.

| Condition | Check |
|---|---|
| Beats top-N | the best run's coverage@4 ≥ B1 + 2 points and ≥ B3, bootstrap 95% CI over prompts excluding 0, on GSM8K test or Spider dev |
| Holds on a second seed | the Step 4 rerun also clears B1 + 2 points |
| Not a single-pass effect | the best run beats B4 |

If it passes, run `experimentv3-full.md`. If it fails, use the table below to write down why, and stop.

## Reading a failure

| Symptom | Likely cause |
|---|---|
| Step 0 stop | too little headroom for any set of drafts at this draft quality |
| no gain, disagreement near floor | clones: experts redundant or set reward too weak |
| high disagreement, passes 2 and 3 much worse | garbage: routes can't stand alone at this width |
| passes disagree, coverage no better than B1 | other passes propose what B1 ranked 2 to 4 anyway |
| λ goes to 0 in G1 to G3 as in G0 | set reward too weak to keep routes apart |
| gain on Spider only | little in-domain headroom; consistent with the README's δ argument, still a pass |
| gain on seed 1 but not seed 2 | noise; a fail |

## Deferred to the full run

These are cut here and live in `experimentv3-full.md`: whether routing matters versus separate heads or pass embeddings (B5, B6); K and β/α sweeps beyond the above; partial exclusion and fixed penalties; the 2× capacity arm; sampled decoding (mass@N); real tree decoding and wall-clock speedup; the online domain-shift protocol; and three seeds per arm.

## Limits

coverage@4 is a one-step upper bound on what a tree can accept, so a pass here doesn't yet mean a speedup. One seed plus one confirmation can't rule out seed variance as well as three seeds would. Greedy only. As in v2, the teacher's output doesn't change whichever draft runs, so the stakes are speed, not answers.
