# Experiment 11: MoE drafts as conditional computation under diverse data and distribution shift (semi-online)

Pre-registered 2026-10-26, before any E11 result.

## Why (from `SYNTHESIS.md`, E1–E10)

- **Pooling is dead.** Every MoE or diversity readout so far *pooled* candidates from several drafts into one tree. That costs extra draft compute for about 1 point of coverage, worth ≲0.02 τ.
- **Domain match was the one big effect seen.** In-domain full-head tuning gave +4–6 points of top-1. Narrow tuning also cost 2–3 points on unseen domains.
- **So the MoE should be conditional computation.** Each request is routed to *one* expert, at **1× serving compute**, with more total parameters. That can beat one draft in two cases:
  1. **Interference:** one head cannot hold many diverse regimes at specialist quality.
  2. **Nonstationarity:** a single head adapting online trades plasticity against forgetting. Experts isolate regimes and keep them for when a regime recurs.
- **Our earlier tests could not show either.** E2 had 2 clean domains. E4's updates were too weak to cause forgetting. E5 had no shift, since ShareGPT is EAGLE's home data.

## Ideas tested

These came from the user's prompt: online set cover, Bayesian posteriors, and semi-online MoE.

- **Spawning and allocation by online facility location.** When a request arrives at distance d from its nearest expert, a new expert is spawned with probability min(1, d/f) (Meyerson 2001; the set-cover intuition with learnable sets). Each verified request then trains the expert that covers it best. Diversity emerges because each expert trains on what the others do not cover.
- **Full-information feedback.** After verification, every expert can be scored on the finished request's teacher tokens, off the critical path. Allocation therefore uses full information, not bandit feedback.
- **Routing at prefill, with a Bayesian fallback.** A request is routed by the teacher's prompt hidden states, which come free at prefill. The router keeps a posterior over each expert's advantage and falls back to the generalist when it is uncertain.

## Regimes (diverse data, including real shift from EAGLE's training distribution)

| Regime | Train/stream source (≈800 prompts) | Held-out test (≈150) |
|---|---|---|
| math | GSM8K train | gsm_test (cached) |
| sql | Spider train (cached) | spider dev (cached) |
| code | python code instructions (e.g. `iamtarun/python_code_instructions_18k_alpaca`) | humaneval + mbpp (cached) |
| summarization | CNN/DM train | cnndm (cached) |
| qa | NQ-open train | nq (cached) |
| multilingual | ShareGPT non-English first turns (zh, es, de, fr, ja, ko, …) | held-out ShareGPT non-English |
| chat | ShareGPT English (cached) | mtbench + alpaca (cached) |

Every new split is cached with the same teacher and settings, plus final-layer views. Train, stream and test prompts are disjoint.

## E11a: offline interference gate (does specialization beat one multitask head on diverse data?)

**Trunk:** T1-12k (the best single draft; TTT on 12k ShareGPT prompts).

| Arm | Description | Serving | Params |
|---|---|---|---|
| B0 / T1-12k | EAGLE references | 1× | 1× |
| MT | Multitask: T1-12k + LoRA r=64 on fc, attention and FFN, trained with TTT on the union of regimes | 1× | 1× + LoRA |
| MT-wide | Same, with LoRA r = 64·R (parameter-matched to the experts; R = number of regimes) | 1× | matched |
| EXP-oracle | One LoRA r=64 expert per regime, each trained on its own regime with the same per-regime step share as MT; routed by the true regime | 1× | 1× + R·LoRA |
| EXP-router | Same experts; prefill-embedding nearest-centroid router with Bayesian fallback to MT | 1× | same |

**Rule (gate):** EXP-oracle ≥ max(MT, MT-wide) + 0.05 macro τ over the per-regime test sets, with CI > 0. EXP-router must be within 0.02 of EXP-oracle.

**Outcome-dependent conclusion:**
- Pass: interference is real across diverse regimes, so an MoE wins even offline at 1× compute.
- Fail: the MoE can win only through online or forgetting dynamics (E11b).

E11b runs regardless.

## E11b: semi-online nonstationary stream

**Stream A** has about 2800 requests:
- Pass 1: a segment of 200 for each of the 7 regimes, in the order code → summarization → multilingual → math → qa → sql → chat.
- Pass 2: the same 7 regimes again in a shuffled order, with segments of 200. These are the return segments.

**Stream B** is a gradual mixture whose regime proportions drift over time.

**Updates and scoring:**
- Updates are batched every B = 50 requests (semi-online). B ∈ {10, 200} is a sensitivity check.
- Scoring is prequential: requests in batch b are scored with the weights from before batch b.
- Hyperparameters (lr, steps per batch, f, fallback threshold) are tuned on a dev stream built from separate train prompts. The test stream is never used for tuning.

| Arm | Description |
|---|---|
| FROZEN | T1-12k, no updates (EAGLE-style deployment) |
| SINGLE | One LoRA (r=64, fc + attention + FFN) on T1-12k, updated with TTT on every batch |
| SINGLE+R | SINGLE plus a reservoir replay buffer (same memory budget as MoE adapters, counted in tokens) |
| SINGLE-wide+R | Parameter-matched to the MoE's final number of experts |
| **MoE-FL (ours)** | LoRA experts on T1-12k: facility-location spawning, prefill-embedding routing with Bayesian fallback to the base, full-information competitive allocation, max 10 experts |
| MoE-oracle | One expert per true regime |
| OFFLINE-MT | E11a's MT, trained on all regimes in advance (knows the future; reference only) |

**Metrics:**
- prequential τ, both stream-wide and per segment;
- return-segment τ (forgetting);
- recovery after a shift (requests until τ reaches 95% of its segment level);
- number of experts and MI between regime and expert;
- serving compute: 1× plus router cost of about 0;
- training FLOPs per served token.

## Hypotheses and rules

All comparisons use macro or stream-mean τ, a paired bootstrap over requests (2000 resamples) and 95% CIs.

| | Hypothesis | Rule |
|---|---|---|
| **H11.1** | Interference | the E11a gate above |
| **H11.2** | Online adaptation pays under real shift | SINGLE − FROZEN ≥ +0.05 τ over stream A |
| **H11.3 (main)** | MoE beats the best single online head | MoE-FL − max(SINGLE+R, SINGLE-wide+R) ≥ +0.05 τ over stream A, **and** ≥ +0.05 on the return segments |
| **H11.4** | Emergent specialization without labels | MoE-FL within 0.03 τ of MoE-oracle, and regime–expert MI ≥ 0.5·H(regime) |
| **H11.5** | Fallback keeps experts from hurting | on regimes or requests routed to the fallback, MoE-FL ≥ FROZEN − 0.02 |

## Stated priors

- H11.1: about 40% chance of passing.
- H11.2: likely, especially on multilingual and QA.
- H11.3: about 40%.
- H11.4: about 50%.

## Cost

Everything uses cached teacher features and the validated E6 simulator. The total budget is roughly one GPU-day on the A5000s.

## Addendum (2026-10-26, before any E11 result): bootstrap posterior variant

The user asked for this arm. It is added to E11b.

### MoE-FL-BS

Each expert is a set of M = 3 bootstrap LoRA members, together forming an approximate posterior.

- **Training.** Each update weights every request by an independent Poisson(1) draw for each member.
- **Novelty detection.** Before routing, the routed expert's members run on the request's *prompt* positions. EAGLE already processes these with prefill features, so no response tokens are spent. Novelty is the mean pairwise top-1 disagreement over the last ≤ 32 prompt positions; JS divergence is also logged.
- **Spawn and fallback.** A new expert is spawned when novelty exceeds the expert's running 90th percentile. The two spawn criteria are compared with `--spawn {fl, bs, fl_or_bs}`. The router falls back to the trunk when novelty is above a second quantile, chosen on the dev stream.
- **Serving.** One member, drawn uniformly at random, serves the request (Thompson sampling).
- **Allocation.** Full-information allocation uses the members' mean loss.

### Extra hypotheses

- **H11.6:** novelty detects regime shifts. In the first 10 requests after a regime boundary, novelty is higher than in the last 10 requests before it. The AUROC for detecting "first 10 after a shift" must be ≥ 0.75.
- **H11.7:** the bootstrap posterior helps the MoE. MoE-FL-BS ≥ MoE-FL + 0.02 τ over the stream, with no loss on return segments.
- **Cost reporting:** the M-member prompt pass is reported as a fraction of draft cost per request.

## Addendum (2026-10-26): claims and baselines after the novelty search

`prior-art/e11-novelty-search.md` changes how E11 is framed. Nothing that has already run changes.

**Framing.** E11 is a *measurement study*: under recurring shift, at matched parameters and 1× serving compute, do expert banks beat a single online drafter that has replay?

**Not claimed as new**, because prior work already covers each:

| Idea | Prior art |
|---|---|
| Routing among specialist drafters | TaskSpec, TAPS |
| Online drafter adaptation | OSD, OnlineSPEC, Aurora, EvoSpec, SpecRoll |
| Full-information drafter selection | Not-a-Bandit / HedgeSpec |
| Threshold- or DP-based expert spawning | CN-DPM, SEDEM, MixLoRA-DSI |

**Baseline mapping:**

| E11 arm | Prior-work equivalent |
|---|---|
| SINGLE | EvoSpec-style single online LoRA |
| OFFLINE-MT | SambaNova's "offline domain distillation", which reports an 11–25% advantage over online. That is the bar for online arms. |

**Added secondary arm, HEDGE-SEL.** It uses MoE-oracle's experts. Selection follows Hedge's full-information weights per prompt-embedding cluster, instead of nearest-centroid routing. This separates the contribution of our routing from that of full-information selection.

## Addendum (2026-10-26, after the smoke tests and before any real E11 run): tuning the spawn rule

**What the smoke test showed.** The Meyerson spawn rule with the default f = 3 filled all expert slots within the first batch. After that, almost every request was routed to one expert: MI was 0.02–0.08 bits, against H = 1.10. Typical distances between normalized prompt embeddings are about 0.76 within a regime and about 1.2 across regimes, so f = 3 spawns roughly 40% of the time.

**Tuning plan.** As already pre-registered, f is tuned on the dev stream, never on the test stream:
- Dev stream: the `*_dev11` splits, 7 regimes × 2 passes × about 70 requests each.
- Grid: f ∈ {3, 10, 30, 100} and Kmax = 10.
- Selection: f is chosen by dev-stream τ.

**Pre-declared fix, used only if needed.** If every f gives dev MI below 0.3·H, one change to the rule is allowed: an expert's centroid is frozen after its first 20 routed requests (centroid warm-up), and the f grid is re-tuned.

**Other settings, also tuned on the dev stream:**
- the fallback threshold (P(adv > 0) ∈ {0.6, 0.8});
- the posterior prior scale;
- the BS novelty quantiles.

**Normalization.** Prompt embeddings are normalized with the `*_train11` splits.

**Two further changes:**
- OFFLINE-MT in E11b uses the E11a MT model.
- The stream report computes recovery time and return-segment analysis from the saved per-request arrays.

## Run log (2026-10-26): how E11 was actually run (choices, deviations, bugs fixed)

Full numbers: `results/e11_report.txt`; figures `results/fig_e11a.png`, `results/fig_e11b.png`; dev selection `results/e11b_dev_selection.json`.

- **Leakage rule.** Per train pool, the first 400 exact prompts by pid are STREAM prompts (E11b streams only; stream A pass 1 = first 200 of the seeded-shuffled 400, pass 2 = the other 200). The rest (about 380-500) are OFFLINE prompts (E11a training, router centroids, embedding mu/sd). Dev stream = `*_dev11`, 70 + 70 per regime, seed 1. Test sets as in the regime map; regime tau = mean over its test sets.
- **E11a.** T1-12k trunk, LoRA r=64, lr 3e-4, MT 420 steps (about 3 epochs; early stopping on dev macro chain tau picked step 350), experts 60 steps each, MT-wide r=448 with alpha fixed at 64. Router centroids on all offline prompts, fallback fitted on 100 dev prompts per regime. B0 scored by `code/e11a_b0.py`.
- **Dev selection (tau_tree, 980 dev requests).** SINGLE and SINGLE+R: lr 3e-4, 4 steps/batch. MoE arms reuse these. MoE-FL: f=100, fallback threshold 0.6 (tie with 0.8). MoE-FL-BS: spawn=fl, novelty quantiles (0.98, 0.95). HEDGE-SEL: eta=30. SINGLE-wide+R: 6x (MoE-FL final expert count on dev). No collapse (MI/H >= 0.3 for f in {3, 10, 100}), so the centroid warm-up was NOT used.
- **Bugs found and fixed during the run (affect which results are valid).**
  1. `score_items` with serve id -1 (trunk fallback) applied a stale active expert unmerged, because merged weights ignore `ctl.active` but plain trunk does not merge anything. All first dev MoE-FL/HEDGE runs were contaminated and discarded (`results/_contaminated_dev/`); fixed by `set_active(-1)` in `score_items`; verified that serve=-1 requests have tau identical to FROZEN.
  2. E11a router fit: a NaN advantage (request without scoring starts) poisoned a bin's posterior and forced permanent fallback; NaNs are now dropped; E11a was rerun from the saved LoRA states (`--resume`), not retrained.
  3. GPU memory leak (about 0.4 GB per 50 requests; reference cycle in the `sim.run_seq` closure) killed the first test runs with OOM after about 30 batches (logs in `logs/oom_failed/`). Fixed with `gc.collect()` per batch; test runs use `--micro 2048` (dev used 4096; same gradient up to summation order), plus an OOM-retry in `ttt_step`.
- **Additions to the harness.** `--restrict-stream`, `--norm-offline`, `--warmup`, OFFLINE-MT and HEDGE-SEL arms; HEDGE-SEL samples an expert from per-cluster Hedge weights (k-means k=7 on offline embeddings, candidates = trunk + existing experts, loss = relative TTT loss).
- **Verdicts.** H11.1 FAIL, H11.2 PASS, H11.3 FAIL, H11.4 FAIL, H11.5 PASS (trivially: fallback serves the trunk), H11.6 FAIL, H11.7 FAIL.

## Results (2026-10-26)

Verdicts: **H11.1 FAIL, H11.2 PASS, H11.3 FAIL, H11.4 FAIL, H11.5 PASS (trivially), H11.6 FAIL, H11.7 FAIL.**

### E11a: no interference once parameters are matched

Macro τ_tree over 7 regimes:

| Arm | Macro τ_tree |
|---|---|
| B0 | 3.679 |
| T1-12k | 3.780 |
| MT | 3.912 |
| MT-wide | 3.934 |
| EXP-oracle | 3.940 |
| EXP-router | 3.937 |

- **Experts barely beat one wide head.** EXP-oracle − MT-wide is +0.005 [+0.000, +0.011], against the +0.05 bar.
- **The real effect is domain data.** MT − T1-12k is +0.13 macro (sql +0.38, math +0.21).

### E11b: semi-online streams

Stream A has 2800 requests with B = 50. Values are τ_tree.

| Arm | Stream A | Stream B | Note |
|---|---|---|---|
| FROZEN | 3.826 | 3.850 | |
| SINGLE | 3.880 | 3.929 | |
| SINGLE+R | 3.868 | 3.917 | |
| SINGLE-wide+R | 3.878 | 3.929 | |
| MoE-oracle | 3.906 | 3.952 | Regime-labelled bank |
| HEDGE-SEL | 3.898 | 3.926 | Label-free selection over the oracle bank |
| MoE-FL | 3.828 | 3.855 | 68% of requests fall back to the trunk |
| MoE-FL-BS | 3.830 | 3.859 | Est. speedup 3.11 after the novelty-pass cost |
| OFFLINE-MT | 3.961 | 3.985 | Knows the future |

### Interpretation

1. **Online adaptation pays, but offline multitask pays more.**
   - SINGLE − FROZEN is +0.054.
   - OFFLINE-MT − FROZEN is +0.135.
   - That gap of about 0.08 is the online-learning inefficiency. It matches SambaNova's offline > online.
2. **Expert isolation helps against forgetting, but below the bar.**
   - MoE-oracle − SINGLE-wide+R is +0.028 overall.
   - Return gain (pass 2 − pass 1) is +0.043 for MoE-oracle and +0.035 for SINGLE-wide+R.
   - The upside of any label-free MoE in this setup is therefore capped at about +0.03 τ.
3. **The label-free failure is routing, not the bank.**
   - HEDGE-SEL is within 0.009 of MoE-oracle.
   - MoE-FL (prompt-embedding facility location plus Bayesian fallback) fragments the bank: MI/H is 0.48.
   - It is also too conservative: 68% of requests fall back to the trunk.
   - Its math expert hurt on return, scoring −0.14 against pass 1.
4. **Bootstrap-posterior novelty carries no signal.**
   - Novelty AUROC at shifts is 0.55. Poisson-bootstrap LoRA members on a shared trunk stay nearly identical.
   - This is a second independent null for ensemble disagreement as an epistemic signal on EAGLE heads, after E12.
5. **Fallback check.** On requests routed to an expert, MoE-FL − FROZEN is +0.007 [−0.001, +0.016].

### Follow-ups

- **Full-information spawning plus Hedge selection.** Build the bank without labels, by spawning when every expert's full-information loss on a batch is worse than the trunk's, then select with Hedge. Its upside is capped at about +0.03.
- **Closing the online-to-offline gap of about 0.08.** Options: more steps per batch, a short offline consolidation pass every N batches, or distilling the online bank into one head.
