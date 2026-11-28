# MoEfication experiment: roadmap and handoff

Status as of 2026-10-20. This file is the entry point for a fresh session. Design source of truth: `experiment1.md` (unchanged). This file records what was refined for local hardware, what is built, what was measured, and what to do next.

## Goal (one line)

Does pooling the candidates of K=3 forced-diverse routing passes through one MoE-fied EAGLE-1 FFN beat the top-N of one equally fine-tuned dense FFN, on the metric coverage@N (teacher greedy token in the candidate set)? Full question, routing modes (R1, R4), objectives (T1, T3) and baselines (B1, B3, B4) are in `experiment1.md`; they are implemented as written except where listed under "Refinements" below.

## Local-hardware refinements (RTX 5070, 12 GB; Windows; conda env `ai-tools` only)

1. **Teacher in 4-bit NF4** (about 4.3 GB) instead of fp16 (13.5 GB does not fit). The EAGLE head was trained against fp16 hidden states, so 4-bit is a mild distribution shift. Sanity check passed anyway: the public head gets **0.81 top-1** on this teacher's greedy tokens (EAGLE reports about 0.8).
2. **Cache the FFN input, train the FFN only on cached tensors.** Attention, `fc` and embeddings are frozen in every run, so per position the cache holds `ffn_in` (residual entering the FFN), `tgt` (teacher last hidden state h_{j+1}), `label` (argmax of lm_head(tgt)), `pid` (prompt id) and `ent` (teacher entropy). Training and eval then need no attention and no teacher, so every run is minutes, not hours.
3. **Single shared activation, masked per pass.** Neurons are permuted so expert e is the contiguous block `[e*688,(e+1)*688)`. `a = SiLU(W_gate n) * (W_up n)` is computed once; each pass masks groups before `W_down`. Same output as running only the selected experts. Not the deployment cost.
4. **Scaled data:** 1200 GSM8K train prompts (last 100 held out as val), 300 GSM8K test, 300 Spider dev; responses capped at 200 new tokens (design said all 7,473 train prompts). Spider prompt is `Write a SQL query for the database '<db_id>' that answers: <question>` (schema not included), a zero-shot domain-shift proxy.
5. **Noise floor changed.** Step 2's "Gumbel noise scaled to match R1's overlap" cannot match R1 (R1 overlap is 0 by construction), so the floor is `rand`: random disjoint routes, which carry no router information.
6. **beta scale defined.** T3 = T1 + beta * 0.1 * WTA, i.e. beta is relative to the soft-CE weight (0.1), otherwise the raw CE (about 1 to 2 nats) swamps T1 (about 0.01 to 0.05). WTA uses hard-label CE to the teacher greedy token (aligned with the coverage metric); the spare weight eps/(K-1) is shared over the other passes.
7. **R4 detail:** routing mass `u` accumulates the straight-through masks; lambda(h) = softplus(w·n + b) initialised near 2.1; straight-through gradient uses `topk * softmax(z)`.
8. **Step 1 router pretraining:** BCE on the oracle top-4 groups by activation energy (sum of squared activations per group), 300 steps; load-balance loss coefficient 0.01 in Step 1 only.
9. **Fair B1 budget:** B1 should get the same total epochs as S1 + the step-3 run (`--epochs 6` if S1 and the step-3 runs use 3 each).

## What is built (all in `code/`, all compile; none of 02/03 has run yet)

| File | Role |
|---|---|
| `01_cache.py` | 4-bit teacher greedy generation, batched right-padded teacher forward, frozen front-end (fc + RoPE attention), writes `cache/{train,gsm_test,spider}.pt`, `cache/lm_head.pt`, `cache/responses_*.jsonl` |
| `moe.py` | MoEfication (balanced k-means on co-activation), `MoEFFN` with routing modes `all` / `R0` / `R1` / `R4` / `rand`, EAGLE loss terms, WTA, load balance, `evaluate` (coverage@{1,2,4,8}, pooled round-robin, B3 average, per-pass top-1, unique hits, disagreement, expert overlap, lambda, entropy quartiles, rank of misses) |
| `02_run.py` | One arm per call: `--run B0 / B1 / S1 / A / G0..G3`; S1 does MoEfy, all-on-vs-dense check, router pretrain, fine-tune, saves `cache/ckpt/S1_s<seed>.pt`, and runs the Step 2 evals; A/G* load S1. Writes `results/<run>_s<seed>.json` and per-position hit `.npz` |
| `03_report.py` | Tables plus paired bootstrap over prompts vs B1, B3, B4 and the PASS/fail rule |

Verified: `pooled_cover` and `wta` hand-checked correct; B0 end to end on a 16-prompt smoke set; `01_cache.py` prompt/feature path.

## Measured so far (small smoke sample only; do not cite)

- B0 (public head, 16 prompts per set): top-1 0.811 / 0.814, coverage@2 0.898 / 0.913, coverage@4 **0.946 / 0.953**, coverage@8 0.979 / 0.976 (GSM8K / Spider).
- **Headroom warning (Step 0):** `1 - coverage@4` is already about 5 points for the untouched head, right at the design's stop threshold (under about 5 on both sets). A fine-tuned B1 will likely have less. Before spending effort on Steps 1 to 4, check Step 0 on the full eval sets. If headroom is thin at N=4, consider a co-primary headline at N=2 (headroom about 10 points) and state that choice before running Step 3.
- Performance findings (so nobody rediscovers them): decode is fast (about 0.04 s/step at batch 32 in isolation); the 4-bit teacher prefill must be batched; **VRAM near 12 GB makes the allocator thrash** (a single teacher forward went from 0.08 s to over 1 s). Keep generation batch at 24 with 200 new tokens, call `torch.cuda.empty_cache()` before featurizing, and do not run training while caching.

## State of the background job when this session ended

`python code/01_cache.py --n-train 1200 --n-gsm-test 300 --n-spider 300 --max-new 200 --bs 24` was running (about 336 of 1200 train prompts generated, roughly 45 s per batch of 24, whole job about 30 to 40 min). It was a child of the session and may have been killed. **Check `cache/` first.** The stale smoke copies of `train.pt`, `gsm_test.pt`, `spider.pt` were deleted on purpose, so real files exist only if the job finished. If they are missing, rerun the command above (it overwrites; nothing else depends on partial output). Large downloads already in `cache/` (gitignored): `vicuna/` (13.5 GB), `eagle_head/`.

## Update 2026-10-20 (Linux server; supersedes the hardware/state notes above)

- Runs now on a Linux server, RTX A5000 24 GB (GPU 7), conda env `osdPy` at `/common/users/djk255/conda_envs/osdPy` (torch 2.12.0+cu126). Launch detached like `logs/run_cache.sh`. The 4-bit teacher and bs 24 were kept for consistency.
- Step 1 done: `train.pt` 156,713 positions (1200 prompts), `gsm_test.pt` 39,275 (300), `spider.pt` 45,637 (300). Verified: no NaN/Inf; stored labels = fp16 argmax(lm_head(tgt)) with 100% agreement.
- B0 on the full eval sets (GSM8K / Spider): top-1 0.793 / 0.819, cov@2 0.893 / 0.911, cov@4 0.948 / 0.955, cov@8 0.977 / 0.976. Headroom 1 − cov@4 = 5.2 / 4.5 points (borderline). cov@4 by teacher-entropy quartile Q1→Q4: 0.992, 0.983, 0.954, 0.863 (GSM); 0.995, 0.988, 0.969, 0.867 (Spider).

### Pre-registered analysis (fixed 2026-10-20, before B1 was trained)

1. **Co-primary N = 2 and N = 4.** The success rule from `experiment1.md` (≥ B1 + 2 points, paired-bootstrap 95% CI over prompts excluding 0, ≥ B3, > B4) is applied at both N. N = 2 is the headline (headroom about 10 points vs about 5 at N = 4).
2. **Headline figure:** coverage@N for N = 1..8, one curve per method (B0, B1, B3, B4, R1_noretrain, rand floor, A, G0–G3), one panel per eval set. Descriptive; the pass rule uses only N = 2 and N = 4.
3. **Secondary (exploratory, not a pass criterion):** coverage@N by teacher-entropy quartile (cuts computed per eval set from the teacher's entropy, so identical across methods). Hypothesis H3: the pooled gain over B1 is largest in Q4 (highest teacher entropy) and about 0 in Q1. Report the Q4 gain vs B1 and vs B3 at N = 2 and N = 4 with the same paired bootstrap. If the Q4 gain is matched by B3, it comes from averaging, not from the set.
4. Caveat stated with every result: pooled candidates cost K = 3 FFN passes (the attention and fc parts are shared).

## Next steps (in order)

1. Finish caching (above). Sanity: `train.pt` has about 150k to 200k positions; `python code/02_run.py --run B0` should give top-1 near 0.8.
2. **Step 0 headroom:** B0 and B1 coverage@{1..8} and miss-rank on both eval sets. Apply the stop rule; decide the N=2 co-primary question here, before any Step 3 run.
3. `--run B1 --epochs 6`, then `--run S1 --epochs 3`. Check: `all_on_vs_dense_maxabs` is float-noise; S1 `R0_top4of16` vs B1; `moefy` oracle top-4 energy share (random would be 0.25). Stop-and-fix rule: all-on more than about 1 point of top-1 below B1.
4. Step 2 results come free from the S1 run (`R1_noretrain`, `rand_floor`): label the failure mode (garbage vs clones).
5. Step 3: `--run A`, `--run G0`, `G1`, `G2`, `G3` (3 epochs each, one seed). Step 4: second seed of the best arm (`--seed 1`, needs its own S1 seed).
6. `python code/03_report.py`; apply the frozen success table in `experiment1.md`; fill the `[Fill in v2 result.]` placeholder there from `../v2-data-order`.
7. If it passes, write `experimentv3-full.md` (referenced by the design but not in the repo). If it fails, record the cause using the "Reading a failure" table.

## Open risks

- Headroom (above). SiLU MoEfication loses signal at 4 of 16 experts; Step 1 fine-tune must recover it.
- 4-bit teacher; one seed plus one confirmation; GSM8K train subset is 1200 prompts; coverage@4 is a one-step upper bound on tree acceptance.
- `lr=5e-5`, `bs=512` are untuned defaults; tune on the val split (last 100 train prompts), never on test.
- The sequential-thinking MCP server the user added was not connected to the session in which this was built (needs a restart or `/mcp`); no work depended on it.

## Results and decisions, 2026-10-20 (B1, S1, Step 2)

- **B1** (6 epochs, 1.5 min). Coverage@1/2/4/8: GSM 0.822 / 0.915 / 0.963 / 0.984; Spider 0.794 / 0.900 / 0.949 / 0.976. Fine-tuning on GSM8K costs Spider quality (B0 Spider @1 0.819, @4 0.955), so Spider results are also reported against B0.
- **Step 0 gate (on B1):** headroom 1 − cov@4 is 3.75 (GSM) and 5.15 (Spider). It is not under 5 on both, so we proceed. Headroom at N = 2 is 8.5 / 10.05, which backs the N = 2 headline.
- **S1** (3 epochs). moefy oracle top-4 energy share 0.592 (random 0.25). all-on vs dense max|diff| 3e-5. Router top-4 overlap with the oracle 3.8/4. R0 (4 of 16) top-1: GSM 0.810 (−1.2 vs B1), Spider 0.719 (−7.5 vs B1).
- **Stop-and-fix rule fired:** all_on top-1 on GSM is 0.772 vs B1's 0.822. Cause: S1 trains only the 4-of-16 pass, so the experts learn to compensate for the missing 12 and all 16 together overshoot. This is not a bug, but it makes B4 a strawman.
- **Step 2 labels (S1):** R1_noretrain passes 2 and 3 reach top-1 0.59 / 0.48 (GSM), pooled is below single at N = 2 and 4, and unique hits are 1.7%. That is **garbage**: off-top routes can't stand alone untrained. rand_floor gives three equal weak passes (0.61).
- **Fix (S1b, tag `b`):** train T1 on the R0 pass plus T1 on the all-on pass (weight 1), 3 epochs, so the experts stay additive. Also diagnose the Spider loss with oracle routing (top-4 by true activation energy): if oracle routing recovers Spider, the router is at fault; otherwise the 4/16 sparsity is.
- **Selection rule (fixed before any Step 3 run; val split only):** use S1b if its all-on val top-1 is within 1 point of B1's val top-1 (0.8194) and its R0 val top-1 is within 0.5 points of S1's R0 val top-1 or above it. Otherwise use whichever has the higher R0 val top-1, and record that the gate failed. Step 3 (A, G0–G3) starts from the chosen checkpoint. No choice is made from test or Step 3 results.

## Outcome, 2026-10-20: the proof of concept FAILS (pre-registered rule)

- **Selection:** S1b was chosen by the val-only rule. All-on val top-1 0.8184 ≥ 0.8094; R0 0.8064 ≥ 0.8057.
- **Spider diagnosis:** oracle routing (true top-4 by activation energy) is no better than the learned router: Spider top-1 0.7145 vs R0 0.7192. The Spider loss is **4/16 SiLU sparsity, not the router**.
- **Step 3** (from S1b, 3 epochs, seed 0). Pooled coverage@2 / @4:
  - GSM: A .905/.955, G0 .906/.955, G1 .906/.956, G2 .906/.957, G3 .906/.957.
  - Spider: A .831/.905, G0–G3 about .840/.915.
  - B1: GSM .915/.963, Spider .900/.949.
- **Pass rule (N=2 and N=4):** every arm fails. Gain vs B1 is −0.5 to −1.0 points on GSM and −3 to −7 points on Spider, with the 95% CI entirely below 0. Pooled never beats B3, so averaging the passes does as well as the set. Step 4 (second seed) is skipped because nothing passed.
- **H3 refuted:** in the highest teacher-entropy quartile the gap to B1 is *larger* (GSM −1.2 to −1.9, Spider −7 to −11 points), and Q4 vs B3 is about 0.
- **Reasons for the failure** (rows of the "Reading a failure" table in experiment1.md):
  1. *Capacity handicap:* one 4-of-16 pass is below dense (top-1 −1.2 GSM, −7.5 Spider). The SiLU MoEfication risk was realised, and GSM-only fine-tuning does not recover Spider.
  2. *G arms are clones, "set reward too weak to keep routes apart":* expert overlap between passes 1 and 2 is 3.6/4. Per-pass top-1 is the same for every pass. Unique hits are 0.5–0.8%. λ is about 1 for every β from 0 to 4, and raising β barely raises disagreement (0.15 → 0.25).
  3. *A arm, "passes disagree, coverage no better than B1":* routes are disjoint, passes 2 and 3 are fair on GSM (top-1 .79 and .78), and disagreement is 0.51. Even so, pooled@2 is below B1's own top-2, so the other passes propose what one dense head ranks 2..N anyway.
- **Figures:**
  - `results/fig_headline.png`: B0, B1, A, best-G, B3, B4, noise floor; all positions and entropy Q4.
  - `results/fig_all_*.png`: every stage.
  - `results/coverage_curves.csv`.
- **Possible follow-ups.** These are new designs, not part of this proof, and must be pre-registered before running. Remove the sparsity handicap so that a set effect can be measured apart from capacity loss: (a) k = 8 of 16 experts per pass; (b) K small low-rank deltas (LoRA) on the full dense FFN, one per pass, trained with T3. In both, check first that per-pass top-1 is at least B1 − 0.5 points on val.
