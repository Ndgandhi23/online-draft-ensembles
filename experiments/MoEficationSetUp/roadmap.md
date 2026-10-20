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
