# Experiment 6: does draft diversity matter at depth? (multi-step acceptance length)

Pre-registered 2026-10-23, before any E6 result.

## Why

Every experiment so far measured **one-step** coverage, where the draft reads the teacher's true feature h_j. There, drafts trained differently miss the *same* tokens:

- E0: union gain at most 0.4.
- E3 seeds: about 0.
- E5r split-half: about 0.

The explanation: at depth 1, errors are fixed by the input, and every draft gets the same input.

In real EAGLE drafting, step d ≥ 2 reads the draft's **own predicted** feature ĥ. Errors there come from each draft's own feature-prediction mistakes, which are model-specific. So:

> **Hypothesis.** Complementarity between drafts, i.e. how much a second draft's guesses add beyond one draft's own top-N, **grows with depth**. Self-specialized or diverse drafts can then raise acceptance length (τ) even though they cannot raise one-step coverage.

τ is also the metric the EAGLE paper reports, so this compares directly with the original results.

## Simulator (greedy decoding, exact without running the teacher)

**Data.** The cached teacher-greedy sequences in `cache/views/{split}_Lfinal.pt` plus meta. Under greedy decoding, verifying a drafted token is exact: it is accepted iff it equals the cached teacher token at that position, given that the drafted prefix matched.

**Chain drafting** from each response position j, depth up to D = 6:

1. Step 1 input: the teacher feature h_j and the token x_{j+1}. Output: ĥ_{j+1}, and the token t_1 = argmax of lm_head(ĥ_{j+1}).
2. Step k input: ĥ_{j+k−1} and t_{k−1}.
3. Attention covers the teacher prefix through j, plus the draft's own earlier drafted positions.
4. τ_chain(j) = 1 + (number of leading drafted tokens equal to the teacher's).

**Tree drafting.** The EAGLE-1 static tree (about 26 nodes, top-k per depth as in the EAGLE code) is reproduced. τ_tree is the longest accepted root path plus 1.

**Reported metrics:**
- mean τ per set;
- per-depth conditional acceptance: P(step d correct | steps 1..d−1 correct).

## Drafts

| Draft | Description |
|---|---|
| B0 | public EAGLE head |
| D1b* | public head with the broad early-stopped FFN from E5r |
| SP4 | public head with the code-specialist FFN from E5r (self-discovered cluster) |
| SP1 | public head with the other surviving specialist FFN from E5r |
| E3 V_final s0/s1/s2 | full heads fine-tuned on GSM + Spider, if their checkpoints exist (domain-trained diversity) |

## Parts, hypotheses and rules

**E6a, validation (H6.1).** B0's τ_tree on MT-Bench is within ±15% of the EAGLE-1 paper's value for Vicuna-7B on MT-Bench (greedy). The teacher here is 4-bit and responses are capped at 200 tokens, so an exact match is not expected. If τ falls outside that band, the simulator is checked before E6b.

**E6b, complementarity by depth (H6.2).**
- For draft pairs (B0, X), with X in {D1b*, SP4, SP1, E3 V_final}, take positions where **both** drafts' chains matched the teacher through step d−1. The token context is then identical; only the drafts' own features differ.
- At step d, compute the filled union@2 (top1 ∪ top1, filled to 2) minus the better single draft's top-2.
- **Rule:** at d = 3 the union gain is ≥ +1 point with CI > 0, for at least one pair on at least 2 eval sets, **and** it is larger than the d = 1 gain for that pair.
- **Prior:** a modest increase with depth. Whether it reaches +1 is uncertain.

**E6c, multi-draft tree (H6.3), run only if H6.2 passes.**
- At equal tree node budget, split branches between B0 and the best partner X: each draft proposes the children at alternating ranks.
- Compare with B0's own tree of the same size.
- **Rule:** macro τ ≥ B0's τ + 0.10, with CI > 0.
- The second draft's cost is reported, along with a speedup estimate: τ / (1 + c · draft_cost), with c taken from the EAGLE paper's draft/target cost ratio.

**Statistics.** Paired bootstrap over prompts, 2000 resamples, 95% CI.

**Eval sets.** mtbench, humaneval, alpaca, cnndm, nq, gsm_test, spider, mbpp, plus sharegpt_val as a reference.

## Result (2026-10-23)

The simulator is validated against EAGLE; H6.2 fails, but the test was weak. Full tables: `results/e6_report.txt`. Figure: `results/fig_e6.png`.

### H6.1: PASS. The simulator reproduces the EAGLE-1 paper (Vicuna-7B, T=0)

The tree is `mc_sim_7b_63` from the EAGLE repo: 26 nodes including the root.

| Set | Drafting | Our τ | Paper τ |
|---|---|---|---|
| MT-Bench | tree | 3.71 | 3.94 |
| MT-Bench | chain | 3.09 | 3.20 |
| HumanEval | tree | 4.28 | 4.29 |
| GSM8K | tree | 3.88 | 4.00 |
| Alpaca | tree | 3.66 | 3.86 |

The small shortfall fits a 4-bit teacher and the 200-token cap. The simulator matches a naive implementation exactly (0 mismatches).

### B0 baseline

- Macro τ over the 8 eval sets: chain 3.19, tree 3.79.
- D1b*, SP4 and SP1 are all 0.01–0.02 lower.
- Chain acceptance at depth d, given that every earlier step was accepted, decays as the draft runs further on its own features. That decay is where the headroom is.

| Depth d | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Acceptance | 0.77 | 0.70 | 0.67 | 0.65 | 0.65 | 0.65 |

### H6.2: FAIL, with a caveat

The union@2 gain stays within ±0.15 points at every depth for every pair. But the partners were near-copies of B0: FFN-only fine-tunes, with top-1 disagreement of 7–12%. Complementarity at depth between *genuinely different* drafts remains untested.

E6c was skipped.

### Next: E7

The depth decay is what training-time-test (TTT) training fixes; HASS and EAGLE-3 both use it. E7 combines that with self-specialization: two heads trained jointly with TTT unrolling and a winner-take-all loss, so each head specializes on its own rollout errors.
