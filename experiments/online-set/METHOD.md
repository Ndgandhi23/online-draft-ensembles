# Verification-routed online training

A training rule for a set of online draft heads that keeps the set complementary instead of letting it homogenize. Written 2026-10-22.

## The problem

Online draft heads trained side by side form a Rashomon set: about equally good, but different (experiment v2). Existing online ensembles throw that set away. Ens-EAGLE merges the heads and weights them with Hedge, and by round ~10 it serves a single head.

Ganesh et al. 2026 ("Homogenization in Multi-Agent Systems", arXiv 2610.09824) name three ways a group of models homogenizes. Each has a draft-head version:

| Ganesh metric | What it means for draft heads | What it costs |
|---|---|---|
| **Conformity**: agents' scores converge | The heads' per-token predictions become the same | Extra heads add no new tree slots |
| **Polarization**: the group drifts to an extreme | All the weight or all the wins go to one head (Ens-EAGLE's Hedge reached 1.0 on one head) | The set collapses to one head |
| **Inertia**: the group stops changing | The served draft recovers slowly after a domain shift | Speed stays low after the shift |

There's also a fourth problem that pulls in the opposite direction from inertia:

| | | |
|---|---|---|
| **Churn**: updates break what used to work | Positions the draft got right before an update and wrong after | Speed lost to the update itself, and forgetting after a shift |

A single head can't have both low churn and low inertia. Changing fast breaks old positions, and changing slowly adapts late. That's the stability–plasticity tradeoff.

## The method

In speculative decoding, the target verifies every drafted token. With several heads in one tree, verification also reveals **which head's guess was accepted**, so every token comes with a free label saying which head was right.

Each verified token is routed:

1. **Some head's guess was accepted** → that head (the winner) gets the full training signal on the token. The other heads get a small weight α (default 0.1), so they stay usable drafters.
2. **No head's guess was accepted** → the token goes to the **explorer**: the head with the lowest recent win share. It gets the full signal; the rest get α.

Replaying a logged stream (as in our experiments), "accepted" means: among the three tree slots, the head whose pick equals the target's token. With several winners, the one with the highest probability on it wins.

## How each piece answers each metric

| Metric | Mechanism | Prediction |
|---|---|---|
| Conformity | Heads train mostly on the tokens they already win, so they specialize instead of fitting the same data | Variance across heads of q(y*) stays flat or grows; for the merge arm it is 0 |
| Polarization | The explorer rule hands every miss to the least-used head, which works like load balancing in a mixture of experts | Win shares stay spread; entropy of the win share stays well above 0 |
| Inertia | After a shift almost everything is a miss, so misses flow to the explorer, which adapts quickly to the new domain | The set's probe coverage on the new domain recovers in fewer rounds than one head's |
| Churn | The heads that win the old domain see few new-domain tokens at full weight, so they keep what they knew | Fewer negative flips on the fixed probe; less forgetting on the GSM8K probe after the switch to Spider |

The key claim: **routing decouples stability from plasticity.** One head moves fast (low inertia) while the others hold steady (low churn). A single head can't do both.

## How we test it

Fourth arm `routed` in `online_set.py`, same stream, recipe and probe as the other arms:

| Arm | What it tests |
|---|---|
| `set` | Rashomon set with no interaction (observation) |
| `merge` | Homogenizing interaction (Ens-EAGLE-style merge and recopy) |
| `single3x` | One head with equal training compute |
| `routed` | This method |

Measures on the fixed probe (`analyze_online.py`):
- coverage with 3 slots;
- negative flips (churn);
- GSM8K probe coverage after the switch (forgetting);
- rounds to recover on Spider (inertia);
- conformity, polarization (Ganesh's version, plus win-share entropy for routed) and inertia.

**It works if** `routed` beats `set` and `single3x` on post-shift coverage and churn, and its conformity and polarization stay away from the collapsed values.

## Risks

- **Collapse anyway.** One head may win almost everything in-domain, leaving the others as weak specialists. The explorer rule and α are the safeguards; win-share entropy will show it.
- **Weak specialists.** If heads train mostly on what they win, each one alone gets worse, which matters for multi-token drafting later.
- **Replay vs. live.** Here "accepted" is computed from logged target text, not live tree decoding. With greedy decoding the label is identical, but live acceptance also depends on earlier tokens in the tree.

## Prior-art status

| Piece | Status |
|---|---|
| Winner-take-all / multiple choice learning | Explored in ML and LMs (Guzman-Rivera 2012; LoRA-MCL; CONDOR), not for drafts |
| Load balancing across experts | Explored (mixture-of-experts routing losses) |
| Stability–plasticity tradeoff | Explored (continual learning) |
| Updating only the winning draft per token, online | **Open** per `prior-art/ensemble-speculative-decoding-landscape.md` ("What nobody has done") |
| Using verification outcomes as the routing signal | **Open**: not found in the sweeps |
| Homogenization metrics on draft models | **Open** |
