"""Main v2 run analysis: GSM8K (rounds 1-49) then Spider (rounds 50-99).

For each phase: are the five students a usable Rashomon set (equally good,
different from the floors, lasting), and what does the domain switch do to it?

Accuracy confound: when all five students match the teacher they cannot
disagree, so overall disagreement falls whenever accuracy rises. Every
"is the set shrinking / widening" comparison is therefore also made on the
positions where at least one student is wrong, and stratified by k = number of
students that match the teacher.

usage: python v2_main_analysis.py <run_dir> [n_students=5] [switch_round=50]
"""

import csv
import json
import os
import sys

import numpy as np

run = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SW = int(sys.argv[3]) if len(sys.argv) > 3 else 50
S = [f"set{i+1}" for i in range(N)]
rows = {int(r["round"]): r for r in csv.DictReader(open(os.path.join(run, "rounds.csv")))}
T = sorted(rows)
f = lambda t, k: float(rows[t][k])
summ = lambda t: json.load(open(os.path.join(run, "measure", f"round_{t:04d}_summary.json")))
scal = lambda t: np.load(os.path.join(run, "measure", "tokens", f"round_{t:04d}_scalars.npz"))

PHASES = {"GSM8K": [t for t in T if 1 <= t < SW], "Spider": [t for t in T if t >= SW]}
TRANSIENT = 5  # first rounds after the switch, reported but kept out of the Spider steady state


def series(ts, key):
    return np.array([f(t, key) for t in ts])


def acc(ts):
    return np.array([[f(t, f"acc_top1_{s}_mean") for s in S] for t in ts])


def kl(ts):
    return np.array([[summ(t)[f"kl_target_from_{s}_mean"] for s in S] for t in ts])


def pooled(ts):
    """Concatenate per-position arrays over rounds: k (students right), pairwise ambiguity, pairwise JSD."""
    K, A, J = [], [], []
    for t in ts:
        z = scal(t)
        K.append(sum(z[f"acc_top1_{s}"].astype(int) for s in S))
        A.append(z["ambiguity_pairmean_set"])
        J.append(z["discrepancy_pairmean_set"])
    return np.concatenate(K), np.concatenate(A), np.concatenate(J)


print(f"run {run}: {len(T)} rounds, switch at round {SW}\n")

for name, ts in PHASES.items():
    steady = ts[TRANSIENT:] if name == "Spider" else ts
    a, k_ = acc(steady), kl(steady)
    gap = 100 * (a.max(1) - a.min(1))
    W = 5
    klw = np.array([k_[max(0, i - W + 1): i + 1].mean(0) for i in range(len(steady))])
    rel = klw.max(1) / klw.min(1) - 1
    amb, jsd = series(steady, "ambiguity_pairmean_set_mean"), series(steady, "discrepancy_pairmean_set_mean")
    amb_n, jsd_n = series(steady, "ambiguity_pairmean_noise_mean"), series(steady, "discrepancy_pairmean_noise_mean")
    ctrl_a, ctrl_j = series(ts, "ambiguity_ctrl_mean"), series(ts, "jsd_ctrl_mean")
    lab = f"rounds {steady[0]}-{steady[-1]}" + (f" (rounds {ts[0]}-{ts[TRANSIENT-1]} = switch transient, excluded)" if name == "Spider" else "")
    print(f"=============== {name}: {lab}")
    print("-- equally good")
    print(f"A  acceptance gap: mean {gap.mean():.2f} pts, median {np.median(gap):.2f}, max {gap.max():.2f} (round {steady[gap.argmax()]})")
    print("   rounds with all within 1/2/5 pts: " + " / ".join(f"{np.mean(gap <= x):.0%}" for x in (1, 2, 5)))
    print(f"B  5-round windowed KL gap best->worst: mean {rel.mean():.1%}, max {rel.max():.1%}; within 1/2/5%: "
          + " / ".join(f"{np.mean(rel <= x):.0%}" for x in (0.01, 0.02, 0.05)))
    print(f"C  mean acceptance per student: {np.round(a.mean(0), 3).tolist()}; times best: {np.bincount(a.argmax(1), minlength=N).tolist()}")
    print("-- different from the floors")
    print(f"same-seed control over whole phase: max ambiguity {ctrl_a.max():.4f}, max |JSD| {np.abs(ctrl_j).max():.1e}")
    r = jsd / jsd_n
    print(f"pairwise JSD / noise JSD: median {np.median(r):.0f}x, min {r.min():.0f}x (round {steady[r.argmin()]})")
    ra = amb / np.maximum(amb_n, 1e-9)
    print(f"pairwise ambiguity / noise ambiguity: median {np.median(ra):.1f}x, min {ra.min():.1f}x")
    print("-- lasting (last 20 rounds of the phase, positions where >=1 student is wrong)")
    last = steady[-20:]
    per_round = []
    for t in last:
        kk, aa, _ = pooled([t])
        per_round.append(aa[kk < N].mean())
    per_round = np.array(per_round)
    sl, ic = np.polyfit(last, per_round, 1)
    res = per_round - (sl * np.array(last) + ic)
    se = np.sqrt(res.var(ddof=2) / ((np.array(last) - np.mean(last)) ** 2).sum())
    print(f"ambiguity on not-all-right positions: mean {per_round.mean():.4f}, trend {10*sl:+.4f} per 10 rounds (SE {10*se:.4f})")
    print()

print("=============== accuracy split, 10-round blocks")
print("rounds   acc    all-right  amb(all)  amb|not-all-right  amb|all-wrong  amb|mixed  JSD|not-all-right")
blocks = [(1, 9), (10, 19), (20, 29), (30, 39), (40, 49), (SW, SW + TRANSIENT - 1), (SW + TRANSIENT, 64), (65, 74), (75, 84), (85, 94), (95, 99)]
bstats = {}
for lo, hi in blocks:
    ts = [t for t in T if lo <= t <= hi]
    kk, aa, jj = pooled(ts)
    m = kk < N
    bstats[(lo, hi)] = (kk, aa, jj)
    print(f"{lo:2d}-{hi:2d}   {acc(ts).mean():.3f}  {np.mean(kk == N):.3f}      {aa.mean():.4f}    {aa[m].mean():.4f}             "
          f"{aa[kk == 0].mean():.4f}         {aa[(kk > 0) & m].mean():.4f}     {jj[m].mean():.2e}")

print("\n=============== switch: before (rounds 40-49) vs after (rounds 90-99), matched on k")
pre = pooled(range(40, 50))
post = pooled(range(90, 100))
print(f"mean acceptance: before {acc(range(40, 50)).mean():.3f}, after {acc(range(90, 100)).mean():.3f}")
print("k students right   share before  share after   ambiguity before  ambiguity after   JSD before  JSD after")
for k in range(N + 1):
    b, a_ = pre[0] == k, post[0] == k
    print(f"k={k}                {b.mean():.3f}         {a_.mean():.3f}        {pre[1][b].mean():.4f}            {post[1][a_].mean():.4f}           "
          f"{pre[2][b].mean():.2e}    {post[2][a_].mean():.2e}")
# reweight the after-switch strata to the before-switch mix of k: disagreement at identical accuracy structure
w = np.array([np.mean(pre[0] == k) for k in range(N + 1)])
amb_post_rw = sum(w[k] * post[1][post[0] == k].mean() for k in range(N + 1) if (post[0] == k).any())
jsd_post_rw = sum(w[k] * post[2][post[0] == k].mean() for k in range(N + 1) if (post[0] == k).any())
print(f"\noverall ambiguity: before {pre[1].mean():.4f}, after {post[1].mean():.4f}, after reweighted to before's k-mix {amb_post_rw:.4f}")
print(f"overall pairwise JSD: before {pre[2].mean():.2e}, after {post[2].mean():.2e}, after reweighted {jsd_post_rw:.2e}")

acc_len = series(T, "eval_mean_accept_len")
print(f"\nserved accept length (head 1): round 0 {acc_len[0]:.2f}, rounds 40-49 {acc_len[40:50].mean():.2f}, round 50 {acc_len[50]:.2f}, rounds 90-99 {acc_len[90:100].mean():.2f}")
