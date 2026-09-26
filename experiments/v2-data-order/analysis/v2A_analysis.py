"""Run A analysis: is the order-only student set a usable Rashomon set?

Reads a v2 run directory (rounds.csv + measure/round_XXXX_summary.json +
measure/tokens/round_XXXX_scalars.npz) and prints:

  1. equal-goodness under definitions A (acceptance gap), B (windowed pre-train
     KL to the teacher) and C (no cutoff, spread only)
  2. difference against the floors (same-seed control, noise floor)
  3. persistence: last-20-round level and trend of pairwise ambiguity
  4. accuracy-conditioned disagreement: is the slow decline just students being
     right more often? Positions are split by k = number of students whose top
     token matches the teacher's. At k = 5 all students output the teacher's
     token, so pairwise ambiguity is 0 there by construction.

usage: python v2A_analysis.py <run_dir> [n_students=5]
"""

import csv
import json
import os
import sys
from itertools import combinations

import numpy as np

run = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
S = [f"set{i+1}" for i in range(N)]
rows = {int(r["round"]): r for r in csv.DictReader(open(os.path.join(run, "rounds.csv")))}
T = sorted(rows)
f = lambda r, k: float(r[k])


def summary(t):
    return json.load(open(os.path.join(run, "measure", f"round_{t:04d}_summary.json")))


def scalars(t):
    return np.load(os.path.join(run, "measure", "tokens", f"round_{t:04d}_scalars.npz"))


rounds = [t for t in T if t >= 1]  # round 0: students identical by construction
acc = np.array([[f(rows[t], f"acc_top1_{s}_mean") for s in S] for t in rounds])
kl = np.array([[summary(t)[f"kl_target_from_{s}_mean"] for s in S] for t in rounds])
amb = np.array([f(rows[t], "ambiguity_pairmean_set_mean") for t in rounds])
jsd = np.array([f(rows[t], "discrepancy_pairmean_set_mean") for t in rounds])
jsd_noise = np.array([f(rows[t], "discrepancy_pairmean_noise_mean") for t in rounds])
amb_noise = np.array([f(rows[t], "ambiguity_pairmean_noise_mean") for t in rounds])
amb_ctrl = np.array([f(rows[t], "ambiguity_ctrl_mean") for t in rounds])
jsd_ctrl = np.array([f(rows[t], "jsd_ctrl_mean") for t in rounds])
R = np.array(rounds)

print(f"run {run}: {len(T)} rounds, analysing rounds {rounds[0]}-{rounds[-1]}\n")

print("== 1. equally good")
gap_pts = 100 * (acc.max(1) - acc.min(1))
print(f"A  acceptance gap (points): mean {gap_pts.mean():.2f}, median {np.median(gap_pts):.2f}, max {gap_pts.max():.2f} (round {R[gap_pts.argmax()]})")
for x in (1, 2, 5):
    print(f"   rounds with all {N} within {x} pts of best: {np.mean(gap_pts <= x):.0%}")
W = 5
klw = np.array([kl[max(0, i - W + 1): i + 1].mean(0) for i in range(len(rounds))])
rel = klw.max(1) / klw.min(1) - 1
print(f"B  {W}-round windowed pre-train KL, relative gap best->worst: mean {rel.mean():.1%}, max {rel.max():.1%}")
for x in (0.01, 0.02, 0.05):
    print(f"   rounds with all {N} within {x:.0%} of best: {np.mean(rel <= x):.0%}")
print(f"C  per-student mean acceptance over all rounds: {np.round(acc.mean(0), 3).tolist()}")
print(f"   per-student mean pre-train KL: {np.round(kl.mean(0), 3).tolist()}")
best = acc.argmax(1)
print(f"   times each student was best: {np.bincount(best, minlength=N).tolist()}  (no fixed leader = no hidden ranking)")

print("\n== 2. different from the floors")
print(f"same-seed control: max ambiguity {amb_ctrl.max():.4f}, max |JSD| {np.abs(jsd_ctrl).max():.1e}")
ratio = jsd / jsd_noise
print(f"pairwise JSD / noise-floor JSD: first round {ratio[0]:.0f}x, last round {ratio[-1]:.0f}x, min {ratio.min():.0f}x")
print(f"pairwise ambiguity vs noise-floor ambiguity: set mean {amb.mean():.4f}, noise mean {amb_noise.mean():.5f}")

print("\n== 3. lasting (last 20 rounds)")
last = R >= R[-1] - 19
slope, icpt = np.polyfit(R[last], amb[last], 1)
resid = amb[last] - (slope * R[last] + icpt)
se = np.sqrt(resid.var(ddof=2) / ((R[last] - R[last].mean()) ** 2).sum())
print(f"pairwise ambiguity rounds {R[last][0]}-{R[-1]}: mean {amb[last].mean():.4f}, min {amb[last].min():.4f}")
print(f"trend: {10*slope:+.4f} per 10 rounds (SE {10*se:.4f}); at this rate it reaches 0 in ~{-amb[last][-1]/slope:.0f} more rounds" if slope < 0 else f"trend: {10*slope:+.4f} per 10 rounds (SE {10*se:.4f})")
for lo, hi in ((1, 9), (10, 19), (20, 29), (30, 39), (40, 49)):
    m = (R >= lo) & (R <= hi)
    print(f"   rounds {lo:2d}-{hi:2d}: pairwise ambiguity {amb[m].mean():.4f}, pairwise JSD {jsd[m].mean():.2e}, mean acceptance {acc[m].mean():.3f}")

print("\n== 4. is the decline just rising accuracy?")
pairs = list(combinations(range(N), 2))
print("rounds  share(all right)  share(all wrong)  amb | not all right  amb | all wrong  amb | mixed")
blocks = []
for lo, hi in ((1, 9), (10, 19), (20, 29), (30, 39), (40, 49)):
    ks, amb_pos = [], []
    for t in [t for t in rounds if lo <= t <= hi]:
        z = scalars(t)
        k = sum(z[f"acc_top1_{s}"].astype(int) for s in S)
        ks.append(k)
        amb_pos.append(z["ambiguity_pairmean_set"])
    k = np.concatenate(ks)
    a = np.concatenate(amb_pos)
    share_right, share_wrong = np.mean(k == N), np.mean(k == 0)
    na, aw, mx = a[k < N].mean(), a[k == 0].mean(), a[(k > 0) & (k < N)].mean()
    blocks.append((lo, hi, share_right, na))
    print(f"{lo:2d}-{hi:2d}    {share_right:.3f}             {share_wrong:.3f}             {na:.4f}               {aw:.4f}          {mx:.4f}")
(_, _, s0, a0), (_, _, s1, a1) = blocks[1], blocks[-1]
print(f"\ndecomposition, rounds 10-19 -> 40-49: overall = (1 - share all right) x ambiguity on the rest")
print(f"  observed:                   {(1-s0)*a0:.4f} -> {(1-s1)*a1:.4f}")
print(f"  if only accuracy changed:   {(1-s0)*a0:.4f} -> {(1-s1)*a0:.4f}")
print(f"  if only disagreement changed: {(1-s0)*a0:.4f} -> {(1-s0)*a1:.4f}")
