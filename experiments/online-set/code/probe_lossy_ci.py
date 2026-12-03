"""Intervals for the lossy decomposition (probe_lossy.py outputs), CPU only.

For each run x domain x rule: omega (share of top-1 disagreements where exactly one head covers), delta_c, and
the paired change in omega and delta_c from the lossless (greedy) rule. Averaged over the 3 pairs of h1..h3.
95% block bootstrap: positions are resampled in contiguous blocks of --block positions (about one probe prompt),
since positions within a prompt are correlated and the npz keeps no prompt id.
Usage: python probe_lossy_ci.py --dir <probe_lossy dir> --out probe_lossy_ci.md
"""

import argparse
import glob
import math
import os

import numpy as np

RULES = ["greedy", "0.25", "0.09", "0.03", "0.01"]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def covers(top3, tp3, ent, y, rule):
    if rule == "greedy":
        acc = top3 == y[None, :, None]
    else:
        eps = float(rule)
        thr = np.minimum(eps, math.sqrt(eps) * np.exp(-ent))
        acc = tp3 > thr[None, :, None]
    return acc.any(-1)                                                          # [3, P]


def counts(top3, cov):
    """Per position, summed over pairs: top-1 disagreements, one-cover disagreements, cover differences."""
    a1 = top3[:, :, 0]
    dis = np.zeros(a1.shape[1]); one = np.zeros(a1.shape[1]); dc = np.zeros(a1.shape[1])
    for i, j in PAIRS:
        d = a1[i] != a1[j]
        x = cov[i] != cov[j]
        dis += d; one += d & x; dc += x
    return dis, one, dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--block", type=int, default=120)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    L = ["# Lossy decomposition with 95% block-bootstrap intervals", "",
         f"omega = share of top-1 disagreements where exactly one head's top-3 holds an accepted token; delta_c = share "
         f"of positions where coverage differs. Mean over the 3 pairs of h1-h3, final heads, held-out probe, first "
         f"draft position. Change = rule minus lossless (greedy), paired. Block bootstrap over contiguous blocks of "
         f"{a.block} positions, {a.boot} resamples.", "",
         "| Run | Domain | Rule | omega [95% CI] | change in omega [95% CI] | delta_c [95% CI] | change in delta_c [95% CI] |",
         "|---|---|---|---|---|---|---|"]
    for fn in sorted(glob.glob(os.path.join(a.dir, "*.npz"))):
        z = np.load(fn)
        run = os.path.basename(fn)[:-4]
        for dom in sorted(set(z["dom"].tolist())):
            m = z["dom"] == dom
            top3, tp3, ent, y = z["top3"][1:, m], z["tp3"][1:, m], z["ent"][m], z["y"][m]
            P = m.sum()
            nb = math.ceil(P / a.block)
            starts = np.arange(nb) * a.block
            stats = {}
            for rule in RULES:
                stats[rule] = counts(top3, covers(top3, tp3, ent, y, rule))
            # block sums
            def bsum(v):
                return np.add.reduceat(v, starts)
            B = {r: [bsum(v) for v in stats[r]] for r in RULES}
            idx = rng.integers(0, nb, (a.boot, nb))
            g = B["greedy"]
            om_g = g[1][idx].sum(1) / np.maximum(g[0][idx].sum(1), 1)
            dc_g = g[2][idx].sum(1) / (3 * P)
            for rule in RULES:
                b = B[rule]
                om = b[1].sum() / max(b[0].sum(), 1); dc = b[2].sum() / (3 * P)
                om_b = b[1][idx].sum(1) / np.maximum(b[0][idx].sum(1), 1)
                dc_b = b[2][idx].sum(1) / (3 * P)
                om0 = g[1].sum() / max(g[0].sum(), 1); dc0 = g[2].sum() / (3 * P)
                f = lambda v, lo_hi: f"{v:.3f} [{lo_hi[0]:.3f}, {lo_hi[1]:.3f}]"
                fs = lambda v, lo_hi: f"{v:+.3f} [{lo_hi[0]:+.3f}, {lo_hi[1]:+.3f}]"
                ch = "–" if rule == "greedy" else fs(om - om0, q(om_b - om_g))
                chd = "–" if rule == "greedy" else fs(dc - dc0, q(dc_b - dc_g))
                L.append(f"| {run} | {dom} | {'lossless' if rule == 'greedy' else 'eps ' + rule} | "
                         f"{f(om, q(om_b))} | {ch} | {f(dc, q(dc_b))} | {chd} |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
