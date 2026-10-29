"""Recurring workloads: how much does one online head forget, and how much could a pool of
its own past snapshots win back?

Reads probe files of single-head runs on the recurring stream (make_recurring.py). Per probe
domain, top-3 coverage of:
  current   the head after round t (what online training serves)
  pool      the best snapshot from rounds <= t for that domain (oracle: picked on the probe,
            so an upper bound on what a snapshot pool with a perfect router could serve)
  init      the untrained warm-up head
Reported at the end of each block and averaged over the GSM8K return block (rounds 80-99).

Usage: python recurring_eval.py <run dir> ...
"""

import glob
import os
import sys

import numpy as np



def main():
    for d in sys.argv[1:]:
        meta = np.load(f"{d}/probe/meta.npz")
        y, dom, names = meta["y"], meta["domain"], [str(n) for n in meta["domains"]]
        cov = lambda f: (np.load(f)["top3"][0] == y[:, None]).any(-1)
        per = lambda c: np.array([c[dom == k].mean() for k in range(len(names))])
        init = per(cov(f"{d}/probe/init.npz"))
        files = {int(os.path.basename(f)[6:9]): f for f in glob.glob(f"{d}/probe/round_*.npz")}
        blocks = [(n, 20 * b, 20 * b + 19) for b, n in enumerate(names + names[:1])]   # make_recurring order
        cur = np.stack([per(cov(files[t])) for t in sorted(files)])       # [T, D]
        best = np.maximum.accumulate(np.vstack([init, cur]), 0)[1:]        # best snapshot so far, incl. init
        print(f"## {os.path.basename(d.rstrip('/'))} ({len(files)} rounds)\n")
        print("| after round | block | " + " | ".join(f"{n} current | {n} pool" for n in names) + " |")
        print("|---|---|" + "---|" * (2 * len(names)))
        print("| init | – | " + " | ".join(f"{v:.3f} | {v:.3f}" for v in init) + " |")
        for blk, lo, hi in blocks:
            if hi < len(cur):
                print(f"| {hi} | {blk} | " + " | ".join(f"{cur[hi, k]:.3f} | {best[hi, k]:.3f}" for k in range(len(names))) + " |")
        if len(cur) >= 100:
            g = 0
            print(f"\n{names[0]} return (rounds 80–99, mean): current {cur[80:100, g].mean():.3f}, "
                  f"pool {best[80:100, g].mean():.3f}, gap {best[80:100, g].mean() - cur[80:100, g].mean():+.3f}; "
                  f"first round back (80): current {cur[80, g]:.3f}, pool {best[80, g]:.3f}")
            gaps = best - cur
            print("Mean pool − current over all rounds: " + ", ".join(f"{n} {gaps[:, k].mean():+.3f}" for k, n in enumerate(names)))
        print()


if __name__ == "__main__":
    main()
