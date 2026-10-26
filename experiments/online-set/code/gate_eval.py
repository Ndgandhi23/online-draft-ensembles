"""Mixed-stream gate: do domain specialists beat one head on mixed traffic?

Reads probe files of a `labeled` run (heads = one per domain, then one trained on all rows)
and, optionally, a `set` run on the same stream. Per probe domain and block of rounds, all
with 3 draft slots:
  single     the all-rows head, top-3 (same seed and data as a single head)
  spec       served by label: the request's domain head, top-3 (oracle routing)
  set        3 independent heads, distinct slots (head k takes its best token not yet taken)
  <name>     a deeper single head (--big name=dir, e.g. L4 = 4 layers, the equal-capacity
             baseline for D specialists), top-3
plus top-1 for single and spec, and the warm-up head (init) for reference.

Usage: python gate_eval.py <labeled run dir> [--set <set run dir>] [--big L2=<dir> L4=<dir>]
"""

import argparse
import glob
import os

import numpy as np

BLOCKS = [(0, 9), (10, 49), (50, 99), (75, 99)]


def distinct_cover(top3, y):
    picks = []
    for k in range(top3.shape[0]):
        free = np.ones(top3[k].shape, dtype=bool)
        for p in picks:
            free &= top3[k] != p[:, None]
        picks.append(np.take_along_axis(top3[k], free.argmax(-1)[:, None], -1)[:, 0])
    return np.stack([p == y for p in picks]).any(0)


def rounds(d):
    return {int(os.path.basename(f)[6:9]): f for f in sorted(glob.glob(f"{d}/probe/round_*.npz"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labeled")
    ap.add_argument("--set")
    ap.add_argument("--big", nargs="*", default=[], help="name=dir of deeper single-head runs")
    args = ap.parse_args()
    meta = np.load(f"{args.labeled}/probe/meta.npz")
    y, dom, names = meta["y"], meta["domain"], [str(n) for n in meta["domains"]]
    D = len(names)
    init = np.load(f"{args.labeled}/probe/init.npz")["top3"][-1]
    init3 = (init == y[:, None]).any(-1)
    lab, st = rounds(args.labeled), rounds(args.set) if args.set else {}
    big = {n: rounds(d) for n, d in (b.split("=", 1) for b in args.big)}
    res = {}                                            # (round, metric) -> per-position bool
    for t, f in lab.items():
        top = np.load(f)["top3"]                        # [D + 1, P, 3]
        spec = top[dom, np.arange(len(y))]              # the request's domain head
        res[t, "single_top1"] = top[D, :, 0] == y
        res[t, "spec_top1"] = spec[:, 0] == y
        res[t, "single_top3"] = (top[D] == y[:, None]).any(-1)
        res[t, "spec_top3"] = (spec == y[:, None]).any(-1)
        if t in st:
            res[t, "set_cover3"] = distinct_cover(np.load(st[t])["top3"], y)
        for n, r in big.items():
            if t in r:
                res[t, f"{n}_top3"] = (np.load(r[t])["top3"][0] == y[:, None]).any(-1)
    metrics = (["single_top1", "spec_top1", "single_top3", "spec_top3"] + (["set_cover3"] if st else [])
               + [f"{n}_top3" for n in big])
    lines = [f"# Mixed-stream gate ({len(lab)} rounds; domains {', '.join(names)})", "",
             "Warm-up head top-3: " + ", ".join(f"{n} {init3[dom == d].mean():.3f}" for d, n in enumerate(names)), ""]
    for d, n in enumerate(names):
        m = dom == d
        lines += [f"## {n} ({m.sum()} positions)", "", "| rounds | " + " | ".join(metrics) + " | spec − single (top-3) |",
                  "|---|" + "---|" * (len(metrics) + 1)]
        for lo, hi in BLOCKS:
            ts = [t for t in lab if lo <= t <= hi]
            if not ts:
                continue
            v = {k: np.mean([res[t, k][m].mean() for t in ts if (t, k) in res] or [np.nan]) for k in metrics}
            lines.append(f"| {lo}–{hi} | " + " | ".join(f"{v[k]:.4f}" for k in metrics)
                         + f" | {v['spec_top3'] - v['single_top3']:+.4f} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.labeled, "gate.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
