"""A set of heads trained with different learning rates, served as one 3-slot set.

Set = the aggressive head's top-2, then the gentle head's best token not already in them.
Per seed (gentle+aggressive): a gentle run and an aggressive run on the same stream (run dir, or dir:head for a
multi-head run, e.g. labeled_g_hard:-1 for its all-rows head). Single-head baselines (e.g. a
middle learning rate, or equal training compute) are scored as top-3. Probe top-3 coverage
per domain, mean over the given rounds; across seeds: mean and min-max.

Usage: python lrset_eval.py <results dir> --pairs G+A G+A ... [--singles name=run ...] [--rounds 75 99]
"""

import argparse
import os

import numpy as np


def top3(root, spec, t):
    d, _, h = spec.partition(":")
    return np.load(os.path.join(root, d, "probe", f"round_{t:03d}.npz"))["top3"][int(h or 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--pairs", nargs="+", required=True, help="gentle+aggressive run specs, one pair per seed")
    ap.add_argument("--singles", nargs="*", default=[], help="name=run spec")
    ap.add_argument("--rounds", nargs=2, type=int, default=[75, 99])
    args = ap.parse_args()
    pairs = [p.split("+") for p in args.pairs]
    meta = np.load(os.path.join(args.root, pairs[0][0].split(":")[0], "probe", "meta.npz"))
    y, dom, names = meta["y"], meta["domain"], [str(n) for n in meta["domains"]]
    rounds = range(args.rounds[0], args.rounds[1] + 1)
    per_dom = lambda c: np.array([c[dom == k].mean() for k in range(len(names))])
    cover = lambda top: (top == y[:, None]).any(-1)

    def lrset(g, a):
        free = (g[:, :, None] != a[:, None, :2]).all(-1)
        third = np.take_along_axis(g, free.argmax(1)[:, None], 1)[:, 0]
        return (a[:, :2] == y[:, None]).any(-1) | (third == y)

    res = {"gentle": [], "aggressive": [], "set (aggressive top-2 + gentle 3rd)": []}
    for g, a in pairs:
        v = {k: [] for k in res}
        for t in rounds:
            G, A = top3(args.root, g, t), top3(args.root, a, t)
            v["gentle"].append(per_dom(cover(G)))
            v["aggressive"].append(per_dom(cover(A)))
            v["set (aggressive top-2 + gentle 3rd)"].append(per_dom(lrset(G, A)))
        for k in res:
            res[k].append(np.mean(v[k], 0))
    for s in args.singles:
        n, spec = s.split("=", 1)
        res[n] = [np.mean([per_dom(cover(top3(args.root, spec, t))) for t in rounds], 0)]
    gentle = np.mean(res["gentle"], 0)
    print(f"Rounds {args.rounds[0]}–{args.rounds[1]}, probe top-3, {len(pairs)} seed(s); mean [min–max over seeds]; "
          f"Δ = vs gentle (mean)\n")
    print("| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for k, v in res.items():
        v = np.array(v)
        cells = [f"{v[:, d].mean():.3f}" + (f" [{v[:, d].min():.3f}–{v[:, d].max():.3f}]" if len(v) > 1 else "")
                 + ("" if k == "gentle" else f" ({100 * (v[:, d].mean() - gentle[d]):+.1f})") for d in range(len(names))]
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
