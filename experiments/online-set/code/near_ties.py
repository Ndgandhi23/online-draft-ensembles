"""Queue item 8: are "both cover" disagreements near-ties?

Reads decode_order/<run>_probs.npz (probe_probs.py: each head's top-3 ids and probabilities; heads
start, h1, h2, h3). For each pair of order-only heads (h1..h3) and the positions where their top-1
picks differ, split by top-3 coverage of y* (both cover / neither / only one), and report per head:
  - margin: p(top-1) - p(top-2), the head's own confidence gap (near-tie if small)
  - swap: the other head's top-1 is this head's top-2 (the two heads rank the same two tokens in
    opposite order)
  - share with margin < 0.1
Reference row: all positions (margin of each head).

CPU only. Usage: python near_ties.py <probs.npz ...> --meta <probe/meta.npz ...> [--out f.md]
(one meta per probs file, same order)
"""

import argparse
import itertools
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probs", nargs="+")
    ap.add_argument("--meta", nargs="+", required=True)
    ap.add_argument("--tie", type=float, default=0.1)
    ap.add_argument("--out")
    args = ap.parse_args()
    lines = ["# Near-ties at top-1 disagreements between order-only heads (probe, final heads)", "",
             f"Margin = a head's p(top-1) − p(top-2). Swap = the other head's top-1 is this head's top-2. "
             f"Near-tie = margin < {args.tie}. Means over head pairs and both heads of each pair.", ""]
    for pf, mf in zip(args.probs, args.meta):
        z, meta = np.load(pf), np.load(mf)
        y = z["y"]
        # same positions; the target's greedy token can flip at ~0.05% of positions across GPUs (fp16)
        assert len(y) == len(meta["y"]) and (y == meta["y"]).mean() > 0.999, "probs and meta positions differ"
        if "domain" in meta:
            dom, names = meta["domain"], [str(n) for n in meta["domains"]]
        else:
            dom, names = meta["spider"].astype(int), ["gsm8k", "spider"]
        top, p3 = z["top3"][1:], z["p3"][1:].astype(np.float32)      # drop the start head
        c3 = (top == y[None, :, None]).any(-1)
        margin = p3[:, :, 0] - p3[:, :, 1]
        acc = {}
        for a, b in itertools.combinations(range(top.shape[0]), 2):
            diff = top[a, :, 0] != top[b, :, 0]
            groups = {"both cover": diff & c3[a] & c3[b], "neither covers": diff & ~c3[a] & ~c3[b],
                      "only one covers": diff & (c3[a] != c3[b]), "All": np.ones_like(diff)}
            for di, dn in enumerate(names):
                m = dom == di
                for g, gm in groups.items():
                    sel = gm & m
                    if not sel.any():
                        continue
                    for h, o in ((a, b), (b, a)):
                        swap = top[h, sel, 1] == top[o, sel, 0]
                        mg = margin[h, sel]
                        acc.setdefault((dn, g), []).append([sel.sum() / m.sum(), mg.mean(), np.median(mg),
                                                            (mg < args.tie).mean(), swap.mean()])
        run = os.path.basename(pf).replace("_probs.npz", "")
        lines += [f"## {run}", "", "| Domain | Group | Share of positions | Mean margin | Median margin | "
                  f"Near-tie (< {args.tie}) | Swap |", "|---|---|---|---|---|---|---|"]
        for dn in names:
            for g in ["both cover", "neither covers", "only one covers", "All"]:
                if (dn, g) in acc:
                    x = np.mean(np.array(acc[(dn, g)]), 0)
                    swap = f"{x[4]:.3f}" if g != "All" else "—"
                    lines.append(f"| {dn} | {g} | {x[0]:.3f} | {x[1]:.3f} | {x[2]:.3f} | {x[3]:.3f} | {swap} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
