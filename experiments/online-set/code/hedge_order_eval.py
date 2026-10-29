"""Does Hedge (Ens-EAGLE) lock onto the same head under a different data order?

For each hedge run (same settings, different --seed-offset): which head holds the most Hedge
weight per round, the first round from which one head keeps > 0.99 of the weight, and the
served head's probe top-1 / top-3 per domain. Across runs: pairwise top-1 disagreement of the
served heads on the probe (all positions, and positions where at least one is wrong).

Usage: python hedge_order_eval.py <results dir> --runs hedge hedge_s1 ... [--round 99] [--out f.md]
"""

import argparse
import itertools
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--round", type=int, default=99)
    ap.add_argument("--blocks", nargs="+", default=["0-49", "50-99"], help="round ranges for the lead table")
    ap.add_argument("--out")
    args = ap.parse_args()
    meta = np.load(os.path.join(args.root, args.runs[0], "probe", "meta.npz"))
    y = meta["y"]
    if "domain" in meta:
        dom, names = meta["domain"], [str(n) for n in meta["domains"]]
    else:                                           # runs before the domain index: spider flag only
        dom, names = meta["spider"].astype(int), ["gsm8k", "spider"]
    blocks = [tuple(map(int, b.split("-"))) for b in args.blocks]
    lines = [f"# Hedge under different data orders (served head at round {args.round})", "",
             "Heads 0/1/2 = lr ×1/×2/×4. Lead = rounds in which the head has the largest Hedge weight.", "",
             "| run | " + " | ".join(f"lead rounds {a}–{b} (h0/h1/h2)" for a, b in blocks)
             + " | locked (>0.99) from | final weights | " + " | ".join(f"{n} top-1 / top-3" for n in names) + " |",
             "|---|" + "---|" * (len(blocks) + 2 + len(names))]
    served = {}
    for r in args.runs:
        recs = [json.loads(l) for l in open(os.path.join(args.root, r, "rounds.jsonl")) if '"hedge_w_next"' in l]
        w = np.array([x["hedge_w_next"] for x in recs])
        lead = w.argmax(1)
        locked = next((t for t in range(len(w)) if (w[t:].max(1) > 0.99).all() and (lead[t:] == lead[t]).all()), None)
        top = np.load(os.path.join(args.root, r, "probe", f"round_{args.round:03d}.npz"))["top3"][0]
        served[r] = top[:, 0]
        cov = [f"{(top[dom == d, 0] == y[dom == d]).mean():.3f} / {(top[dom == d] == y[dom == d, None]).any(-1).mean():.3f}"
               for d in range(len(names))]
        leads = ["/".join(str(int((lead[a:b + 1] == k).sum())) for k in range(w.shape[1])) for a, b in blocks]
        lk = f"round {locked} (head {lead[locked]})" if locked is not None else "never"
        lines.append(f"| {r} | " + " | ".join(leads) + f" | {lk} | " + "/".join(f"{x:.2f}" for x in w[-1]) + " | "
                     + " | ".join(cov) + " |")
    lines += ["", "Served heads, pairwise top-1 disagreement on the probe (mean over pairs):", ""]
    for d, n in enumerate(names):
        m = dom == d
        pairs = list(itertools.combinations(served, 2))
        allp = np.mean([(served[a][m] != served[b][m]).mean() for a, b in pairs])
        wrong = m & np.any([served[r] != y for r in served], 0)
        wr = np.mean([(served[a][wrong] != served[b][wrong]).mean() for a, b in pairs])
        lines.append(f"- {n}: {allp:.3f} of positions; {wr:.3f} where at least one served head is wrong")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
