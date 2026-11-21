"""Queue item 9: are "neither covers" positions the tokens every head finds hard?

For the 3 order-only heads of a `set` run, on the held-out probe at the given rounds, take each pair
of heads and the positions where their top-1 picks differ. Split those into both-cover / neither /
only-one (top-3 contains the target's greedy token y*). For each group, report:
  - mean q(y*) per head (probability the head puts on y*), and the lowest of the 3 heads
  - share of positions where the third head (not in the pair) also misses y* in its top-3
  - share where the start checkpoint (init.npz, before any online training) also missed
  - how common y* is: share of y* among the 100 most frequent target tokens in the probe
  - share where y* is a byte token (ids 3-258 in the Llama tokenizer: <0x00>..<0xFF>)
Reference row: all positions.

CPU only; reads results/<run>/probe/{meta,init,round_XXX}.npz.
Usage: python neither_cover.py <results dir> --runs set set_g_mixed4 set_g_hard [--rounds 90 99] [--out f.md]
"""

import argparse
import itertools
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--rounds", nargs=2, type=int, default=[90, 99])
    ap.add_argument("--out")
    args = ap.parse_args()
    rounds = range(args.rounds[0], args.rounds[1] + 1)
    lines = [f"# Neither-cover positions: hard for every head? (probe, rounds {args.rounds[0]}–{args.rounds[1]})", "",
             "Positions where two order-only heads pick different top-1 tokens, split by whether each head's top-3 "
             "covers the target's token y*. Means over head pairs and rounds. `All` = every probe position.", ""]
    cols = ["q(y*), mean of 3 heads", "q(y*), lowest head", "3rd head also misses (top-3)",
            "start head missed (top-3)", "y* in 100 most common", "y* is a byte token"]
    for r in args.runs:
        d = os.path.join(args.root, r, "probe")
        meta = np.load(os.path.join(d, "meta.npz"))
        y, sample = meta["y"], meta["sample"]
        if "domain" in meta:
            dom, names = meta["domain"], [str(n) for n in meta["domains"]]
        else:
            dom, names = meta["spider"].astype(int), ["gsm8k", "spider"]
        init = np.load(os.path.join(d, "init.npz"))["top3"]
        init_c3 = (init[-1] == y[:, None]).any(-1)        # one head before training (all identical at init)
        vals, cnts = np.unique(y, return_counts=True)
        common = np.isin(y, vals[np.argsort(-cnts)[:100]])
        byte = (y >= 3) & (y <= 258)
        acc = {}                                           # (domain, group) -> list of per-(round, pair) rows
        for t in rounds:
            z = np.load(os.path.join(d, f"round_{t:03d}.npz"))
            top, qy = z["top3"], z["qy"].astype(np.float32)
            n = top.shape[0]
            t1, c3 = top[:, :, 0], (top == y[None, :, None]).any(-1)
            for a, b in itertools.combinations(range(n), 2):
                rest = [k for k in range(n) if k not in (a, b)]
                diff = t1[a] != t1[b]
                groups = {"both cover": diff & c3[a] & c3[b], "neither covers": diff & ~c3[a] & ~c3[b],
                          "only one covers": diff & (c3[a] != c3[b]), "All": np.ones_like(diff)}
                for di, dn in enumerate(names):
                    m = dom == di
                    for g, gm in groups.items():
                        sel = gm & m
                        if sel.sum() == 0:
                            continue
                        row = [qy[:, sel].mean(), qy[:, sel].min(0).mean(),
                               (~c3[rest][:, sel].any(0)).mean() if rest else np.nan,
                               (~init_c3[sel]).mean(), common[sel].mean(), byte[sel].mean(), sel.mean() / m.mean()]
                        acc.setdefault((dn, g), []).append(row)
        lines += [f"## {r}", "", "| Domain | Group | Share of positions | " + " | ".join(cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        for dn in names:
            for g in ["both cover", "neither covers", "only one covers", "All"]:
                if (dn, g) not in acc:
                    continue
                x = np.nanmean(np.array(acc[(dn, g)]), 0)
                lines.append(f"| {dn} | {g} | {x[-1]:.3f} | " + " | ".join(f"{v:.3f}" for v in x[:-1]) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
