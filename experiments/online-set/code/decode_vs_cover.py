"""Item 7 mechanism check: does a prompt's accepted-length gap between two order-only heads track the
positions on that prompt where only one of them covers the target?

Per prompt and head pair (a, b), from the rescored probe (decode_order/<run>_probs.npz, same prompts in
the same order as the decode run):
  top-1 edge = share of positions where a's top-1 is y* and b's isn't, minus the reverse
  top-3 edge = same with top-3 coverage
Correlated (Pearson, over prompts x pairs) with accepted length a - b from real decoding. If order's
per-prompt speed differences come from the positions where heads differ, these should correlate.
Also reported over prompts where all 3 heads produced the same text.

CPU only. Usage: python decode_vs_cover.py --runs set_g_mixed4 ... --dir results/decode_order --meta-root results
"""

import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dir", default="results/decode_order")
    ap.add_argument("--meta-root", default="results")
    ap.add_argument("--out")
    args = ap.parse_args()
    lines = ["# Per-prompt speed gap between order heads vs where only one covers", "",
             "Pearson r over prompts × head pairs between the accepted-length gap (real decoding) and the "
             "per-prompt edge in top-1 / top-3 coverage on the replayed probe text.", "",
             "| Run | Domain | Prompts | r, top-1 edge | r, top-3 edge | r, top-1 edge (same-text prompts) |",
             "|---|---|---|---|---|---|"]
    for run in args.runs:
        z = np.load(os.path.join(args.dir, f"{run}_probs.npz"))
        meta = np.load(os.path.join(args.meta_root, run, "probe", "meta.npz"))
        sample = meta["sample"]
        if "domain" in meta:
            dom, names = meta["domain"], [str(n) for n in meta["domains"]]
        else:
            dom, names = meta["spider"].astype(int), ["gsm8k", "spider"]
        y, top = z["y"], z["top3"][1:]
        t1, c3 = top[:, :, 0] == y, (top == y[None, :, None]).any(-1)
        rec = defaultdict(dict)
        for l in open(os.path.join(args.dir, f"{run}.jsonl")):
            r = json.loads(l)
            rec[r["i"]][(r["head"], r["rep"])] = r
        n_samp = sample.max() + 1
        assert n_samp == len(rec), f"{run}: probe has {n_samp} samples, decode has {len(rec)} prompts"
        pdom = np.array([dom[sample == i][0] for i in range(n_samp)])
        rows = []                                  # (domain, same_text, gap, e1, e3)
        for i in range(n_samp):
            m = sample == i
            same = len({rec[i][(h, 0)]["out_hash"] for h in ("h1", "h2", "h3")}) == 1
            for a, b in itertools.combinations(range(3), 2):
                gap = rec[i][(f"h{a+1}", 0)]["accept_len"] - rec[i][(f"h{b+1}", 0)]["accept_len"]
                e1 = (t1[a, m] & ~t1[b, m]).mean() - (t1[b, m] & ~t1[a, m]).mean()
                e3 = (c3[a, m] & ~c3[b, m]).mean() - (c3[b, m] & ~c3[a, m]).mean()
                rows.append((pdom[i], same, gap, e1, e3))
        R = np.array([r[2:] for r in rows], dtype=float)
        D = np.array([r[0] for r in rows])
        S = np.array([r[1] for r in rows])
        for di, dn in list(enumerate(names)) + [(-1, "all")]:
            m = (D == di) if di >= 0 else np.ones(len(D), bool)
            r1 = np.corrcoef(R[m, 0], R[m, 1])[0, 1]
            r3 = np.corrcoef(R[m, 0], R[m, 2])[0, 1]
            ms = m & S
            rs = np.corrcoef(R[ms, 0], R[ms, 1])[0, 1] if ms.sum() > 5 else float("nan")
            lines.append(f"| {run} | {dn} | {m.sum() // 3} | {r1:.2f} | {r3:.2f} | {rs:.2f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
