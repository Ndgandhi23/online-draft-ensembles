"""Why is order-induced multiplicity real but unusable? Which-token vs which-tokens-covered.

Heads that differ only in data order (the `set` arm: same lr, own shuffle seeds, never interact).
On the held-out probe, at the given rounds, per domain:
  - top-1: each head's accuracy and pairwise disagreement (which token each head predicts)
  - top-3: each head's coverage, and pairwise "cover disagreement": one head's top-3 has the
    target and the other's doesn't (which tokens any of them cover)
  - of the positions where two heads' top-1 differ: share where both top-3s cover the target,
    neither does, or only one does (only the last can change what verification accepts)
  - budget-3 sets: one head's top-3 vs the union of the 3 heads' top-1s
  - per prompt: a teacher-forced proxy for accepted length (mean run of consecutive top-1 hits
    from each position, capped at depth 5) per head, and how much it varies across heads vs
    across prompts

Usage: python order_coverage.py <results dir> --runs set set_g_mixed4 ... [--rounds 75 99] [--out f.md]
"""

import argparse
import itertools
import os

import numpy as np


def run_len(hit, sample, depth=5):
    """Mean over positions of the number of consecutive top-1 hits starting there (within a prompt)."""
    out = np.zeros(len(hit))
    nxt = 0
    for i in range(len(hit) - 1, -1, -1):
        if i + 1 < len(hit) and sample[i + 1] != sample[i]:
            nxt = 0
        nxt = nxt + 1 if hit[i] else 0
        out[i] = min(nxt, depth)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--rounds", nargs=2, type=int, default=[75, 99])
    ap.add_argument("--out")
    args = ap.parse_args()
    rounds = range(args.rounds[0], args.rounds[1] + 1)
    lines = [f"# Order-only heads: which token vs which tokens covered (probe, rounds {args.rounds[0]}–{args.rounds[1]})", ""]
    for r in args.runs:
        meta = np.load(os.path.join(args.root, r, "probe", "meta.npz"))
        y, sample = meta["y"], meta["sample"]
        if "domain" in meta:
            dom, names = meta["domain"], [str(n) for n in meta["domains"]]
        else:
            dom, names = meta["spider"].astype(int), ["gsm8k", "spider"]
        acc = {}
        for t in rounds:
            top = np.load(os.path.join(args.root, r, "probe", f"round_{t:03d}.npz"))["top3"]
            n = top.shape[0]
            t1, c3 = top[:, :, 0] == y, (top == y[None, :, None]).any(-1)
            pairs = list(itertools.combinations(range(n), 2))
            al = np.array([run_len(t1[k], sample) for k in range(n)])
            for d in range(len(names)):
                m = dom == d
                v = acc.setdefault(d, {})
                add = lambda k, x: v.setdefault(k, []).append(x)
                add("top-1 acc (per head)", [t1[k][m].mean() for k in range(n)])
                add("top-3 coverage (per head)", [c3[k][m].mean() for k in range(n)])
                diff = [m & (top[a, :, 0] != top[b, :, 0]) for a, b in pairs]
                add("top-1 disagreement", np.mean([x.sum() / m.sum() for x in diff]))
                add("top-3 cover disagreement", np.mean([(m & (c3[a] != c3[b])).sum() / m.sum() for a, b in pairs]))
                add("  of top-1 disagreements: both top-3 cover", np.mean([(x & c3[a] & c3[b]).sum() / x.sum() for x, (a, b) in zip(diff, pairs)]))
                add("  of top-1 disagreements: neither covers", np.mean([(x & ~c3[a] & ~c3[b]).sum() / x.sum() for x, (a, b) in zip(diff, pairs)]))
                add("  of top-1 disagreements: only one covers", np.mean([(x & (c3[a] != c3[b])).sum() / x.sum() for x, (a, b) in zip(diff, pairs)]))
                add("union of 3 heads' top-1 (budget 3)", t1[:, m].any(0).mean())
                add("union of 3 heads' top-3 (budget up to 9)", c3[:, m].any(0).mean())
                ps = np.unique(sample[m])
                per = np.array([[al[k][sample == p].mean() for p in ps] for k in range(n)])   # heads x prompts
                add("accepted-length proxy (per head)", per.mean(1).tolist())
                add("per-prompt proxy: sd across heads (mean over prompts)", per.std(0, ddof=1).mean())
                add("per-prompt proxy: sd across prompts", per.mean(0).std(ddof=1))
                add("per-prompt proxy: share of prompts where heads differ by > 0.1", (per.max(0) - per.min(0) > 0.1).mean())
        lines.append(f"## {r} ({n} heads)")
        lines.append("")
        lines.append("| | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for k in acc[0]:
            cells = []
            for d in range(len(names)):
                x = np.array(acc[d][k])
                cells.append(" / ".join(f"{v:.3f}" for v in x.mean(0)) if x.ndim > 1 else f"{x.mean():.3f}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
