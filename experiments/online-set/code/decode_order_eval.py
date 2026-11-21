"""Queue item 7 read-out: does data order change real tree-decoding speed, per prompt?

Reads decode_order/<run>.jsonl (decode_order.py). Heads: start (before online training), h1..h3
(order-only), and h1 decoded a second time (rep 1) for timing noise. Per domain:
  - mean accepted length and tokens/s per head
  - per prompt: sd of accepted length across h1..h3, vs |h1 rep0 - h1 rep1| (same head twice),
    vs sd across prompts; share of prompts where h1..h3 differ by more than 0.1 / 0.25 tokens/step
  - paired bootstrap (over prompts) 95% CI of each order-head pair's mean accepted-length gap
  - share of prompts where h1..h3 produce identical text (greedy is lossless up to fp16 ties),
    and the per-prompt sd restricted to those prompts
CPU only. Usage: python decode_order_eval.py <run.jsonl ...> [--out f.md]
"""

import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    lines = ["# Real tree decoding across data orders (EAGLE-1, 26-node tree, greedy, final heads)", "",
             "Accepted length = tokens per target forward pass. `start` = the checkpoint before online training; "
             "h1–h3 differ only in data order; `h1 again` = h1 decoded a second time (timing noise).", ""]
    for fn in args.files:
        rec = defaultdict(dict)                    # prompt -> (head, rep) -> row
        for l in open(fn):
            r = json.loads(l)
            rec[r["i"]][(r["head"], r["rep"])] = r
        keys = [("start", 0), ("h1", 0), ("h2", 0), ("h3", 0), ("h1", 1)]
        full = [i for i in sorted(rec) if all(k in rec[i] for k in keys)]
        doms = sorted({rec[i][keys[0]]["domain"] for i in full})
        run = os.path.basename(fn).replace(".jsonl", "")
        lines += [f"## {run} ({len(full)} prompts)", ""]
        hdr = ["Prompts", "Acc. len start / h1 / h2 / h3", "Tok/s start / h1 / h2 / h3",
               "Per-prompt sd across orders", "Same head twice (abs diff)", "Sd across prompts",
               "Orders differ > 0.1 / > 0.25", "Same text (h1–h3)", "Sd across orders, same-text prompts"]
        lines += ["| Domain | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
        ci_lines = []
        for d in doms + ["all"]:
            ps = [i for i in full if d == "all" or rec[i][keys[0]]["domain"] == d]
            A = np.array([[rec[i][k]["accept_len"] for k in keys] for i in ps])     # prompts x 5
            T = np.array([[rec[i][k]["tok_s"] for k in keys] for i in ps])
            same = np.array([len({rec[i][(h, 0)]["out_hash"] for h in ("h1", "h2", "h3")}) == 1 for i in ps])
            o = A[:, 1:4]
            sd_o = o.std(1, ddof=1)
            rng_o = o.max(1) - o.min(1)
            lines.append(f"| {d} | {len(ps)} | " + " / ".join(f"{v:.2f}" for v in A[:, :4].mean(0)) + " | "
                         + " / ".join(f"{v:.0f}" for v in T[:, :4].mean(0)) + f" | {sd_o.mean():.3f} | "
                         f"{np.abs(A[:, 1] - A[:, 4]).mean():.3f} | {o.mean(1).std(ddof=1):.3f} | "
                         f"{(rng_o > 0.1).mean():.2f} / {(rng_o > 0.25).mean():.2f} | {same.mean():.2f} | "
                         f"{sd_o[same].mean() if same.any() else float('nan'):.3f} |")
            for a, b in itertools.combinations(range(3), 2):
                g = o[:, a] - o[:, b]
                bs = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(args.boot)])
                ci_lines.append(f"| {d} | h{a+1} − h{b+1} | {g.mean():+.3f} | [{np.percentile(bs, 2.5):+.3f}, "
                                f"{np.percentile(bs, 97.5):+.3f}] |")
        lines += ["", "Mean accepted-length gap between order heads, paired bootstrap over prompts:", "",
                  "| Domain | Pair | Gap | 95% CI |", "|---|---|---|---|"] + ci_lines + [""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
