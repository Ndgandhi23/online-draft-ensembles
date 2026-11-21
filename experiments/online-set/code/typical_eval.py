"""Queue item 10 read-out: under Medusa typical acceptance (lossy), does data order change speed or output?

Reads decode_order/<run>_typical.jsonl (decode_order.py --verify typical) and, for comparison, the greedy
decode_order/<run>.jsonl. Heads: start, h1..h3 (order-only), h1 again (rep 1, determinism check). Per domain:
  - mean accepted length per head, typical vs greedy (order heads averaged)
  - per prompt: sd of accepted length across h1..h3; |h1 - h1 again|
  - share of prompts where h1..h3 produce different text, typical vs greedy; median first position
    where two order heads' outputs diverge
  - quality: target log-prob per emitted token (T = 1) per head; per-prompt sd across orders
  - paired bootstrap 95% CIs for order-head gaps in accepted length and log-prob per token
CPU only. Usage: python typical_eval.py --runs set set_g_mixed4 set_g_hard --dir results/decode_order [--out f.md]
"""

import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np

KEYS = [("start", 0), ("h1", 0), ("h2", 0), ("h3", 0), ("h1", 1)]


def load(fn):
    rec = defaultdict(dict)
    for l in open(fn):
        r = json.loads(l)
        rec[r["i"]][(r["head"], r["rep"])] = r
    return rec


def first_div(a, b):
    n = min(len(a), len(b))
    for k in range(n):
        if a[k] != b[k]:
            return k
    return n if len(a) != len(b) else None


def ci(g, rng, boot):
    bs = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(boot)])
    return f"{g.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dir", default="results/decode_order")
    ap.add_argument("--tag", default="_typical")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    lines = ["# Tree decoding with typical acceptance across data orders (EAGLE-1, 26-node tree, final heads)", "",
             "Medusa typical acceptance, bonus token greedy. Accepted length = tokens per target pass. "
             "Log-prob = target's mean log-prob (T = 1) of the emitted tokens.", ""]
    for run in args.runs:
        ty = load(os.path.join(args.dir, f"{run}{args.tag}.jsonl"))
        gp = os.path.join(args.dir, f"{run}.jsonl")
        gr = load(gp) if os.path.exists(gp) else {}
        full = [i for i in sorted(ty) if all(k in ty[i] for k in KEYS)]
        r0 = ty[full[0]][KEYS[0]]
        doms = sorted({ty[i][KEYS[0]]["domain"] for i in full})
        lines += [f"## {run} ({len(full)} prompts; T {r0['temp']}, eps {r0['eps']}, alpha {r0['alpha']})", ""]
        hdr = ["Prompts", "Acc. len start / h1 / h2 / h3", "Greedy acc. len (h mean)", "Per-prompt sd across orders",
               "Same head twice", "Text differs across orders, typical / greedy", "Median first divergence (tokens)",
               "Log-prob/token start / h1 / h2 / h3", "Per-prompt sd of log-prob/token"]
        lines += ["| Domain | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
        ci_lines = []
        for d in doms + ["all"]:
            ps = [i for i in full if d == "all" or ty[i][KEYS[0]]["domain"] == d]
            A = np.array([[ty[i][k]["accept_len"] for k in KEYS] for i in ps])
            L = np.array([[ty[i][k]["lp_sum"] / max(ty[i][k]["lp_n"], 1) for k in KEYS] for i in ps])
            diff_t = np.mean([len({ty[i][(h, 0)]["out_hash"] for h in ("h1", "h2", "h3")}) > 1 for i in ps])
            gps = [i for i in ps if i in gr and all((h, 0) in gr[i] for h in ("h1", "h2", "h3"))]
            diff_g = np.mean([len({gr[i][(h, 0)]["out_hash"] for h in ("h1", "h2", "h3")}) > 1 for i in gps]) if gps else np.nan
            acc_g = np.mean([np.mean([gr[i][(h, 0)]["accept_len"] for h in ("h1", "h2", "h3")]) for i in gps]) if gps else np.nan
            fd = [first_div(ty[i][(f"h{a+1}", 0)]["gen"], ty[i][(f"h{b+1}", 0)]["gen"])
                  for i in ps for a, b in itertools.combinations(range(3), 2)]
            fd = [x for x in fd if x is not None]
            lines.append(
                f"| {d} | {len(ps)} | " + " / ".join(f"{v:.2f}" for v in A[:, :4].mean(0)) + f" | {acc_g:.2f} | "
                f"{A[:, 1:4].std(1, ddof=1).mean():.3f} | {np.abs(A[:, 1] - A[:, 4]).mean():.3f} | "
                f"{diff_t:.2f} / {diff_g:.2f} | {np.median(fd) if fd else float('nan'):.0f} | "
                + " / ".join(f"{v:.3f}" for v in L[:, :4].mean(0)) + f" | {L[:, 1:4].std(1, ddof=1).mean():.3f} |")
            for a, b in itertools.combinations(range(3), 2):
                ci_lines.append(f"| {d} | h{a+1} − h{b+1} | {ci(A[:, 1+a] - A[:, 1+b], rng, args.boot)} | "
                                f"{ci(L[:, 1+a] - L[:, 1+b], rng, args.boot)} |")
        lines += ["", "Order-head gaps, paired bootstrap over prompts (95% CI):", "",
                  "| Domain | Pair | Accepted length | Log-prob/token |", "|---|---|---|---|"] + ci_lines + [""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
