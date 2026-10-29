"""Ens-EAGLE vs single heads on a block stream: served top-1 on each round before training on it.

Per run, position-weighted top-1 of the served head (head1: the Hedge-averaged head for hedge
runs, the head itself for single, head 1 for set) per block and overall; for hedge runs the
mean Hedge weight per block; for set runs the best head and the 3-head distinct-slot coverage.

Usage: python ens_compare.py <results dir> --runs hedge_... single_... [--blocks code:0-19 ...] [--out f.md]
"""

import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--blocks", nargs="+", default=["code:0-19", "math:20-39", "ende:40-59", "enzh:60-79", "code:80-99"])
    ap.add_argument("--out")
    args = ap.parse_args()
    blocks = [(b.split(":")[0], *map(int, b.split(":")[1].split("-"))) for b in args.blocks]
    lines = ["# Ens-EAGLE vs single heads: served top-1 on each round before training on it", "",
             "| run | " + " | ".join(f"{n} ({a}–{b})" for n, a, b in blocks) + " | all |",
             "|---|" + "---|" * (len(blocks) + 1)]
    extra = []
    for r in args.runs:
        R = [json.loads(l) for l in open(os.path.join(args.root, r, "rounds.jsonl"))]

        def avg(key, a=0, b=len(R) - 1):
            rs = R[a:b + 1]
            return sum(x[key] * x["positions"] for x in rs) / sum(x["positions"] for x in rs)

        lines.append(f"| {r} | " + " | ".join(f"{avg('head1_top1', a, b):.3f}" for _, a, b in blocks)
                     + f" | {avg('head1_top1'):.4f} |")
        if "hedge_w" in R[0]:
            w = [" / ".join(f"{sum(x['hedge_w'][i] for x in R[a:b + 1]) / (b - a + 1):.2f}" for i in range(len(R[0]["hedge_w"])))
                 for _, a, b in blocks]
            extra.append(f"- {r} mean Hedge weight per block (heads in lr order): " + "; ".join(w))
        if "cover_distinct" in R[0] and "hedge_w" not in R[0]:
            extra.append(f"- {r}: best head top-1 {avg('best_head_top1'):.4f}; head 1 top-3 {avg('head1_top3'):.4f}; "
                         f"3 heads, distinct slots {avg('cover_distinct'):.4f}")
    text = "\n".join(lines + [""] + extra)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
