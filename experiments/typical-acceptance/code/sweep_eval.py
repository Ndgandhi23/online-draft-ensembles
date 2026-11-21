"""Read-out for the typical-acceptance sweep (CPU only).

Inputs in --dir: <run>_<set>_<setting>.jsonl from decode_tasks.py, their .scores.jsonl from score_tasks.py,
and target_<set>_sample.jsonl(.scores.jsonl) from sample_seeds.py (the seed baseline).
Settings: greedy, eps0.25, eps0.09, eps0.03, eps0.01.

Per run x prompt set x setting:
  speed   accepted length start / h1 / h2 / h3; per-prompt sd across h1-h3
  text    share of prompts where h1-h3 write different text; median first differing token
  tasks   accuracy (GSM8K) or pass@1 (code, EvalPlus base and plus) per head; paired bootstrap CI of the
          largest order-head gap; flip rate = share of prompts where h1-h3 aren't all right or all wrong,
          and the mean pairwise flip rate (share of prompts where two heads differ in correctness)
Seed baseline per prompt set: target-alone accuracy per seed and the same flip rates across seeds.
Usage: python sweep_eval.py --dir results/raw --out results/sweep.md
"""

import argparse
import glob
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np

SETTINGS = ["greedy", "eps0.25", "eps0.09", "eps0.03", "eps0.01"]
ORDER = ["h1", "h2", "h3"]


def load(fn):
    return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def boot_ci(x, rng, n=2000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    bs = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def first_div(a, b):
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def correctness(scores, metric):
    """(i, head) -> 0/1 for rep 0."""
    out = {}
    for s in scores:
        if s["rep"] != 0:
            continue
        if metric in s:
            out[(s["i"], s["head"])] = s[metric]
    return out


def flip_stats(C, prompts, heads, rng):
    """C: (i, head) -> 0/1. Returns accuracy per head, 3-way flip rate CI, mean pairwise flip, pair-gap CIs."""
    P = [i for i in prompts if all((i, h) in C for h in heads)]
    if not P:
        return None
    M = np.array([[C[(i, h)] for h in heads] for i in P])
    acc = M.mean(0)
    flip3 = boot_ci((M.min(1) != M.max(1)).astype(float), rng)
    pair = [(M[:, a] != M[:, b]).mean() for a, b in itertools.combinations(range(len(heads)), 2)]
    gaps = []
    for a, b in itertools.combinations(range(len(heads)), 2):
        gaps.append((heads[a], heads[b]) + boot_ci(M[:, a] - M[:, b], rng))
    return dict(n=len(P), acc=acc, flip3=flip3, pair=float(np.mean(pair)), gaps=gaps)


def fmt_ci(t, pct=True):
    m, lo, hi = t
    k = 100 if pct else 1
    return f"{k*m:.1f} [{k*lo:.1f}, {k*hi:.1f}]" if pct else f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/raw")
    ap.add_argument("--out")
    ap.add_argument("--exclude-ids", default="", help="comma list of task ids to drop (e.g. MBPP+ overlaps)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    excl = set(filter(None, args.exclude_ids.split(",")))
    L = ["# Typical-acceptance sweep across data orders", "",
         "Vicuna-7B-v1.3, EAGLE-1, 26-node tree, T = 0.7, extra token greedy. `start` = before online training; "
         "h1–h3 differ only in data order. Flip rate = share of prompts where h1–h3 aren't all right or all wrong "
         "(95% bootstrap CI). Pairwise = mean over the 3 pairs of the share of prompts where two heads differ in "
         "correctness.", ""]

    files = sorted(glob.glob(os.path.join(args.dir, "*.jsonl")))
    groups = defaultdict(dict)                      # (run, set) -> setting -> file
    for fn in files:
        b = os.path.basename(fn)
        if b.endswith(".scores.jsonl") or b.startswith("target_") or "_smoke" in b:
            continue
        m = re.match(r"(set(?:_g_mixed4|_g_hard)?)_(probe|gsm8k_test500|humaneval|mbppplus)_(\w+?(?:\.\d+)?)\.jsonl$", b)
        if m:
            groups[(m.group(1), m.group(2))][m.group(3)] = fn

    # speed and text
    L += ["## Speed and text", "",
          "| Run | Prompts | Setting | n | Acc. len start / h1 / h2 / h3 | Per-prompt sd across orders | Text differs (h1–h3) | Median first diff |",
          "|---|---|---|---|---|---|---|---|"]
    for (run, ps), by in sorted(groups.items()):
        for st in SETTINGS:
            if st not in by:
                continue
            rows = [r for r in load(by[st]) if r["rep"] == 0 and r["id"] not in excl]
            R = defaultdict(dict)
            for r in rows:
                R[r["i"]][r["head"]] = r
            P = [i for i in R if all(h in R[i] for h in ["start"] + ORDER)]
            if not P:
                continue
            A = np.array([[R[i][h]["accept_len"] for h in ["start"] + ORDER] for i in P])
            diff = np.mean([len({R[i][h]["out_hash"] for h in ORDER}) > 1 for i in P])
            fd = [first_div(R[i][a]["tok"], R[i][b]["tok"]) for i in P for a, b in itertools.combinations(ORDER, 2)]
            fd = [x for x in fd if x is not None]
            L.append(f"| {run} | {ps} | {st} | {len(P)} | " + " / ".join(f"{v:.2f}" for v in A.mean(0))
                     + f" | {A[:, 1:].std(1, ddof=1).mean():.3f} | {diff:.2f} | {np.median(fd) if fd else float('nan'):.0f} |")
    L.append("")

    # tasks
    L += ["## Task accuracy and flips", "",
          "| Run | Prompts | Metric | Setting | n | Accuracy start / h1 / h2 / h3 (%) | Flip rate h1–h3 (%) | Pairwise flip (%) | Largest order gap (pts) | Start − order mean (pts) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    seed_lines = []
    for (run, ps), by in sorted(groups.items()):
        metrics = ["correct"] if ps in ("probe", "gsm8k_test500") else ["base_pass", "plus_pass"]
        for metric in metrics:
            for st in SETTINGS:
                if st not in by:
                    continue
                S = [s for s in load(by[st].replace(".jsonl", ".scores.jsonl")) if s["id"] not in excl]
                if not S:
                    continue
                C = correctness(S, metric)
                prompts = sorted({i for i, _ in C})
                f = flip_stats(C, prompts, ORDER, rng)
                fs = flip_stats(C, prompts, ["start"] + ORDER, rng)
                if not f or not fs:
                    continue
                g = max(f["gaps"], key=lambda t: abs(t[2]))
                L.append(f"| {run} | {ps} | {metric} | {st} | {f['n']} | "
                         + " / ".join(f"{100*v:.1f}" for v in fs["acc"])
                         + f" | {fmt_ci(f['flip3'])} | {100*f['pair']:.1f} | {g[0]}−{g[1]} {100*g[2]:+.1f} [{100*g[3]:+.1f}, {100*g[4]:+.1f}] | "
                         f"{100*(fs['acc'][0] - fs['acc'][1:].mean()):+.1f} |")
    L.append("")

    # seed baseline
    L += ["## Seed baseline: target alone, sampling at T = 0.7, 3 seeds", "",
          "| Prompts | Metric | n | Accuracy seed 0 / 1 / 2 (%) | Flip rate across seeds (%) | Pairwise flip (%) |",
          "|---|---|---|---|---|---|"]
    for fn in sorted(glob.glob(os.path.join(args.dir, "target_*_sample.scores.jsonl"))):
        ps = os.path.basename(fn)[len("target_"):-len("_sample.scores.jsonl")]
        S = [s for s in load(fn) if s["id"] not in excl]
        metrics = ["correct"] if "gsm8k" in ps else ["base_pass", "plus_pass"]
        for metric in metrics:
            C = correctness(S, metric)
            seeds = sorted({h for _, h in C})
            f = flip_stats(C, sorted({i for i, _ in C}), seeds, rng)
            if f:
                L.append(f"| {ps} | {metric} | {f['n']} | " + " / ".join(f"{100*v:.1f}" for v in f["acc"])
                         + f" | {fmt_ci(f['flip3'])} | {100*f['pair']:.1f} |")
    L.append("")
    text = "\n".join(L)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
