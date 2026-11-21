"""Two follow-up read-outs on the typical-acceptance sweep (CPU only, scores files only).

1. Same problems? For each run x prompt set x setting: are the problems that flip across data orders
   (h1-h3 not all right or all wrong) the ones that also flip across seeds (target alone, T = 0.7)?
   Reports P(order flip | seed flip) vs P(order flip | seeds agree), the share of order flips that
   are also seed flips vs the seed flip rate (what independence would give), and a one-sided
   Fisher exact p-value.
2. Flip rate adjusted for accuracy. Raw flip rates are capped because the target solves few
   problems. Two versions:
   a. within group: flips among problems at least one of the 3 members gets right
      (= 1 - P(all 3 right | any right)); order heads vs seeds.
   b. common denominator: problems solved at least once by anything (any head, any setting, any
      seed) for that prompt set; same denominator for orders and seeds, paired bootstrap CI of
      order - seed.
Problems are joined on id. Metrics: correct (GSM8K), base_pass (code).
Usage: python flip_overlap.py --dir results/raw --out results/flip_overlap.md
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact

SETTINGS = ["greedy", "eps0.25", "eps0.09", "eps0.03", "eps0.01"]
ORDER = ["h1", "h2", "h3"]
SEEDS = ["seed0", "seed1", "seed2"]
SEED_FILE = {"probe": "probe_gsm8k", "gsm8k_test500": "gsm8k_test500", "humaneval": "humaneval",
             "mbppplus": "mbppplus"}


def load_scores(fn, metric):
    C = defaultdict(dict)
    for l in open(fn):
        s = json.loads(l)
        if s["rep"] == 0 and metric in s:
            C[s["id"]][s["head"]] = s[metric]
    return C


def flips(C, ids, heads):
    return np.array([len({C[i][h] for h in heads}) > 1 for i in ids])


def anyright(C, ids, heads):
    return np.array([max(C[i][h] for h in heads) == 1 for i in ids])


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pct(v):
    return f"{100 * v:.0f}" if v == v else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/raw")
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    groups = defaultdict(dict)
    for fn in sorted(glob.glob(os.path.join(args.dir, "set*.scores.jsonl"))):
        m = re.match(r"(set(?:_g_mixed4|_g_hard)?)_(probe|gsm8k_test500|humaneval|mbppplus)_(\S+)\.scores\.jsonl$",
                     os.path.basename(fn))
        if m:
            groups[(m.group(1), m.group(2))][m.group(3)] = fn

    T1 = ["## 1. Do orders and seeds flip the same problems?", "",
          "P(order flip | seeds flip) vs P(order flip | seeds agree). \"Order flips also seed flips\" is the share "
          "of order-flip problems that also flip across seeds; independence would put it at the seed flip rate. "
          "p = one-sided Fisher exact.", "",
          "| Run | Prompts | Setting | n | Order flips | Seed flips | P(order flip \\| seed flip) | "
          "P(order flip \\| seeds agree) | Order flips also seed flips (indep.) | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    T2 = ["## 2. Flip rate adjusted for accuracy", "",
          "Within group: flips among problems at least one of the 3 gets right. Common: flips among problems solved "
          "at least once by any head, setting or seed (same denominator for orders and seeds); order − seed with "
          "paired 95% bootstrap CI.", "",
          "| Run | Prompts | Setting | Within group: orders / seeds (%) | Common n | Common: orders / seeds (%) | "
          "Order − seed (pts) |",
          "|---|---|---|---|---|---|---|"]
    pooled = defaultdict(lambda: np.zeros((2, 2), int))   # setting class -> [[order flip & seed flip, ...]]

    for (run, ps), by in sorted(groups.items()):
        metric = "correct" if ps in ("probe", "gsm8k_test500") else "base_pass"
        sfn = os.path.join(args.dir, f"target_{SEED_FILE[ps]}_sample.scores.jsonl")
        if not os.path.exists(sfn):
            continue
        Cs = load_scores(sfn, metric)
        Cset = {st: load_scores(by[st], metric) for st in SETTINGS if st in by}
        ids = sorted(i for i in Cs if all(h in Cs[i] for h in SEEDS)
                     and all(i in C and all(h in C[i] for h in ["start"] + ORDER) for C in Cset.values()))
        if not ids:
            continue
        solved = np.array([any(Cs[i][h] for h in SEEDS) or any(C[i][h] for C in Cset.values() for h in ["start"] + ORDER)
                           for i in ids])
        sf = flips(Cs, ids, SEEDS)
        s_any = anyright(Cs, ids, SEEDS)
        for st in SETTINGS:
            if st not in Cset:
                continue
            C = Cset[st]
            of = flips(C, ids, ORDER)
            tab = np.array([[np.sum(of & sf), np.sum(of & ~sf)], [np.sum(~of & sf), np.sum(~of & ~sf)]])
            pooled["greedy" if st == "greedy" else "typical"] += tab
            p = fisher_exact(tab, alternative="greater")[1] if of.any() else float("nan")
            a = of[sf].mean() if sf.any() else float("nan")
            b = of[~sf].mean() if (~sf).any() else float("nan")
            share = sf[of].mean() if of.any() else float("nan")
            T1.append(f"| {run} | {ps} | {st} | {len(ids)} | {of.sum()} | {sf.sum()} | {pct(a)} | {pct(b)} | "
                      f"{pct(share)} ({pct(sf.mean())}) | {p:.2g} |")
            o_any = anyright(C, ids, ORDER)
            w_o = of[o_any].mean() if o_any.any() else float("nan")
            w_s = sf[s_any].mean()
            d = boot(of[solved].astype(float) - sf[solved].astype(float), rng)
            T2.append(f"| {run} | {ps} | {st} | {pct(w_o)} / {pct(w_s)} | {solved.sum()} | "
                      f"{pct(of[solved].mean())} / {pct(sf[solved].mean())} | "
                      f"{100 * d[0]:+.0f} [{100 * d[1]:+.0f}, {100 * d[2]:+.0f}] |")

    P = ["## Pooled over runs and prompt sets", "",
         "| Settings | Problem-settings | P(order flip \\| seed flip) | P(order flip \\| seeds agree) | Odds ratio | p |",
         "|---|---|---|---|---|---|"]
    for k, tab in pooled.items():
        orr, p = fisher_exact(tab, alternative="greater")
        P.append(f"| {k} | {tab.sum()} | {pct(tab[0, 0] / (tab[0, 0] + tab[1, 0]))} | "
                 f"{pct(tab[0, 1] / (tab[0, 1] + tab[1, 1]))} | {orr:.1f} | {p:.2g} |")
    P.append("")
    P.append("Pooled rows repeat problems across settings and runs, so the p-value is optimistic; "
             "per-row p-values above are the fair test.")

    L = ["# Flip overlap and accuracy-adjusted flips", "",
         "Follow-up to `sweep.md`. Orders = h1–h3 (same run, different data order); seeds = Vicuna-7B alone "
         "sampling at T = 0.7, 3 seeds, same problems. Metric: GSM8K correct, code EvalPlus base tests.", ""]
    text = "\n".join(L + T1 + [""] + P + [""] + T2) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
