"""Read-out for lossless speculative sampling across seed heads (CPU only).

Inputs in --dir: <run>_<set>_sample_seed<k>.jsonl (decode_tasks.py --verify sample) and their .scores.jsonl,
plus target_<set>_sample.scores.jsonl (target alone, sampling at T = 0.7, from sample_seeds.py).
Lossless sampling: every head's output distribution is the target's at T, so accuracy should match the
target-alone rate for every head. With one sampling seed shared by all heads, how often do the heads'
answers differ (head flips), compared with one head across sampling seeds (seed flips)?

Per run x prompt set:
  accuracy     start / h1 / h2 / h3, mean over seeds; target alone, mean over its 3 seeds
  head flips   share of problems where h1-h3 (same seed) aren't all right or all wrong; mean over seeds
  seed flips   same, for one head across the 3 seeds; mean over h1-h3; and target alone across seeds
  same text    share of prompts where h1-h3 write identical text at the same seed
  speed        tokens per target forward pass, start / h1 / h2 / h3
95% bootstrap CIs over problems. Usage: python sample_eval.py --dir results/raw --out results/sample.md
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ORDER = ["h1", "h2", "h3"]
HEADS = ["start"] + ORDER
SEED_FILE = {"probe": "probe_gsm8k", "gsm8k_test500": "gsm8k_test500", "humaneval": "humaneval",
             "mbppplus": "mbppplus"}


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def ci(t):
    return f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/raw")
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    groups = defaultdict(dict)                      # (run, set) -> seed -> decode file
    for fn in sorted(glob.glob(os.path.join(args.dir, "set*_sample_seed*.jsonl"))):
        m = re.match(r"(set(?:_g_mixed4|_g_hard)?)_(probe|gsm8k_test500|humaneval|mbppplus)_sample_seed(\d+)\.jsonl$",
                     os.path.basename(fn))
        if m:
            groups[(m.group(1), m.group(2))][int(m.group(3))] = fn

    L = ["# Lossless speculative sampling across seed heads", "",
         "Vicuna-7B-v1.3, EAGLE-1 tree rejection sampling at T = 0.7 (bonus-token temperature fixed), 3 sampling "
         "seeds shared by all heads. Head flips = h1–h3 at the same seed not all right or all wrong (mean over "
         "seeds). Seed flips = one head across the 3 seeds (mean over h1–h3). Target alone = Vicuna sampling "
         "without a draft. GSM8K: correct; code: EvalPlus base tests. 95% bootstrap CIs over problems.", "",
         "| Run | Prompts | n | Seeds | Accuracy start / h1 / h2 / h3 (%) | Target alone (%) | Head flips (%) | "
         "Seed flips, heads (%) | Seed flips, target alone (%) | Same text h1–h3 | Speed start / h1 / h2 / h3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (run, ps), by in sorted(groups.items()):
        metric = "correct" if ps in ("probe", "gsm8k_test500") else "base_pass"
        C, T, S = {}, defaultdict(dict), defaultdict(dict)       # C[(seed, id, head)]; T[id][seed] target; S speed
        same, speed = [], defaultdict(list)
        for k, fn in by.items():
            sfn = fn.replace(".jsonl", ".scores.jsonl")
            if not os.path.exists(sfn):
                continue
            for l in open(sfn):
                s = json.loads(l)
                if s["rep"] == 0 and metric in s:
                    C[(k, s["id"], s["head"])] = s[metric]
            R = defaultdict(dict)
            for l in open(fn):
                r = json.loads(l)
                if r["rep"] == 0:
                    R[r["id"]][r["head"]] = r
            for i, d in R.items():
                if all(h in d for h in HEADS):
                    same.append(len({d[h]["out_hash"] for h in ORDER}) == 1)
                    for h in HEADS:
                        speed[h].append(d[h]["accept_len"])
        seeds = sorted({k for k, _, _ in C})
        ids = sorted({i for _, i, _ in C if all((k, i, h) in C for k in seeds for h in HEADS)})
        if not ids:
            continue
        M = np.array([[[C[(k, i, h)] for h in HEADS] for k in seeds] for i in ids])   # [n, seeds, heads]
        acc = M.mean((0, 1))
        hf = (M[:, :, 1:].min(2) != M[:, :, 1:].max(2)).mean(1)                         # per problem, mean over seeds
        sf = (M[:, :, 1:].min(1) != M[:, :, 1:].max(1)).mean(1)                         # per problem, mean over heads
        tfn = os.path.join(args.dir, f"target_{SEED_FILE[ps]}_sample.scores.jsonl")
        tacc, tflip = "–", "–"
        if os.path.exists(tfn):
            for l in open(tfn):
                s = json.loads(l)
                if metric in s:
                    T[s["id"]][s["head"]] = s[metric]
            tids = [i for i in ids if i in T and len(T[i]) == 3]
            if tids:
                TM = np.array([[T[i][h] for h in sorted(T[i])] for i in tids])
                tacc = f"{100 * TM.mean():.1f}"
                tflip = ci(boot((TM.min(1) != TM.max(1)).astype(float), rng))
        L.append(f"| {run} | {ps} | {len(ids)} | {len(seeds)} | " + " / ".join(f"{100 * a:.1f}" for a in acc)
                 + f" | {tacc} | {ci(boot(hf, rng))} | {ci(boot(sf, rng))} | {tflip} | {np.mean(same):.2f} | "
                 + " / ".join(f"{np.mean(speed[h]):.2f}" for h in HEADS) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
