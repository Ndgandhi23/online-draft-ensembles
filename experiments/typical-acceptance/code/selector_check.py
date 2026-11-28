"""Lossless selector check (CPU only): can anything use the per-prompt speed differences between heads?

Greedy rows of the sweep (lossless, output = the target's). Speed = tokens per target forward pass
(accepted draft tokens + 1 per step). Heads h1-h3 (same run, different training seed / shuffle).
Per run x prompt set:
  oracle       mean over prompts of the fastest head's speed minus the 3 heads' mean: the most a
               per-prompt selector could gain (an upper bound; it also picks up noise)
  split-half   each generation split at half its tokens. Pick the head fastest on the first half and
               score it on the second half, minus the 3 heads' second-half mean: what a selector that
               watches the first half gets. Compared with the second-half oracle. Also the correlation of
               per-prompt centred speeds (head minus the 3 heads' mean) between the two halves.
  repeat       probe sets decode h1 twice; the two runs are identical (greedy is deterministic), so the
               repeat can't serve as a noise floor, and none is reported.
Prompts with fewer than --min-tok tokens for any head are dropped. 95% bootstrap CIs over prompts.
Usage: python selector_check.py --dir results/raw --out results/selector_check.md
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HEADS = ["h1", "h2", "h3"]


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def boot_ratio(num, den, rng, n=2000):
    """mean(num) / mean(den) with a paired bootstrap over prompts."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    bs = []
    for _ in range(n):
        j = rng.integers(0, len(num), len(num))
        bs.append(num[j].mean() / den[j].mean())
    return num.mean() / den.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def halves(steps):
    """Speed (tokens/step) on the first and second half of the generated tokens."""
    t = np.array([s["acc"] + 1 for s in steps], float)
    c = np.cumsum(t)
    k = int(np.searchsorted(c, c[-1] / 2)) + 1
    a, b = t[:k], t[k:]
    return t.mean(), a.mean(), (b.mean() if len(b) else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/raw")
    ap.add_argument("--out")
    ap.add_argument("--min-tok", type=int, default=64)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rng_r = np.random.default_rng(1)   # separate stream so the other columns' CIs are unchanged
    fr = lambda t: f"{100 * t[0]:.0f}% [{100 * t[1]:.0f}, {100 * t[2]:.0f}]"

    L = ["# Lossless selector check", "",
         "Greedy (lossless) rows of the sweep. Speed = tokens per target forward pass. Heads h1–h3. "
         "Oracle = fastest head per prompt minus the 3 heads' mean. Split-half = pick the fastest head on the first "
         "half of the tokens, score it on the second half (minus the 3 heads' second-half mean). r = correlation of "
         "per-prompt centred speeds between halves. Realizable fraction = split-half selector gain / second-half "
         "oracle gain (paired bootstrap): the share of the per-prompt headroom a real selector captures. "
         "Values in tokens/step, 95% bootstrap CI.", "",
         "| Run | Prompts | n | Mean speed | Oracle gain (whole) | Oracle gain (2nd half) | "
         "Split-half selector gain | r between halves | Realizable fraction |",
         "|---|---|---|---|---|---|---|---|---|"]
    pooled = defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(args.dir, "set*_greedy.jsonl"))):
        m = re.match(r"(set(?:_g_mixed4|_g_hard)?)_(probe|gsm8k_test500|humaneval|mbppplus)_greedy\.jsonl$",
                     os.path.basename(fn))
        if not m:
            continue
        R = defaultdict(dict)
        for l in open(fn):
            r = json.loads(l)
            if r["rep"] == 0 and r["head"] in HEADS:
                R[r["i"]][r["head"]] = r
        whole, h1s, h2s = [], [], []
        for i, d in R.items():
            if len(d) < 3 or min(d[h]["new_tokens"] for h in HEADS) < args.min_tok:
                continue
            s = np.array([halves(d[h]["steps"]) for h in HEADS])        # [3, (whole, first, second)]
            if np.isnan(s[:, 2]).any():
                continue
            whole.append(s[:, 0]); h1s.append(s[:, 1]); h2s.append(s[:, 2])
        W, A, B = map(np.array, (whole, h1s, h2s))
        orc = W.max(1) - W.mean(1)
        orc2 = B.max(1) - B.mean(1)
        sel = B[np.arange(len(B)), A.argmax(1)] - B.mean(1)
        ca, cb = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
        r = np.corrcoef(ca.ravel(), cb.ravel())[0, 1]
        for k, v in (("orc", orc), ("orc2", orc2), ("sel", sel), ("mean", W.mean(1))):
            pooled[k] += list(v)
        pooled["ca"] += list(ca.ravel()); pooled["cb"] += list(cb.ravel())
        f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        L.append(f"| {m.group(1)} | {m.group(2)} | {len(W)} | {W.mean():.2f} | {f(boot(orc, rng))} | "
                 f"{f(boot(orc2, rng))} | {f(boot(sel, rng))} | {r:.2f} | {fr(boot_ratio(sel, orc2, rng_r))} |")
    f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    rp = np.corrcoef(pooled["ca"], pooled["cb"])[0, 1]
    L.append(f"| all | all | {len(pooled['orc'])} | {np.mean(pooled['mean']):.2f} | {f(boot(pooled['orc'], rng))} | "
             f"{f(boot(pooled['orc2'], rng))} | {f(boot(pooled['sel'], rng))} | {rp:.2f} | "
             f"{fr(boot_ratio(pooled['sel'], pooled['orc2'], rng_r))} |")
    text = "\n".join(L) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
