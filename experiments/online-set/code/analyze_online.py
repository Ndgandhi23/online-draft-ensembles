"""Churn, forgetting and homogenization on the fixed probe, per arm and round.

Reads <run>/probe/{meta,init,round_XXX}.npz written by online_set.py. Every arm is scored
with 3 draft slots:
  set       head k takes its best token not already taken (distinct slots)
  merge     heads are identical after each merge, so this is one head's top-3
  single3x  one head's top-3
  single    the set arm's head 1 alone, top-3 (same seed, deterministic training)
  hedge     the Hedge-weighted served head (saved first), top-3; plus 1 - max Hedge weight
  labeled   domain-labeled heads (GSM8K / Spider / all), distinct slots
For 3-head arms also each head's top-1 per domain: specialization shows as heads that are
best on different domains.

--suffix picks another run of the arms, e.g. --suffix _mixed for the mixed stream.

Per round and probe domain (GSM8K / Spider):
  cover3     share of probe positions where a slot holds the target's token
  top1       head 1's top-1 accuracy
  neg_flip   covered after round t-1, not after round t (churn of what is served)
  pos_flip   the reverse
For the set arm also Ganesh et al. 2026 metrics on per-position scores q_k(y*):
  conformity mean variance across heads; polarization mean distance of the heads' mean from
  {0, 1}; inertia mean |change of the heads' mean| from round t-1 to t.

Usage: python analyze_online.py <dir with the arm folders> [--pull]
"""

import argparse
import glob
import json
import os
import subprocess

import numpy as np

BLOCKS = [(0, 9), (10, 49), (50, 54), (55, 74), (75, 99)]


def slots(top3, y, mode):
    if mode == "distinct":
        picks = []
        for k in range(top3.shape[0]):
            free = np.ones(top3[k].shape, dtype=bool)
            for p in picks:
                free &= top3[k] != p[:, None]
            picks.append(np.take_along_axis(top3[k], free.argmax(-1)[:, None], -1)[:, 0])
        return np.stack([p == y for p in picks]).any(0)
    return (top3[0] == y[:, None]).any(-1)


def load_arm(d):
    meta = np.load(f"{d}/probe/meta.npz")
    files = [f"{d}/probe/init.npz"] + sorted(glob.glob(f"{d}/probe/round_*.npz"))
    return meta, [np.load(f) for f in files]


def series(meta, states, mode, head=None):
    y, spider = meta["y"], meta["spider"]
    rows, prev_cov, prev_m = [], None, None
    for t, z in enumerate(states):            # t = 0 is the warm-up head, t = r + 1 after round r
        top3, qy = z["top3"], z["qy"].astype(np.float32)
        if head is not None:
            top3, qy = top3[head:head + 1], qy[head:head + 1]
        cov = slots(top3, y, mode)
        top1 = top3[0, :, 0] == y
        r = {"state": t - 1}
        for name, msk in (("gsm", ~spider), ("spider", spider)):
            r[f"{name}_cover3"] = cov[msk].mean()
            r[f"{name}_top1"] = top1[msk].mean()
            if prev_cov is not None:
                r[f"{name}_neg_flip"] = (prev_cov & ~cov)[msk].mean()
                r[f"{name}_pos_flip"] = (~prev_cov & cov)[msk].mean()
            if qy.shape[0] > 1:
                for k in range(top3.shape[0]):
                    r[f"h{k+1}_{name}_top1"] = (top3[k, :, 0] == y)[msk].mean()
                m = qy.mean(0)
                r[f"{name}_conformity"] = qy.var(0)[msk].mean()
                r[f"{name}_polarization"] = np.minimum(m, 1 - m)[msk].mean()
                if prev_m is not None:
                    r[f"{name}_inertia"] = np.abs(m - prev_m)[msk].mean()
        prev_cov, prev_m = cov, (qy.mean(0) if qy.shape[0] > 1 else None)
        rows.append(r)
    return rows


def table(rows, keys):
    out = ["| rounds | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for lo, hi in BLOCKS:
        sel = [r for r in rows if lo <= r["state"] <= hi]
        if sel:
            out.append(f"| {lo}–{hi} | " + " | ".join(
                f"{np.mean([r[k] for r in sel if k in r]):.4f}" if any(k in r for r in sel) else "–" for k in keys) + " |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--pull", action="store_true", help="rsync from Amarel first")
    ap.add_argument("--suffix", default="", help="arm folder suffix, e.g. _mixed")
    args = ap.parse_args()
    if args.pull:
        subprocess.run(["rsync", "-a", "--exclude=*.bin", "amarel:/scratch/ndg53/onlinespec-rashomon/online_set/",
                        args.root + "/"], check=True)

    arms = {"set": ("set", "distinct", None), "single": ("set", "top3", 0),
            "merge": ("merge", "top3", 0), "single3x": ("single3x", "top3", 0),
            "routed": ("routed", "distinct", None), "hedge": ("hedge", "top3", 0),
            "labeled": ("labeled", "distinct", None)}
    lines = ["# Online set vs merge vs single head: probe results", "",
             "3 draft slots everywhere. Probe: 200 GSM8K + 200 Spider prompts never in the stream. "
             + ("Mixed stream: every round half GSM8K, half Spider." if "mixed" in args.suffix
                else "Rounds 0–49 GSM8K, 50–99 Spider."), ""]
    keys = ["gsm_cover3", "spider_cover3", "gsm_neg_flip", "spider_neg_flip", "gsm_top1", "spider_top1"]
    for name, (folder, mode, head) in arms.items():
        d = os.path.join(args.root, folder + args.suffix)
        if not os.path.exists(f"{d}/probe/meta.npz"):
            continue
        meta, states = load_arm(d)
        rows = series(meta, states, mode, head)
        if name == "hedge":
            with open(f"{d}/rounds.jsonl") as f:
                w = {r["round"]: r["hedge_w_next"] for r in map(json.loads, f)}   # weights of the probed head
            for r in rows:
                if r["state"] in w:
                    r["hedge_1_minus_maxw"] = 1 - max(w[r["state"]])
                    r["hedge_argmax"] = int(np.argmax(w[r["state"]]))
        lines += [f"## {name} ({len(states) - 1} rounds)", ""] + table(rows, keys) + [""]
        if name in ("set", "routed", "labeled"):
            lines += [f"Per-head top-1 by domain ({name} arm):", ""]
            lines += table(rows, [f"h{k}_{d}_top1" for k in (1, 2, 3) for d in ("gsm", "spider")]) + [""]
        if name in ("set", "routed"):
            lines += [f"Homogenization ({name} arm, per-position q(y*) across heads):", ""]
            lines += table(rows, ["gsm_conformity", "spider_conformity", "gsm_polarization",
                                  "spider_polarization", "gsm_inertia", "spider_inertia"]) + [""]
        if name == "hedge":
            lines += ["Hedge weights (1 − max w = 0 means one head served):", ""]
            lines += table(rows, ["hedge_1_minus_maxw"]) + [""]
            lead = [r["hedge_argmax"] for r in rows if "hedge_argmax" in r]
            lines += [f"Rounds led by head 1/2/3 (lr, 2lr, 4lr): {[lead.count(k) for k in range(3)]}", ""]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.root, f"summary{args.suffix}.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
