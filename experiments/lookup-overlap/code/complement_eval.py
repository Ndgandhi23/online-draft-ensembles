"""Does a head trained to complement lookup make a better hybrid tree than a normally trained head?

Reads probe files of online-set runs (one head each, or head 1 of the set arm = normal head)
and the probe's lookup candidates (lookup_overlap.py's *_cands.npz). Per round and domain:

  head_top3   3 slots, head only
  hybrid3     3 slots: head top-2, then the first lookup candidate not already in them,
              else the head's 3rd guess (equal slots to head_top3)
  hybrid4     4 slots: head top-3 + lookup's first candidate
  head_top1   the head alone

Usage: python complement_eval.py <online_set results dir> <cands.npz> <arm folder>...
"""

import argparse
import glob
import os

import numpy as np

BLOCKS = [(0, 9), (10, 49), (50, 54), (55, 74), (75, 99)]


def scores(top3, look, y):
    h3 = (top3 == y[:, None]).any(1)
    in2 = (look[:, :, None] == top3[:, None, :2]).any(-1) | (look < 0)        # [P, 3] unusable lookup cand
    first = np.where(in2.all(1), -2, look[np.arange(len(y)), in2.argmin(1)])   # first usable cand, -2 none
    slot3 = np.where(first == -2, top3[:, 2], first)
    hyb3 = (top3[:, :2] == y[:, None]).any(1) | (slot3 == y)
    hyb4 = h3 | (look[:, 0] == y)
    return {"head_top1": top3[:, 0] == y, "head_top3": h3, "hybrid3": hyb3, "hybrid4": hyb4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("cands")
    ap.add_argument("arms", nargs="+")
    args = ap.parse_args()
    look = np.load(args.cands)["look"]
    lines = []
    for arm in args.arms:
        d = os.path.join(args.root, arm, "probe")
        meta = np.load(f"{d}/meta.npz")
        y, spider = meta["y"], meta["spider"]
        files = sorted(glob.glob(f"{d}/round_*.npz"))
        rows = []
        for f in files:
            t = int(os.path.basename(f)[6:9])
            s = scores(np.load(f)["top3"][0], look, y)
            rows.append({"round": t, **{f"{dom}_{k}": v[m].mean() for k, v in s.items()
                                         for dom, m in (("gsm", ~spider), ("spider", spider))}})
        keys = [k for k in rows[0] if k != "round"]
        lines += [f"## {arm} ({len(rows)} rounds)", "",
                  "| rounds | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for lo, hi in BLOCKS:
            sel = [r for r in rows if lo <= r["round"] <= hi]
            if sel:
                lines.append(f"| {lo}–{hi} | " + " | ".join(f"{np.mean([r[k] for r in sel]):.4f}" for k in keys) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    main()
