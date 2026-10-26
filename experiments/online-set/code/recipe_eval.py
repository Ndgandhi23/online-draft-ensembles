"""Top-3 per domain on the probe for single-head runs, vs the untrained warm-up head.

A labeled run is read through its last (all-rows) head.
Usage: python recipe_eval.py <results dir> <run> ...
"""
import glob, os, sys
import numpy as np
root, arms = sys.argv[1], sys.argv[2:]
meta = np.load(f"{root}/{arms[0]}/probe/meta.npz")
y, dom, names = meta["y"], meta["domain"], [str(n) for n in meta["domains"]]
def t3(f, h=0):
    return (np.load(f)["top3"][h] == y[:, None]).any(-1)
init = t3(f"{root}/{arms[0]}/probe/init.npz")
print("| run | " + " | ".join(f"{n} 0–9 | {n} 75–99" for n in names) + " |")
print("|---|" + "---|" * (2 * len(names)))
print("| no training | " + " | ".join(f"{init[dom == d].mean():.3f} | {init[dom == d].mean():.3f}" for d in range(len(names))) + " |")
for a in arms:
    fs = {int(os.path.basename(f)[6:9]): f for f in glob.glob(f"{root}/{a}/probe/round_*.npz")}
    h = 4 if a.startswith("labeled") else 0
    cells = []
    for d in range(len(names)):
        for lo, hi in ((0, 9), (75, 99)):
            v = [t3(fs[t], h)[dom == d].mean() for t in fs if lo <= t <= hi]
            cells.append(f"{np.mean(v):.3f}" if v else "–")
    print(f"| {a} ({len(fs)} rounds) | " + " | ".join(cells) + " |")
