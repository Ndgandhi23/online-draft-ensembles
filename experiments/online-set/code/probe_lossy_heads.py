"""Per-head top-3 coverage under each rule (is the seed set still equally good under lossy?)."""
import glob, math, numpy as np
for f in sorted(glob.glob("/scratch/ndg53/onlinespec-rashomon/online_set/probe_lossy/*.npz")):
    z = np.load(f); top3, tp3, ent, y, dom = z["top3"], z["tp3"], z["ent"], z["y"], z["dom"]
    print("==", f.split("/")[-1])
    for d in sorted(set(dom.tolist())):
        m = dom == d
        row = []
        for rule in ["greedy", 0.25, 0.09, 0.03, 0.01]:
            if rule == "greedy":
                acc = top3[1:, m] == y[None, m, None]
            else:
                thr = np.minimum(rule, math.sqrt(rule) * np.exp(-ent[m]))
                acc = tp3[1:, m] > thr[None, :, None]
            cov = acc.any(-1).mean(1)
            row.append(f"{rule}: " + "/".join(f"{c:.3f}" for c in cov) + f" (gap {cov.max()-cov.min():.3f})")
        print(d, " | ".join(row))
