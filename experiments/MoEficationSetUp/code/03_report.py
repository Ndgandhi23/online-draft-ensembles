"""Summarize results/ and apply the frozen success criteria.

    python code/03_report.py
"""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
DATASETS = ["gsm_test", "spider"]
rng = np.random.default_rng(0)


def hits(run, stage_tag, ds, key):
    z = np.load(os.path.join(RES, f"{run}_final_{stage_tag}_{ds}.npz"))
    return z[key].astype(float), z["pid"]


def boot_diff(a, b, pid, n=2000):
    """Paired bootstrap over prompts of mean(a) - mean(b). Returns (diff, lo, hi)."""
    u, inv = np.unique(pid, return_inverse=True)
    da = np.bincount(inv, weights=a - b, minlength=len(u))
    cnt = np.bincount(inv, minlength=len(u)).astype(float)
    out = np.empty(n)
    for i in range(n):
        s = rng.integers(0, len(u), len(u))
        out[i] = da[s].sum() / cnt[s].sum()
    return (a - b).mean(), *np.percentile(out, [2.5, 97.5])


def load(run):
    p = os.path.join(RES, f"{run}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    runs = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RES, "*_s[0-9].json")))
    print("runs:", runs, "\n")
    for ds in DATASETS:
        print(f"=== {ds}: coverage@N (teacher greedy token in candidate set) ===")
        print(f"{'run / method':34s}  @1     @2     @4     @8   per-pass top-1     unique  disagree  lam")
        for run in runs:
            j = load(run)
            for k, r in j["results"].items():
                stage, tag, d = k.split("/")
                if d != ds:
                    continue
                for meth in ("single", "pooled", "avg_b3"):
                    if meth not in r:
                        continue
                    c = r[meth]
                    extra = ""
                    if meth == "pooled":
                        extra = (f"  {','.join(f'{x:.3f}' for x in r['per_pass_top1'])}   {r['unique_hits']:.4f}"
                                 f"  {r['disagree_somewrong']:.3f}  {r.get('lam_mean') or 0:.2f}")
                    print(f"{run + ' ' + tag + ' ' + meth:34s}  {c['1']:.3f}  {c['2']:.3f}  {c['4']:.3f}  {c['8']:.3f}{extra}")
        print()

    print("=== success criteria (coverage@4, paired bootstrap over prompts vs B1) ===")
    for seed in sorted({r.split("_s")[-1] for r in runs}):
        b1 = f"B1_s{seed}"
        if b1 not in runs:
            continue
        for run in runs:
            if not run.startswith(("A_", "G")) or not run.endswith(f"_s{seed}"):
                continue
            tag = "R1" if run.startswith("A_") else "R4"
            for ds in DATASETS:
                pooled, pid = hits(run, tag, ds, "pooled_4")
                base, _ = hits(b1, "dense", ds, "single_4")
                avg, _ = hits(run, tag, ds, "avg_4")
                b4, _ = hits(run, "all_on", ds, "single_4")
                d, lo, hi = boot_diff(pooled, base, pid)
                d3, lo3, hi3 = boot_diff(pooled, avg, pid)
                d4, lo4, hi4 = boot_diff(pooled, b4, pid)
                ok = d >= 0.02 and lo > 0 and d3 > 0 and d4 > 0
                print(f"{run:10s} {ds:9s} vs B1 {d * 100:+.2f}pt [{lo * 100:+.2f},{hi * 100:+.2f}]  "
                      f"vs B3 {d3 * 100:+.2f} [{lo3 * 100:+.2f},{hi3 * 100:+.2f}]  vs B4 {d4 * 100:+.2f} [{lo4 * 100:+.2f},{hi4 * 100:+.2f}]  "
                      f"{'PASS' if ok else 'fail'}")


if __name__ == "__main__":
    main()
