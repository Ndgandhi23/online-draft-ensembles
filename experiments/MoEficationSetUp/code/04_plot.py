"""Coverage-vs-N figures and CSV from results/*.npz.

    python code/04_plot.py
"""

import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
DATASETS = ["gsm_test", "spider"]
NS = list(range(1, 9))


def methods():
    """[(label, run, stage_tag, hit-key prefix)] for every result that exists."""
    out = []
    for p in sorted(glob.glob(os.path.join(RES, "*_s[0-9].json"))):
        run = os.path.basename(p)[:-5]
        kind = run.split("_s")[0]
        s = run.split("_s")[1]
        sfx = "" if s == "0" else f" (seed {s})"
        if kind in ("B0", "B1"):
            out.append((f"{kind} dense{sfx}", run, "dense", "single"))
        elif kind.startswith("S1"):
            out += [(f"{kind} R1_noretrain pooled{sfx}", run, "R1_noretrain", "pooled"),
                    (f"{kind} rand_floor pooled{sfx}", run, "rand_floor", "pooled")]
        elif kind.startswith(("A", "G")):
            tag = "R1" if kind.startswith("A") else "R4"
            out += [(f"{kind} pooled{sfx}", run, tag, "pooled"), (f"{kind} B3 avg{sfx}", run, tag, "avg"),
                    (f"{kind} B4 all_on{sfx}", run, "all_on", "single")]
    return [m for m in out if all(os.path.exists(os.path.join(RES, f"{m[1]}_final_{m[2]}_{d}.npz")) for d in DATASETS)]


def get(m, ds, key):
    return np.load(os.path.join(RES, f"{m[1]}_final_{m[2]}_{ds}.npz"))[key]


HEAD = [  # (label, run, stage tag, key prefix, color, ls, lw, marker)
    ("B0 dense", "B0_s0", "dense", "single", "black", ":", 1.8, "x"),
    ("B1 dense fine-tuned", "B1_s0", "dense", "single", "black", "-", 3.2, "s"),
    ("A pooled", "Ab_s0", "R1", "pooled", "#0072B2", "-", 2.0, "o"),
    ("G3 (\u03b2=4) pooled \u2014 best G by val", "G3b_s0", "R4", "pooled", "#D55E00", "-", 2.0, "^"),
    ("B3 avg-of-passes (G3)", "G3b_s0", "R4", "avg", "#F2A97A", "--", 2.0, "v"),
    ("B4 all-on (G3)", "G3b_s0", "all_on", "single", "#009E73", "-.", 2.0, "D"),
    ("S1b rand_floor pooled (noise floor)", "S1b_s0", "rand_floor", "pooled", "#BBBBBB", "-", 2.0, "."),
]


def headline():
    plt.rcParams.update({"font.size": 13})
    fig, axs = plt.subplots(2, 2, figsize=(10.7, 9.2), sharex=True)
    table = {}
    for r, sub in enumerate(("all positions", "highest teacher-entropy quartile")):
        for c, ds in enumerate(DATASETS):
            ax = axs[r, c]
            ax.axvspan(1.6, 2.4, color="gray", alpha=0.15, lw=0)
            for lab, run, tag, k, col, ls, lw, mk in HEAD:
                d = np.load(os.path.join(RES, f"{run}_final_{tag}_{ds}.npz"))
                mask = np.ones(len(d["entq"]), bool) if r == 0 else d["entq"] == 3
                y = [d[f"{k}_{N}"][mask].mean() for N in NS]
                table[(r, ds, lab)] = y
                ax.plot(NS, y, color=col, ls=ls, lw=lw, marker=mk, ms=6, label=lab)
            ax.set_title(f"{ds}: {sub}", fontsize=13)
            ax.grid(alpha=0.3)
            if r == 1: ax.set_xlabel("N (candidates)")
            if c == 0: ax.set_ylabel("coverage@N")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(os.path.join(RES, "fig_headline.png"), dpi=150); plt.close(fig)
    for r, sub in enumerate(("all", "entropy-Q4")):
        for ds in DATASETS:
            print(f"\n[{ds} | {sub}]  N=1,2,4,8")
            for lab, *_ in HEAD:
                y = table[(r, ds, lab)]
                print(f"  {lab[:42]:42s} " + " ".join(f"{y[n-1]:.4f}" for n in (1, 2, 4, 8)))


def main():
    ms = methods()
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    for ax, ds in zip(axs, DATASETS):
        for i, m in enumerate(ms):
            y = [get(m, ds, f"{m[3]}_{N}").mean() for N in NS]
            rows += [(ds, m[0], N, v) for N, v in zip(NS, y)]
            ref = m[0].startswith("B0 dense")
            ax.plot(NS, y, marker=None if ref else "o", ms=3, ls=":" if ref else "--" if "dense" in m[0] or "B3" in m[0] or "B4" in m[0] else "-",
                    color="k" if ref else plt.cm.tab20(i % 20), lw=1.5 if ref else None, label=m[0])
        ax.axvline(2, color="gray", alpha=0.25, lw=6)
        ax.set_title(ds); ax.set_xlabel("N (candidates)"); ax.set_ylabel("coverage@N"); ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_all_coverage_vs_N.png"), dpi=150); plt.close(fig)

    # gain over B1 (percentage points), all positions vs entropy Q4
    b1 = next((m for m in ms if m[0].startswith("B1 dense") and "seed" not in m[0]), None)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    for r, (sub, name) in enumerate((("all", "all positions"), ("q4", "entropy Q4 only"))):
        for c, ds in enumerate(DATASETS):
            ax = axs[r, c]
            if b1 is not None:
                mask = np.ones_like(get(b1, ds, "single_1"), bool) if sub == "all" else get(b1, ds, "entq") == 3
                base = [get(b1, ds, f"single_{N}")[mask].mean() for N in NS]
                for i, m in enumerate(ms):
                    if m is b1 or m[0].startswith("B0 dense"):
                        continue
                    mk = mask if sub == "all" else get(m, ds, "entq") == 3
                    g = [100 * (get(m, ds, f"{m[3]}_{N}")[mk].mean() - b) for N, b in zip(NS, base)]
                    rows += [(f"{ds}|gain_{sub}_pp", m[0], N, v) for N, v in zip(NS, g)]
                    ax.plot(NS, g, marker="o", ms=3, color=plt.cm.tab20(i % 20), label=m[0])
            b0 = next((m for m in ms if m[0].startswith("B0 dense")), None)
            if b0 is not None and b1 is not None:
                mk0 = mask if sub == "all" else get(b0, ds, "entq") == 3
                g0 = [100 * (get(b0, ds, f"single_{N}")[mk0].mean() - b) for N, b in zip(NS, base)]
                rows += [(f"{ds}|gain_{sub}_pp", b0[0], N, v) for N, v in zip(NS, g0)]
                ax.plot(NS, g0, color="k", ls=":", lw=1.5, label="B0 (ref)")
            ax.axhline(0, color="k", lw=0.8); ax.axvline(2, color="gray", alpha=0.25, lw=6)
            ax.set_title(f"{ds}: {name}"); ax.set_xlabel("N"); ax.set_ylabel("coverage gain over B1 (pp)"); ax.grid(alpha=0.3)
    if b1 is not None:
        axs[0, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(RES, "fig_all_gain_by_entropy.png"), dpi=150); plt.close(fig)

    with open(os.path.join(RES, "coverage_curves.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["panel", "method", "N", "value"]); w.writerows(rows)
    headline()
    print("wrote figures and csv;", len(ms), "methods:", [m[0] for m in ms])


if __name__ == "__main__":
    main()
