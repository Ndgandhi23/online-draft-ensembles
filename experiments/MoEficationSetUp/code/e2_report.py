"""E2 report: main table, primary paired-bootstrap comparisons + rule, secondary results, figure.

    python code/e2_report.py            (writes results/fig_e2.png; prints everything)
"""
import importlib, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
rep = importlib.import_module("03_report")
RES = rep.RES
TESTS = ["gsm_test", "spider", "mbpp"]
DOM = {"gsm_test": 0, "spider": 1, "mbpp": 2}

# label -> (arm, readout, compute x, params x)
M = {
    "B0 (EAGLE public)": ("B0", "single", 1, 1),
    "B1 (EAGLE GSM-ft)": ("B1", "single", 1, 1),
    "D1": ("D1", "single", 1, 1),
    "D1set": ("D1set", "single", 1, 1),
    "D1w": ("D1w", "single", 3, 3),
    "DE pooled": ("DE", "pooled", 3, 3),
    "DE b3": ("DE", "b3", 3, 3),
    "SP_gsm": ("SP_gsm", "single", 1, 1),
    "SP_spider": ("SP_spider", "single", 1, 1),
    "BTX(a) top1-expert": ("BTX", "single", 1, 3),
    "BTX(b) pooled": ("BTX", "pooled", 3, 3),
    "BTX(c) b3": ("BTX", "b3", 3, 3),
    "BTXo oracle (post-ft)": ("BTXo", "oracle_post", 1, 3),
    "BTXo oracle (pre-ft)": ("BTXo", "oracle_pre", 1, 3),
    "UP(a) top1-expert": ("UP", "single", 1, 4),
    "UP(b) pooled": ("UP", "pooled", 3, 4),
    "UP(c) b3": ("UP", "b3", 3, 4),
    "UPset(a) top1-expert": ("UPset", "single", 1, 4),
    "UPset(b) pooled": ("UPset", "pooled", 3, 4),
    "UPset(c) b3": ("UPset", "b3", 3, 4),
}
REFS = ["B0 (EAGLE public)", "B1 (EAGLE GSM-ft)"]


def jl(arm):
    p = os.path.join(RES, f"e2_{arm}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def avail(label, ds="gsm_test"):
    a, r = M[label][:2]
    return os.path.exists(os.path.join(RES, f"e2_{a}_{r}_{ds}.npz"))


def npz(label, ds):
    a, r = M[label][:2]
    return np.load(os.path.join(RES, f"e2_{a}_{r}_{ds}.npz"))


def cover(label, ds, N):
    a, r = M[label][:2]
    return jl(a)["results"][ds][r]["cover"][str(N)]


def cmp_line(la, lb, ds, N, q4=False):
    za, zb = npz(la, ds), npz(lb, ds)
    ha, hb = za[f"hit_{N}"].astype(float), zb[f"hit_{N}"].astype(float)
    pid = za["pid"]
    assert (pid == zb["pid"]).all()
    if q4:
        m = za["entq"] == 3
        ha, hb, pid = ha[m], hb[m], pid[m]
    d, lo, hi = rep.boot_diff(ha, hb, pid)
    return d * 100, lo * 100, hi * 100


def fmt(c):
    return f"{c[0]:+.2f} [{c[1]:+.2f},{c[2]:+.2f}]"


def main():
    out = []
    P = lambda s="": (print(s), out.append(s))
    labels = [l for l in M if avail(l)]

    P("## Main table: coverage@N (%), teacher greedy token in the candidate set")
    P(f"{'readout':26s} {'comp':>4s} {'par':>4s} | " + " | ".join(f"{ds:^23s}" for ds in TESTS))
    P(f"{'':26s} {'':>4s} {'':>4s} | " + " | ".join(f"{'@1':>5s} {'@2':>5s} {'@4':>5s} {'@8':>5s}" for _ in TESTS))
    for l in labels:
        row = []
        for ds in TESTS:
            if avail(l, ds):
                row.append(" ".join(f"{cover(l, ds, N) * 100:5.1f}" for N in (1, 2, 4, 8)))
            else:
                row.append(" " * 23)
        P(f"{l:26s} {M[l][2]:>3d}x {M[l][3]:>3d}x | " + " | ".join(row))
    P()

    P("## Training cost")
    for arm in ["D1", "D1set", "D1w", "DE", "SP_gsm", "SP_spider", "BTX", "BTXo", "UP", "UPset"]:
        j = jl(arm)
        if j:
            P(f"{arm:10s} steps={j['steps']:>5d} wall={j['wall_s']:>5d}s compute={j['compute']} params={j['params']}")
    P()

    def comparisons(title, cands, bases, q4=False):
        P(f"## {title}  (diff in points, paired bootstrap over prompts, 2000 resamples, 95% CI)")
        for N in (2, 4):
            for c in cands:
                if not avail(c):
                    continue
                for b in bases:
                    if not avail(b):
                        continue
                    P(f"N={N} {c:22s} vs {b:10s} " + "  ".join(f"{ds}: {fmt(cmp_line(c, b, ds, N, q4))}" for ds in TESTS))
        P()

    c1 = ["BTX(a) top1-expert", "UP(a) top1-expert", "UPset(a) top1-expert"]
    c2 = ["BTX(b) pooled", "UP(b) pooled", "UPset(b) pooled"]
    comparisons("Primary 1 (1x compute): top-1-expert vs D1, D1set", c1, ["D1", "D1set"])
    comparisons("Primary 2 (3x compute): pooled vs DE pooled, D1w", c2, ["DE pooled", "D1w"])

    P("## Pre-registered rule (comparison 2): >= +1 point with CI excluding 0 on >=2 of 3 test sets, or on MBPP")
    for N in (2, 4):
        for c in c2:
            if not avail(c):
                continue
            for bset, bl in (("vs DE pooled", ["DE pooled"]), ("vs D1w", ["D1w"]), ("vs both", ["DE pooled", "D1w"])):
                passed = {}
                for ds in TESTS:
                    ok = True
                    for b in bl:
                        d, lo, hi = cmp_line(c, b, ds, N)
                        ok &= (d >= 1.0 and lo > 0)
                    passed[ds] = ok
                sup = sum(passed.values()) >= 2 or passed["mbpp"]
                P(f"N={N} {c:20s} {bset:13s} pass per set {passed} -> {'SUPPORTED' if sup else 'not supported'}")
    P()

    P("## Secondary: entropy-Q4 versions (highest teacher-entropy quartile)")
    comparisons("Q4, 1x compute", c1, ["D1", "D1set"], q4=True)
    comparisons("Q4, 3x compute", c2, ["DE pooled", "D1w"], q4=True)

    P("## Secondary: reference rows (vs B0 and B1) at N=2, all positions and Q4")
    for c in ["D1", "D1set", "D1w", "DE pooled", "BTX(a) top1-expert", "BTX(b) pooled", "UP(a) top1-expert", "UP(b) pooled", "UPset(a) top1-expert", "UPset(b) pooled"]:
        if avail(c):
            for b in REFS:
                P(f"N=2 {c:22s} vs {b:20s} " + "  ".join(f"{ds}: {fmt(cmp_line(c, b, ds, 2))}" for ds in TESTS)
                  + "  | Q4: " + "  ".join(f"{ds}: {fmt(cmp_line(c, b, ds, 2, True))}" for ds in TESTS))
    P()

    P("## Secondary: rescue rate (positions covered by passes 2..K but not by pass-1 top-N), %")
    for l in labels:
        if "pooled" in M[l][1]:
            P(f"{l:22s} " + "  ".join(f"{ds}: N=2 {np.load(os.path.join(RES, f'e2_{M[l][0]}_pooled_{ds}.npz'))['rescue_2'].mean() * 100:.2f} "
                                       f"N=4 {np.load(os.path.join(RES, f'e2_{M[l][0]}_pooled_{ds}.npz'))['rescue_4'].mean() * 100:.2f}" for ds in TESTS))
    P()

    P("## Secondary: per-pass top-1 (%) on test sets (pass order: DE = D1,DE1,DE2; routed = by router logit)")
    for l in labels:
        if "pooled" in M[l][1]:
            a = M[l][0]
            P(f"{l:22s} " + "  ".join(f"{ds}: " + "/".join(f"{x * 100:.1f}" for x in jl(a)["results"][ds]["pooled"]["per_pass_top1"]) for ds in TESTS))
    P()

    P("## Secondary: router-domain mutual information (test sets pooled, bits) and domain -> top-1 expert contingency")
    for arm in ["BTX", "UP", "UPset"]:
        routes, doms = [], []
        for ds in TESTS:
            p = os.path.join(RES, f"e2_{arm}_route_{ds}.npz")
            if not os.path.exists(p):
                continue
            r = np.load(p)["route"][:, 0]
            routes.append(r); doms.append(np.full(len(r), DOM[ds]))
        if not routes:
            continue
        r, d = np.concatenate(routes), np.concatenate(doms)
        E = r.max() + 1 if arm != "BTX" else 3
        E = 3 if arm == "BTX" else 4
        C = np.zeros((3, E))
        np.add.at(C, (d, r), 1)
        pj = C / C.sum(); pd_, pe = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
        nz = pj > 0
        mi = (pj[nz] * np.log2(pj[nz] / (pd_ @ pe)[nz])).sum()
        hd = -(pd_[pd_ > 0] * np.log2(pd_[pd_ > 0])).sum()
        P(f"{arm}: MI = {mi:.4f} bits (H(domain)={hd:.3f}, max useful ~ {hd:.3f})")
        P("  rows = domain (gsm_test, spider, mbpp), cols = expert; row-normalised %")
        for i, ds in enumerate(TESTS):
            P(f"  {ds:9s} " + " ".join(f"{x * 100:6.1f}" for x in C[i] / C[i].sum()) + f"   (n={int(C[i].sum())})")
    P()

    P("## Secondary: BTX vs BTXo (oracle domain routing); N=2 and N=4")
    for N in (2, 4):
        for a, b in (("BTX(a) top1-expert", "BTXo oracle (post-ft)"), ("BTXo oracle (post-ft)", "BTXo oracle (pre-ft)"),
                     ("BTXo oracle (post-ft)", "D1"), ("BTXo oracle (pre-ft)", "D1")):
            if avail(a) and avail(b):
                P(f"N={N} {a:24s} vs {b:24s} " + "  ".join(f"{ds}: {fmt(cmp_line(a, b, ds, N))}" for ds in TESTS))
    P()

    P("## Val coverage (%) @1/@2 (combined val, gsm val, spider val)")
    for l in labels:
        a, r = M[l][:2]
        j = jl(a)["results"]
        P(f"{l:26s} " + "  ".join(f"{vs}: " + (f"{j[vs][r]['cover']['1'] * 100:.1f}/{j[vs][r]['cover']['2'] * 100:.1f}" if vs in j and r in j[vs] else "-")
                                   for vs in ("val", "val_gsm", "val_spider")))
    P()
    open(os.path.join(RES, "e2_report.txt"), "w").write("\n".join(out))

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = [("B0", "B0 (EAGLE public)", dict(color="k", ls=":", marker=None)),
             ("D1", "D1", dict(color="k", ls="-", marker="o")),
             ("D1w", "D1w", dict(color="#1b9e77", ls="-", marker="s")),
             ("DE pooled", "DE pooled", dict(color="#d95f02", ls="-", marker="^")),
             ("BTX(a)", "BTX(a) top1-expert", dict(color="#7570b3", ls="--", marker="v")),
             ("BTX(b)", "BTX(b) pooled", dict(color="#7570b3", ls="-", marker="D")),
             ("BTXo", "BTXo oracle (post-ft)", dict(color="#e7298a", ls="-.", marker="P")),
             ("UP(a)", "UP(a) top1-expert", dict(color="#66a61e", ls="--", marker="X")),
             ("UP(b)", "UP(b) pooled", dict(color="#e6ab02", ls="-", marker="<")),
             ("UPset(b)", "UPset(b) pooled", dict(color="#a6761d", ls="-", marker=">"))]
    Ns = list(range(1, 9))
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for row, mode in enumerate(("all positions", "entropy Q4")):
        for col, ds in enumerate(TESTS):
            ax = axs[row, col]
            for name, lab, kw in lines:
                if lab not in M or not avail(lab, ds):
                    continue
                a, r = M[lab][:2]
                rr = jl(a)["results"][ds][r]
                y = [(rr["cover"][str(N)] if row == 0 else rr["cover_entq"][str(N)][3]) * 100 for N in Ns]
                ax.plot(Ns, y, label=name, lw=1.6, ms=5, **kw)
            ax.set_title(f"{ds}: {mode}", fontsize=11)
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel("coverage@N (%)")
            if row == 1:
                ax.set_xlabel("N (candidates)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=10, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(RES, "fig_e2.png"), dpi=150)
    print("saved fig")


if __name__ == "__main__":
    main()
