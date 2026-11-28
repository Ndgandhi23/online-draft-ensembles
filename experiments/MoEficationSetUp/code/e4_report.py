"""E4 report: tables, hypotheses (paired bootstrap over prompts), figure. python code/e4_report.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
ARMS = ["B0", "OSD-1", "OSD-1+R", "OSD-full", "MIX-K", "ORACLE-D"]
DOMS = ["gsm", "spider", "mbpp"]
DCOL = ["#cfe3f5", "#f9dfc0", "#d6ecd2"]
ACOL = dict(zip(ARMS, ["#555555", "#1f77b4", "#2ca02c", "#9467bd", "#d62728", "#ff7f0e"]))
rng = np.random.default_rng(0)
H, I, R = 4096, 11008, 16
LORA_P = 3 * R * (H + I)
FFN_F = 3 * 2 * H * I          # dense FFN forward FLOPs per token
LORA_F = 3 * 2 * R * (H + I)
out = []
def P(s=""):
    print(s); out.append(s)


def L(arm, st):
    z = np.load(os.path.join(RES, f"e4_test_{arm}_{st}.npz")); j = json.load(open(os.path.join(RES, f"e4_test_{arm}_{st}.json")))
    return z, j


def prompt_stats(z, k=0):
    n = len(z["dom"])
    return np.bincount(z["pidx"], weights=z["hits"][:, k].astype(float), minlength=n), z["length"].astype(float)


def boot(hc, cnt, sel, n=2000):
    """paired bootstrap over prompts. hc: [2][n_prompts] hit counts; returns diff, lo, hi in points."""
    a, b = hc[0][sel], hc[1][sel]; c = cnt[sel]
    d = (a - b).sum() / c.sum()
    idx = rng.integers(0, len(c), (n, len(c)))
    bs = (a - b)[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return 100 * d, 100 * lo, 100 * hi


def mi_bits(dom, ad):
    ct = np.zeros((3, ad.max() + 1))
    for d, a in zip(dom, ad): ct[d, a] += 1
    p = ct / ct.sum(); pd, pa = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pd @ pa)[nz])).sum()), ct


def rolling(z, w=20, k=0):
    hc, cnt = prompt_stats(z, k)
    ch, cc = np.cumsum(np.r_[0, hc]), np.cumsum(np.r_[0, cnt])
    i = np.arange(1, len(hc) + 1); lo = np.maximum(0, i - w)
    return (ch[i] - ch[lo]) / (cc[i] - cc[lo])


def recovery(z, w=20):
    hc, cnt = prompt_stats(z, 0); seg = z["seg"]; res = []
    for s in range(6):
        ix = np.where(seg == s)[0]; h, c = hc[ix], cnt[ix]
        ch, cc = np.cumsum(np.r_[0, h]), np.cumsum(np.r_[0, c])
        i = np.arange(1, len(ix) + 1); lo = np.maximum(0, i - w)
        r = (ch[i] - ch[lo]) / (cc[i] - cc[lo]); final = r[-1]
        ok = np.where(r >= 0.95 * final)[0]
        res.append(int(ok[0]) + 1)
    return res


def main():
    for st in "AB":
        Z = {a: L(a, st) for a in ARMS}
        z0 = Z["B0"][0]; seg = z0["seg"]; dom = z0["dom"]
        segdom = [int(dom[seg == s][0]) for s in range(6)]
        names = [f"{s+1}:{DOMS[segdom[s]]}" for s in range(6)]
        P(f"\n## Stream {st}  (segments: {' -> '.join(names)})\n")
        P("Chosen configs: " + "; ".join(f"{a}: " + ", ".join(f"{k}={v}" for k, v in Z[a][1]["cfg"].items() if v is not None) for a in ARMS if a != "B0"))
        P("\n### Prequential coverage (%)\n")
        P("| arm | @1 | @2 | @4 | " + " | ".join(names) + " | first-visit @1 | return @1 | return-first |")
        P("|---|---|---|---|" + "---|" * 6 + "---|---|---|")
        hcs = {}; cnt = None
        for a in ARMS:
            z = Z[a][0]; hc = [prompt_stats(z, k)[0] for k in range(3)]; cnt = prompt_stats(z)[1]; hcs[a] = hc
            tot = [100 * h.sum() / cnt.sum() for h in hc]
            sg = [100 * hc[0][seg == s].sum() / cnt[seg == s].sum() for s in range(6)]
            fv = 100 * hc[0][seg < 3].sum() / cnt[seg < 3].sum(); rt = 100 * hc[0][seg >= 3].sum() / cnt[seg >= 3].sum()
            P(f"| {a} | {tot[0]:.2f} | {tot[1]:.2f} | {tot[2]:.2f} | " + " | ".join(f"{x:.2f}" for x in sg) + f" | {fv:.2f} | {rt:.2f} | {rt-fv:+.2f} |")
        P("\nForgetting vs B0 on return segments, per domain (return seg @1 minus B0 on same seg, points); and return minus first visit of same domain:\n")
        P("| arm | " + " | ".join(f"{DOMS[segdom[s]]} (seg {s+1}) vs B0" for s in range(3, 6)) + " | " + " | ".join(f"{DOMS[segdom[s]]} return-first" for s in range(3, 6)) + " |")
        P("|---|" + "---|" * 6)
        for a in ARMS:
            hc = hcs[a][0]; hb = hcs["B0"][0]
            f = lambda s: 100 * hc[seg == s].sum() / cnt[seg == s].sum()
            g = lambda s: 100 * hb[seg == s].sum() / cnt[seg == s].sum()
            P(f"| {a} | " + " | ".join(f"{f(s)-g(s):+.2f}" for s in range(3, 6)) + " | " + " | ".join(f"{f(s)-f(s-3):+.2f}" for s in range(3, 6)) + " |")
        P("\n### Recovery (prompts after switch until rolling@1 (20) >= 95% of segment-final level; seg 1 = from stream start)\n")
        P("| arm | " + " | ".join(names) + " |"); P("|---|" + "---|" * 6)
        for a in ARMS:
            P(f"| {a} | " + " | ".join(str(x) for x in recovery(Z[a][0])) + " |")
        # hypotheses
        pair = lambda a, b, sel: boot([hcs[a][0], hcs[b][0]], cnt, sel)
        allp = np.ones(len(cnt), bool)
        P("\n### Hypotheses (paired bootstrap over prompts, 2000 resamples, 95% CI, coverage@1 points)\n")
        d, lo, hi = pair("OSD-1", "B0", allp)
        h1 = d >= 1.5 and lo > 0
        P(f"- H1 OSD-1 - B0 over stream: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; rule >= +1.5 (and CI excludes 0): **{'PASS' if h1 else 'FAIL'}** (CI lower bound >= 1.5: {lo >= 1.5})")
        d, lo, hi = pair("MIX-K", "OSD-1+R", seg >= 3)
        d2, lo2, hi2 = pair("MIX-K", "OSD-1+R", seg < 3)
        h2 = d >= 1.0 and lo > 0 and d2 >= -0.5
        P(f"- H2 MIX-K - OSD-1+R, return segments: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; first-visit: {d2:+.2f} [{lo2:+.2f}, {hi2:+.2f}]; "
          f"rule return >= +1 (CI excludes 0) and first-visit >= -0.5 (point): **{'PASS' if h2 else 'FAIL'}** (first-visit CI lower >= -0.5: {lo2 >= -0.5})")
        zm = Z["MIX-K"][0]; mi, ct = mi_bits(dom, zm["ad_id"])
        P(f"- H3 domain-adapter MI: {mi:.3f} bits (max {np.log2(3):.2f}); rule >= 0.5: **{'PASS' if mi >= 0.5 else 'FAIL'}**; adapters spawned {Z['MIX-K'][1]['info']['spawned']}")
        d, lo, hi = pair("MIX-K", "ORACLE-D", allp)
        P(f"- H4 MIX-K - ORACLE-D over stream: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]; rule within 0.5 (point |d|<=0.5): **{'PASS' if abs(d) <= 0.5 else 'FAIL'}** (MIX-K above ORACLE counts as within)")
        P(f"  (aside: MIX-K - OSD-1 over stream: {pair('MIX-K','OSD-1',allp)[0]:+.2f}; OSD-1+R - OSD-1: {pair('OSD-1+R','OSD-1',allp)[0]:+.2f})")
        P("\nContingency (rows true domain, cols adapter id 1.. as routed per prompt):\n")
        P("| domain | " + " | ".join(f"ad{j}" for j in range(1, ct.shape[1])) + " |"); P("|---|" + "---|" * (ct.shape[1] - 1))
        for d_ in range(3):
            P(f"| {DOMS[d_]} | " + " | ".join(str(int(x)) for x in ct[d_, 1:]) + " |")
        P("\nAdapter id by segment (counts per id, segments in order):")
        for s in range(6):
            P(f"  seg {names[s]}: " + ", ".join(f"ad{j}={int(((seg==s)&(zm['ad_id']==j)).sum())}" for j in range(1, ct.shape[1]) if ((seg == s) & (zm['ad_id'] == j)).any()))
        # cost
        if st == "A":
            meanlen = float(Z["B0"][0]["length"].mean())
            P("\n### Cost\n")
            P(f"Dense FFN fwd = {FFN_F/1e6:.1f} MFLOP/token; LoRA(r=16 on gate/up/down) = {LORA_P/1e6:.3f} M params, {LORA_F/1e6:.2f} MFLOP/token unmerged = {100*LORA_F/FFN_F:.2f}% of dense FFN (0% if merged into the weights at serving). Mean positions/prompt {meanlen:.0f}.")
            P("Online backward FLOPs per verified token = steps x batch-multiplier x 2 x forward of trained parts (spec approximation; excludes dgrad through frozen base and the lm_head CE).\n")
            P("| arm | extra params | added serving FLOPs/token vs dense FFN (unmerged / merged) | online bwd MFLOP per verified token | notes |"); P("|---|---|---|---|---|")
            for a in ARMS:
                c = Z[a][1]["cfg"]; stp = c["steps"] or 0
                nad = {"B0": 0, "OSD-1": 1, "OSD-1+R": 1, "OSD-full": 0, "MIX-K": Z["MIX-K"][1]["info"]["n_adapters"], "ORACLE-D": 3}[a]
                par = nad * LORA_P if a != "OSD-full" else 0
                unm = nad and 1 * LORA_F / FFN_F  # one adapter active per token
                if a in ("B0", "OSD-full"): unm = 0
                mult = 2 if a == "OSD-1+R" else 1
                trained = FFN_F if a == "OSD-full" else LORA_F
                bwd = 0 if a == "B0" else stp * mult * 2 * trained / 1e6
                note = "full FFN updated (135M params trained)" if a == "OSD-full" else ""
                if a == "MIX-K":
                    note = f"plus routing: {8*(nad+1)} FFN fwd per prompt on first 8 positions = {8*(nad+1)/meanlen*100:.1f}% of dense FFN per token (merged weights)"
                if a == "OSD-1+R": note = "batch = prompt + equal replay"
                P(f"| {a} | {par/1e6:.2f} M | {100*unm:.2f}% / 0% | {bwd:.1f} | {note} |")
        P("\nWall time per arm (s): " + ", ".join(f"{a} {Z[a][1]['wall']:.0f}" for a in ARMS))
    figure()
    open(os.path.join(RES, "e4_report.md"), "w").write("\n".join(out))


def figure():
    fig = plt.figure(figsize=(13, 10)); gs = fig.add_gridspec(3, 1, height_ratios=[4, 0.5, 4], hspace=0.28)
    axs = {"A": fig.add_subplot(gs[0]), "B": fig.add_subplot(gs[2])}; strip = fig.add_subplot(gs[1], sharex=axs["A"])
    for st, ax in axs.items():
        z0 = np.load(os.path.join(RES, f"e4_test_B0_{st}.npz")); seg, dom = z0["seg"], z0["dom"]
        for s in range(6):
            ix = np.where(seg == s)[0]
            ax.axvspan(ix[0] - .5, ix[-1] + .5, color=DCOL[dom[ix[0]]], alpha=0.8, lw=0)
            ax.text((ix[0] + ix[-1]) / 2, 1.005, DOMS[dom[ix[0]]], ha="center", va="bottom", fontsize=10, transform=ax.get_xaxis_transform())
            if s: ax.axvline(ix[0] - .5, color="k", lw=0.8)
        for a in ARMS:
            z = np.load(os.path.join(RES, f"e4_test_{a}_{st}.npz"))
            ax.plot(100 * rolling(z), color=ACOL[a], lw=1.6 if a in ("MIX-K", "B0") else 1.1, ls="--" if a == "B0" else "-", label=a)
        ax.set_ylabel("rolling coverage@1 (%), window 20 prompts"); ax.set_xlim(-.5, 899.5)
        ax.set_title(f"Stream {st}", loc="left", pad=18, fontsize=12); ax.grid(alpha=.25)
        if st == "A": ax.legend(ncol=6, loc="lower center", fontsize=9, framealpha=.9)
        else: ax.set_xlabel("prompt index in stream")
    z = np.load(os.path.join(RES, f"e4_test_MIX-K_A.npz")); ids = z["ad_id"]
    cm = plt.get_cmap("tab10")
    strip.bar(np.arange(len(ids)), 1, width=1.0, color=[cm(i - 1) for i in ids], lw=0)
    for s in range(1, 6): strip.axvline(np.where(z["seg"] == s)[0][0] - .5, color="k", lw=0.8)
    strip.set_yticks([]); strip.set_ylabel("MIX-K\nadapter", rotation=0, ha="right", va="center", fontsize=9)
    plt.setp(strip.get_xticklabels(), visible=False)
    from matplotlib.patches import Patch
    strip.legend(handles=[Patch(color=cm(j - 1), label=f"ad{j}") for j in range(1, ids.max() + 1)], ncol=4, loc="upper right", bbox_to_anchor=(1, -0.1), fontsize=8, frameon=False)
    fig.savefig(os.path.join(RES, "fig_e4.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
