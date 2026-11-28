"""E3 report: tables, gate, comparisons, rule verdicts, figure. python code/e3_report.py"""
import json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from moe import pooled_cover

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
TEST = ["gsm_test", "spider", "mbpp"]; VAL = ["val_gsm", "val_spider"]; NS = list(range(1, 9))
rng = np.random.default_rng(0)
ARMS = {"B0": ("B0", 0), "V_final": ("V_final", 0), "V_final_s1": ("V_final", 1), "V_final_s2": ("V_final", 2),
        "V24": ("V24", 0), "V16": ("V16", 0), "V8": ("V8", 0), "V_fused": ("V_fused", 0)}
D, J = {}, {}
for k, (a, s) in ARMS.items():
    if os.path.exists(os.path.join(RES, f"e3_{a}_s{s}.json")):
        J[k] = json.load(open(os.path.join(RES, f"e3_{a}_s{s}.json")))
        D[k] = {sp: dict(np.load(os.path.join(RES, f"e3_{a}_s{s}_{sp}.npz"))) for sp in TEST + VAL}


def boot(a, b, pid, n=2000):
    u, inv = np.unique(pid, return_inverse=True)
    da = np.bincount(inv, weights=a.astype(float) - b, minlength=len(u)); cnt = np.bincount(inv, minlength=len(u)).astype(float)
    S = rng.integers(0, len(u), (n, len(u)))
    r = da[S].sum(1) / cnt[S].sum(1)
    return float((a.astype(float) - b).mean()), *[float(x) for x in np.percentile(r, [2.5, 97.5])]


def hits_single(ids, y): return np.stack([(ids[:, :N] == y[:, None]).any(1) for N in NS])
def hits_pool(idlist, y):
    r = pooled_cover(torch.tensor(np.stack(idlist, 1)).long(), torch.tensor(y).long())
    return np.stack([r[N].numpy() for N in NS])


def avg_dist(dl, y, chunk=2048):
    """B3-style: average the (top-64 truncated) distributions, take top-8."""
    ids = np.zeros((len(y), 8), dtype=np.int32)
    for s in range(0, len(y), chunk):
        acc = torch.zeros(min(chunk, len(y) - s), 32000)
        for d in dl:
            acc.scatter_add_(1, torch.tensor(d["ids64"][s:s + chunk]).long(), torch.tensor(d["p64"][s:s + chunk]).float())
        ids[s:s + chunk] = acc.topk(8, -1).indices.numpy()
    return ids


def first_unique(c, n):
    out = np.zeros((len(c), n), dtype=c.dtype)
    for i in range(len(c)):
        seen = []
        for t in c[i]:
            if t not in seen: seen.append(t)
            if len(seen) == n: break
        out[i] = seen
    return out


def interleave(a, b): return np.stack([a, b], 2).reshape(len(a), -1)


def qid(ent):
    return np.digitize(ent, np.quantile(ent, [0.25, 0.5, 0.75]))


out = []
def P(s=""): print(s); out.append(s)
pct = lambda x: f"{x * 100:5.1f}"
def row(name, h, extra=""): return f"{name:34s} " + " ".join(pct(h[i].mean()) for i in range(8)) + extra


# ----------------------------------------------------------- build hit matrices
H = {}   # H[split][method] -> [8, n]
POOL = {}
def build_methods(gate_v8):
    views = ["V_final", "V24", "V16"] + (["V8"] if gate_v8 else [])
    for sp in TEST + VAL:
        y = D["V_final"][sp]["label"]; h = {}
        for k in D: h[k] = hits_single(D[k][sp]["ids"], y)
        h["pool_views"] = hits_pool([D[k][sp]["ids"] for k in views], y)
        h["pool_views4"] = hits_pool([D[k][sp]["ids"] for k in ["V_final", "V24", "V16", "V8"]], y)
        h["pool_seeds"] = hits_pool([D[k][sp]["ids"] for k in ["V_final", "V_final_s1", "V_final_s2"]], y)
        h["avg_views"] = hits_single(avg_dist([D[k][sp] for k in views], y), y)
        h["avg_seeds"] = hits_single(avg_dist([D[k][sp] for k in ["V_final", "V_final_s1", "V_final_s2"]], y), y)
        H[sp] = h
    return views


def gate(vf, other, sp):
    y = D["V_final"][sp]["label"]; a, b = D[vf][sp]["ids"], D[other][sp]["ids"]
    u2 = (first_unique(interleave(a, b), 2) == y[:, None]).any(1)
    t2a, t2b = (a[:, :2] == y[:, None]).any(1), (b[:, :2] == y[:, None]).any(1)
    best = t2a if t2a.mean() >= t2b.mean() else t2b
    resc = (~(a[:, 0] == y)) & (b[:, 0] == y)
    orc = t2a | t2b
    pid = D["V_final"][sp]["pid"]
    return dict(union=u2.mean(), best=best.mean(), gain=boot(u2, best, pid), rescue=float(resc[a[:, 0] != y].mean()),
                oracle=float(orc.mean()), oracle_gain=boot(orc, best, pid))


def main():
    P("# E3 report\n")
    P("## Training (per arm)")
    P(f"{'arm':12s} {'steps':>6s} {'train_s':>8s} {'wall_s':>7s} {'params(M)':>10s}")
    for k, j in J.items(): P(f"{k:12s} {j['steps']:6d} {j['train_time']:8.0f} {j['wall']:7.0f} {j['params'] / 1e6:10.1f}")
    P("\n## Gate: filled union@2 vs better single top-2 (pts), paired bootstrap 95% CI; rescue = P(partner top1 hits | V_final top1 misses); oracle = per-position better-of-two top-2 minus best top-2")
    gate_res, gate_pass = {}, {}
    pairs = [("V24", "V_final", "V24"), ("V16", "V_final", "V16"), ("V8", "V_final", "V8"), ("seed1", "V_final", "V_final_s1")]
    for nm, a, b in pairs:
        if b not in D: continue
        P(f"\npair (V_final, {nm})")
        P(f"{'set':10s} {'top2best':>8s} {'union2f':>8s} {'gain':>7s} {'CI':>16s} {'rescue':>7s} {'oracle2':>8s} {'orc-gain':>9s} {'CI':>16s}")
        for sp in TEST:
            g = gate(a, b, sp); gate_res[(nm, sp)] = g
            P(f"{sp:10s} {pct(g['best']):>8s} {pct(g['union']):>8s} {g['gain'][0] * 100:+7.2f} [{g['gain'][1] * 100:+5.2f},{g['gain'][2] * 100:+5.2f}] {pct(g['rescue']):>7s} {pct(g['oracle']):>8s} {g['oracle_gain'][0] * 100:+9.2f} [{g['oracle_gain'][1] * 100:+5.2f},{g['oracle_gain'][2] * 100:+5.2f}]")
    for nm in ("V24", "V16", "V8"):
        gate_pass[nm] = any(gate_res[(nm, sp)]["gain"][0] >= 0.01 for sp in TEST if (nm, sp) in gate_res)
    present = any(gate_pass.values())
    P(f"\nGate (some view pair >= +1.0 pt filled-union@2 gain on some test set): {'PRESENT' if present else 'ABSENT'}; per view: {gate_pass}")
    seedg = max(gate_res[("seed1", sp)]["gain"][0] for sp in TEST)
    P(f"Seed-pair control max gain over test sets: {seedg * 100:+.2f} pts")
    views = build_methods(gate_pass["V8"])
    P(f"\nPrimary pooled-views set: {views} (V8 included only if its pair passed the gate)")

    names = ["B0", "V_final", "V_final_s1", "V_final_s2", "V24", "V16", "V8", "V_fused", "pool_views", "pool_views4", "pool_seeds", "avg_views", "avg_seeds"]
    kmult = {"pool_views": len(views), "pool_views4": 4, "pool_seeds": 3, "avg_views": len(views), "avg_seeds": 3, "V_fused": 1}
    P("\n## Compute / params per readout (draft forward passes per step; params relative to one head)")
    for n in names:
        if n in H[TEST[0]]:
            K = kmult.get(n, 1)
            P(f"{n:14s} K={K}  compute {K}x  params {K}x" + ("  (fused fc is 2.5x wider: +~50M params, ~1.2x)" if n == "V_fused" else ""))
    for secname, sets in (("TEST", TEST), ("VAL", VAL)):
        for sp in sets:
            P(f"\n## coverage@N (%) on {sp}, all positions   [{secname}]")
            P(f"{'method':34s} " + " ".join(f"@{N:<4d}" for N in NS))
            for n in names:
                if n in H[sp]: P(row(n, H[sp][n]))
            q = qid(D["V_final"][sp]["ent"]) == 3
            P(f"-- entropy Q4 (top quartile of teacher entropy), n={q.sum()}")
            for n in names:
                if n in H[sp]: P(row(n, H[sp][n][:, q]))

    comps = [("1  V_fused - V_final", "V_fused", "V_final"), ("2a pool_views - V_final", "pool_views", "V_final"),
             ("2b pool_seeds - V_final", "pool_seeds", "V_final"),
             ("3a pool_views - pool_seeds [RULE]", "pool_views", "pool_seeds"), ("3b pool_views - V_fused", "pool_views", "V_fused"),
             ("3c pool_seeds - V_fused", "pool_seeds", "V_fused"), ("4a avg_views - V_final", "avg_views", "V_final"),
             ("4b avg_views - avg_seeds", "avg_views", "avg_seeds"), ("4c avg_seeds - V_final", "avg_seeds", "V_final"),
             ("5  pool_views4 - pool_seeds", "pool_views4", "pool_seeds"), ("6  V_final - B0", "V_final", "B0")]
    rule = {}
    for sp in TEST:
        pid = D["V_final"][sp]["pid"]; q = qid(D["V_final"][sp]["ent"]) == 3
        P(f"\n## Paired bootstrap differences (pts, 95% CI) on {sp}  (all positions | entropy Q4 at N=2,4)")
        P(f"{'comparison':36s} " + " ".join(f"{'@' + str(N):>20s}" for N in (1, 2, 3, 4, 6, 8)) + "   Q4@2            Q4@4")
        for nm, a, b in comps:
            cells = []
            for N in (1, 2, 3, 4, 6, 8):
                d, lo, hi = boot(H[sp][a][N - 1], H[sp][b][N - 1], pid)
                cells.append(f"{d * 100:+5.2f}[{lo * 100:+5.2f},{hi * 100:+5.2f}]")
                if nm.startswith("3a") and N == 2: rule[sp] = (d, lo, hi)
            qc = []
            for N in (2, 4):
                d, lo, hi = boot(H[sp][a][N - 1][q], H[sp][b][N - 1][q], pid[q]); qc.append(f"{d * 100:+5.2f}[{lo * 100:+5.2f},{hi * 100:+5.2f}]")
            P(f"{nm:36s} " + " ".join(cells) + "  " + "  ".join(qc))
    ok = [sp for sp in TEST if rule[sp][0] >= 0.01 and rule[sp][1] > 0]
    P(f"\n## RULE (pool_views - pool_seeds at N=2 >= +1 pt, CI excluding 0, on >=2 of 3 test sets): "
      f"{'SUPPORTED' if len(ok) >= 2 else 'NOT SUPPORTED'}  (passing sets: {ok}; " + "; ".join(f"{sp}: {rule[sp][0] * 100:+.2f}[{rule[sp][1] * 100:+.2f},{rule[sp][2] * 100:+.2f}]" for sp in TEST) + ")")
    vf = {sp: boot(H[sp]["V_fused"][1], H[sp]["pool_views"][1], D["V_final"][sp]["pid"]) for sp in TEST}
    P("V_fused - pool_views at N=2: " + "; ".join(f"{sp}: {vf[sp][0] * 100:+.2f}[{vf[sp][1] * 100:+.2f},{vf[sp][2] * 100:+.2f}]" for sp in TEST))
    open(os.path.join(RES, "e3_report.md"), "w").write("\n".join(out))
    figure()


def figure():
    sty = {"B0": ("k", ":", "o"), "V_final": ("tab:blue", "-", "s"), "V_fused": ("tab:red", "-", "^"), "pool_views": ("tab:green", "--", "D"),
           "pool_seeds": ("tab:orange", "--", "v"), "V24": ("tab:purple", "-.", "x"), "V16": ("tab:brown", "-.", "+"), "V8": ("tab:gray", "-.", "1")}
    lab = {"pool_views": "pooled views (K=3)", "pool_seeds": "pooled 3 seeds (K=3)"}
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for c, sp in enumerate(TEST):
        q = qid(D["V_final"][sp]["ent"]) == 3
        for r in range(2):
            for n, (col, ls, mk) in sty.items():
                if n not in H[sp]: continue
                h = H[sp][n] if r == 0 else H[sp][n][:, q]
                ax[r, c].plot(NS, [h[i].mean() * 100 for i in range(8)], color=col, ls=ls, marker=mk, ms=5, lw=1.6, label=lab.get(n, n))
            ax[r, c].set_title(f"{sp}  " + ("all positions" if r == 0 else "entropy Q4")); ax[r, c].grid(alpha=0.3)
            if c == 0: ax[r, c].set_ylabel("coverage@N (%)")
            if r == 1: ax[r, c].set_xlabel("N candidates")
    hs, ls_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(hs, ls_, loc="lower center", ncol=8, frameon=False); fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(RES, "fig_e3.png"), dpi=150)
    # companion: difference to V_final
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for c, sp in enumerate(TEST):
        q = qid(D["V_final"][sp]["ent"]) == 3
        for r in range(2):
            for n, (col, ls, mk) in sty.items():
                if n not in H[sp] or n == "V_final": continue
                h = H[sp][n] if r == 0 else H[sp][n][:, q]; b = H[sp]["V_final"] if r == 0 else H[sp]["V_final"][:, q]
                ax[r, c].plot(NS, [(h[i].mean() - b[i].mean()) * 100 for i in range(8)], color=col, ls=ls, marker=mk, ms=5, lw=1.6, label=lab.get(n, n))
            ax[r, c].axhline(0, color="k", lw=0.6); ax[r, c].set_title(f"{sp}  " + ("all" if r == 0 else "Q4") + "  minus V_final"); ax[r, c].grid(alpha=0.3)
            if c == 0: ax[r, c].set_ylabel("coverage gain vs V_final (pts)")
            if r == 1: ax[r, c].set_xlabel("N candidates")
    fig.legend(hs, ls_, loc="lower center", ncol=8, frameon=False); fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(RES, "fig_e3_delta.png"), dpi=150)


if __name__ == "__main__":
    main()
