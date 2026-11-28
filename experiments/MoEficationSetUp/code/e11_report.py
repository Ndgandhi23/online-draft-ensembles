"""E11 report: E11a tables + gate, E11b stream-A / stream-B tables, hypotheses H11.1-H11.7 (paired bootstrap over requests, 2000 resamples, 95% CI),
specialisation stats, novelty AUROC, costs, figures. Reads results/ only.

    python code/e11_report.py            -> results/e11_report.txt, results/fig_e11a.png, results/fig_e11b.png

File naming (written by the run scripts): E11a: results/e11a_main.{json,npz} (+ e11a_main_B0.npz).  E11b: one process per arm,
tag = {A,B,AB10,AB200}_<armfile>; results/e11b_<tag>.json and results/e11b_<tag>_<armfile>.npz, armfile = arm name with '+' -> 'R'.
"""
import json, os, sys, math, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(os.path.dirname(HERE), "results")
sys.path.insert(0, HERE)
C_DRAFT = 0.0358; NB = 2000
OUT = []


def P(s=""): print(s); OUT.append(s)


def af(arm): return arm.replace("+", "R")


def load_stream(kind, arm):
    j = os.path.join(RES, f"e11b_{kind}_{af(arm)}.json"); z = os.path.join(RES, f"e11b_{kind}_{af(arm)}_{af(arm)}.npz")
    if not (os.path.exists(j) and os.path.exists(z)): return None
    d = json.load(open(j))["arms"][arm]; n = np.load(z, allow_pickle=True); return dict(npz={k: n[k] for k in n.files}, sm=d)


def boot(d, mask=None, nb=NB, seed=0):
    """paired bootstrap of mean(d) over requests (NaN dropped)."""
    d = np.asarray(d, float)
    if mask is not None: d = d[mask]
    d = d[~np.isnan(d)]
    if len(d) == 0: return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed); m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nb)])
    return (float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(d))


def fmt(b): return f"{b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] (n={b[3]})"


PB = 33554432 + 4 * 16777216 + 3 * 45088768      # head base params in the 8 wrapped linears (fc 8192x4096, q/k/v/o 4096^2, gate/up/down 4096x11008)
LM_PARAMS = 32000 * 4096


def tree_cost_total(n):
    """Serving FLOPs of the tree draft over the stream (same formula as e11b_stream.tree_cost_per_request, NaN-safe): per cycle (n_int + tau) head forwards + n_nodes top-k heads."""
    import e3_views as e3, e6_sim as sim
    n_int = sum(1 for p, cs in sim.TREE.children.items() if cs and len(p) > 0); n_nodes = len(sim.TREE.paths) + 1; tot = 0.0
    for sp, pid, tau in zip(n["split"], n["pid"], n["tree"]):
        if np.isnan(tau): continue
        m = e3.split(str(sp)).meta; nr = int(m["hi"][int(pid)]) - int(m["lo"][int(pid)])
        tot += (nr / max(tau, 1.0)) * ((n_int + tau) * 2 * PB + n_nodes * 2 * LM_PARAMS)
    return tot


def mi_h(reg_labels, ids):
    lab = sorted(set(reg_labels)); ids = np.asarray(ids).astype(int); u = sorted(set(ids.tolist())); M = np.zeros((len(lab), len(u)))
    for r, k in zip(reg_labels, ids): M[lab.index(r), u.index(k)] += 1
    pj = M / M.sum(); pr, pk = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True); nz = pj > 0
    return float((pj[nz] * np.log(pj[nz] / (pr @ pk)[nz])).sum()), float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum()), lab, u, M


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    allv = np.concatenate([pos, neg]); ranks = allv.argsort().argsort() + 1.0
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1: ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def recovery(tau, seg_ids, win=20, frac=0.95):
    """per segment: requests until rolling `win`-request mean tau reaches frac * (mean of the segment's last `win` requests)."""
    out = []
    for s in np.unique(seg_ids):
        x = tau[seg_ids == s]; x = np.where(np.isnan(x), np.nanmean(x), x)
        if len(x) < 2 * win: out.append(np.nan); continue
        roll = np.convolve(x, np.ones(win) / win, mode="valid"); final = roll[-1]; thr = frac * final
        hit = np.where(roll >= thr)[0]; out.append(float(hit[0] + win) if len(hit) else float(len(x)))
    return np.array(out)


# =============================================================================================== E11a
def e11a():
    p = os.path.join(RES, "e11a_main.json")
    if not os.path.exists(p): P("[E11a] no results"); return None
    sm = json.load(open(p)); z = np.load(os.path.join(RES, "e11a_main.npz")); names = sm["regimes"]; R = len(names); reg = z["regime_idx"]
    TEST = sm["args"]["test_map"] if isinstance(sm["args"]["test_map"], dict) else json.loads(sm["args"]["test_map"])
    import e3_views as e3
    from e11a_train import exact_items
    # test-set index per request (request order = test_map order, exact items per split)
    tset = []
    for r in names:
        for sp in TEST[r]: tset += [f"{r}/{sp}"] * len(exact_items(sp))
    tset = np.array(tset); assert len(tset) == len(reg), (len(tset), len(reg))
    arms = {}
    for nm in ["TRUNK", "MT", "MT-wide", "EXP-oracle", "EXP-router"]:
        if f"{nm}__tree" in z.files: arms[nm] = dict(tree=z[f"{nm}__tree"], chain=z[f"{nm}__chain"])
    bp = os.path.join(RES, "e11a_main_B0.npz")
    if os.path.exists(bp): b = np.load(bp); arms["B0"] = dict(tree=b["tree"], chain=b["chain"])
    def per_regime(v):  # mean over the regime's test sets of the per-set mean (spec); also pooled
        out = {}
        for i, r in enumerate(names):
            sets = sorted({s for s in tset[reg == i]}); out[r] = float(np.mean([np.nanmean(v[tset == s]) for s in sets]))
        return out
    order = [a for a in ["B0", "TRUNK", "MT", "MT-wide", "EXP-oracle", "EXP-router"] if a in arms]
    tabs = {}
    for met in ("tree", "chain"):
        P(f"\n=== E11a per-regime tau_{met} (regime = mean over its test sets; macro = mean of 7 regimes) ===")
        P(f"{'arm':12s} " + " ".join(f"{r:>7s}" for r in names) + "   macro")
        for a in order:
            pr = per_regime(arms[a][met]); tabs[(a, met)] = pr; P(f"{a:12s} " + " ".join(f"{pr[r]:7.3f}" for r in names) + f"  {np.mean(list(pr.values())):7.4f}")
    P("\nTest sets per regime (n requests): " + ", ".join(f"{s}:{(tset == s).sum()}" for s in sorted(set(tset))))
    # bootstrap macro difference with per-set weighting (resample requests within each test set; macro = mean over regimes of mean over sets)
    def boot_macro(a, b, met, nb=NB):
        d = arms[a][met] - arms[b][met]; rng = np.random.default_rng(0); idx = {s: np.where((tset == s) & ~np.isnan(d))[0] for s in set(tset)}
        regsets = {i: sorted({s for s in tset[reg == i]}) for i in range(R)}
        def stat(sample):
            return np.mean([np.mean([d[sample[s]].mean() for s in regsets[i]]) for i in range(R)])
        est = stat(idx); bs = np.array([stat({s: v[rng.integers(0, len(v), len(v))] for s, v in idx.items()}) for _ in range(nb)])
        return float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    P("\n=== E11a paired bootstrap, macro difference (2000 resamples) ===")
    cmp_ = {}
    for a, b in [("EXP-oracle", "MT"), ("EXP-oracle", "MT-wide"), ("EXP-router", "EXP-oracle"), ("MT", "TRUNK"), ("MT-wide", "TRUNK"), ("EXP-oracle", "TRUNK"), ("MT", "B0"), ("TRUNK", "B0")]:
        if a in arms and b in arms:
            for met in ("tree", "chain"):
                cmp_[(a, b, met)] = boot_macro(a, b, met); P(f"  {a} - {b} [{met}]: {cmp_[(a, b, met)][0]:+.4f} [{cmp_[(a, b, met)][1]:+.4f}, {cmp_[(a, b, met)][2]:+.4f}]")
    # gate H11.1 (both metrics reported; tree is primary)
    P("\n=== H11.1 gate (EXP-oracle >= max(MT, MT-wide) + 0.05 macro tau with CI>0; router within 0.02 of oracle) ===")
    for met in ("tree", "chain"):
        best = "MT" if np.mean(list(tabs[("MT", met)].values())) >= np.mean(list(tabs[("MT-wide", met)].values())) else "MT-wide"
        e = cmp_[("EXP-oracle", best, met)]; rr = cmp_[("EXP-router", "EXP-oracle", met)]
        g1 = e[0] >= 0.05 and e[1] > 0; g2 = rr[0] >= -0.02
        P(f"  [{met}] best multitask = {best}; oracle - best = {e[0]:+.4f} [{e[1]:+.4f},{e[2]:+.4f}] -> {'PASS' if g1 else 'FAIL'} (>= +0.05 & CI>0);  router - oracle = {rr[0]:+.4f} [{rr[1]:+.4f},{rr[2]:+.4f}] -> {'PASS' if g2 else 'FAIL'} (within 0.02)")
        if met == "tree": h111 = g1 and g2; h111d = (best, e, rr)
    P(f"  H11.1 VERDICT (tau_tree): {'PASS' if h111 else 'FAIL'}")
    # shift magnitude B0 vs MT
    if "B0" in arms:
        P("\n=== Per-regime shift magnitude: MT - B0 (tau_tree / tau_chain), and TRUNK - B0, EXP-oracle - B0 ===")
        P(f"{'':14s} " + " ".join(f"{r:>7s}" for r in names))
        for a in ("TRUNK", "MT", "EXP-oracle"):
            for met in ("tree", "chain"):
                P(f"{a + '-B0 ' + met[:2]:14s} " + " ".join(f"{tabs[(a, met)][r] - tabs[('B0', met)][r]:+7.3f}" for r in names))
        P(f"  ml: MT - B0 = {tabs[('MT', 'tree')]['ml'] - tabs[('B0', 'tree')]['ml']:+.3f} tau_tree ({(tabs[('MT', 'tree')]['ml'] / tabs[('B0', 'tree')]['ml'] - 1) * 100:+.1f}%); trunk(T1-12k, ShareGPT-tuned) - B0 on ml = {tabs[('TRUNK', 'tree')]['ml'] - tabs[('B0', 'tree')]['ml']:+.3f}")
    # router diagnostics
    if "EXP-router" in z.files or "EXP-router__nearest" in z.files:
        near = z["EXP-router__nearest"]; ks = z["EXP-router__ks"]; fbk = float(np.mean(near != ks)); P(f"\nRouter: nearest-centroid accuracy = {(near == reg).mean():.3f}; fallback-to-MT rate = {fbk:.3f}")
        for i, r in enumerate(names): P(f"   {r:5s}: routed-correct {(near[reg == i] == i).mean():.2f}, fallback {(near[reg == i] != ks[reg == i]).mean():.2f}")
    P(f"\nE11a timing (s): {sm['timing']}")
    # curves
    for arm in ["MT", "MTwide"]:
        cp = os.path.join(RES, f"e11a_main_{arm}_curve.json")
        if os.path.exists(cp): c = json.load(open(cp)); P(f"{arm} dev macro-chain curve (step: dev): " + ", ".join(f"{x['step']}:{x['dev']:.3f}" for x in c["curve"]) + f"; best step {c['best'][1]}")
    for r in names:
        cp = os.path.join(RES, f"e11a_main_EXP_{r}_curve.json")
        if os.path.exists(cp): c = json.load(open(cp)); P(f"EXP-{r} best step {c['best'][1]} of {c['curve'][-1]['step']}, dev {c['curve'][0]['dev']:.3f} -> {c['best'][0]:.3f}")
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8)); cols = {"B0": "#999999", "TRUNK": "#4c78a8", "MT": "#f58518", "MT-wide": "#e45756", "EXP-oracle": "#54a24b", "EXP-router": "#b279a2"}
    for pi, met in enumerate(("tree", "chain")):
        w = 0.8 / len(order); x = np.arange(R + 1)
        for j, a in enumerate(order):
            vals = [tabs[(a, met)][r] for r in names]; vals.append(np.mean(vals)); ax[pi].bar(x + j * w - 0.4 + w / 2, vals, w, label=a, color=cols[a])
        ax[pi].set_xticks(x); ax[pi].set_xticklabels(names + ["macro"]); ax[pi].set_ylabel(f"tau_{met}"); ax[pi].set_title(f"E11a: per-regime tau_{met} on held-out test sets")
        lo = min(tabs[(a, met)][r] for a in order for r in names); ax[pi].set_ylim(max(0, lo - 0.4), None); ax[pi].grid(axis="y", alpha=.3)
    ax[0].legend(ncol=3, fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e11a.png"), dpi=130); plt.close()
    return dict(tabs=tabs, h111=h111, cmp=cmp_, names=names)


# =============================================================================================== E11b
ARMS_MAIN = ["FROZEN", "SINGLE", "SINGLE+R", "SINGLE-wide+R", "MoE-oracle", "MoE-FL", "MoE-FL-BS", "OFFLINE-MT", "HEDGE-SEL"]


def stream_tables(kind, data):
    seg_id = None
    for a in data.values(): seg_id = a["npz"]["seg_id"]; sm0 = a["sm"]; break
    segs = sm0["segments"]; nseg = len(segs); reg = np.array([s["regime"] for s in segs]); pas = np.array([s["pass_"] for s in segs])
    P(f"\n=== Stream {kind}: stream-mean tau (request mean; batch B={json.load(open(os.path.join(RES, f'e11b_{kind}_{af(list(data)[0])}.json')))['args']['batch']}; N={len(seg_id)}) ===")
    P(f"{'arm':14s} {'tau_tree':>9s} {'tau_chain':>9s} {'pass1':>7s} {'pass2':>7s} {'speedup*':>8s}  #exp  sec/batch  FLOPs/served-tok")
    for a, d in data.items():
        t = d["npz"]["tree"]; ch = d["npz"]["chain"]; p1 = np.nanmean(t[np.isin(seg_id, np.where(pas == 1)[0])]); p2 = np.nanmean(t[np.isin(seg_id, np.where(pas == 2)[0])]) if (pas == 2).any() else np.nan
        extra = 0.0
        if "bs" in d["sm"]: extra = d["sm"]["bs"]["novelty_flops"] * (d["sm"]["bs"]["M"] - 1) / d["sm"]["bs"]["M"] / tree_cost_total(d["npz"]); d["sm"]["bs"]["_extra"] = extra; d["sm"]["bs"]["_total"] = d["sm"]["bs"]["novelty_flops"] / tree_cost_total(d["npz"])
        sp = np.nanmean(t) / (1 + 5 * C_DRAFT * (1 + extra))
        P(f"{a:14s} {np.nanmean(t):9.4f} {np.nanmean(ch):9.4f} {p1:7.3f} {p2:7.3f} {sp:8.3f}  {d['sm'].get('n_experts_final', '')!s:>4s}  {d['sm']['sec_per_batch']:8.1f}  {d['sm']['flops_per_served_token']:.3e}")
    P("  *speedup = tau_tree / (1 + 5c), c=0.0358; MoE-FL-BS adds the extra novelty-pass fraction to the draft cost.")
    if kind == "A" and "FROZEN" in data:
        P("\n--- adaptation-gain recovery (more sensitive): requests until rolling-20 mean of (arm - FROZEN) tau_tree reaches 95% of the segment's final-20 gain; segments with |final gain| < 0.02 are skipped (NaN). median pass-1 | pass-2 ---")
        fz = data["FROZEN"]["npz"]["tree"]
        for a, d in data.items():
            if a == "FROZEN": continue
            g = d["npz"]["tree"] - fz; out_ = []
            for sidx in np.unique(seg_id):
                x = g[seg_id == sidx]; x = np.where(np.isnan(x), 0, x); roll = np.convolve(x, np.ones(20) / 20, mode="valid"); fin = roll[-1]
                if abs(fin) < 0.02: out_.append(np.nan); continue
                hit = np.where(roll >= 0.95 * fin)[0] if fin > 0 else np.where(roll <= 0.95 * fin)[0]; out_.append(float(hit[0] + 20) if len(hit) else float(len(x)))
            out_ = np.array(out_); P(f"{a:14s} pass1 {np.nanmedian(out_[pas == 1]) if np.isfinite(out_[pas == 1]).any() else float('nan'):6.1f}  pass2 {np.nanmedian(out_[pas == 2]) if np.isfinite(out_[pas == 2]).any() else float('nan'):6.1f}  per-seg: " + " ".join("-" if np.isnan(v) else f"{v:.0f}" for v in out_))
    if kind == "A":
        P(f"\n--- per-segment tau_tree (columns = segments in stream order; pass1: {[s['regime'] for s in segs[:7]]}) ---")
        P(f"{'arm':14s} " + " ".join(f"{s['regime'][:4]}{s['pass_']}".rjust(7) for s in segs))
        for a, d in data.items(): P(f"{a:14s} " + " ".join(f"{s['tau_tree']:7.3f}" for s in d["sm"]["segments"]))
        P("\n--- return-segment analysis: tau_tree pass-2 minus pass-1 per regime (positive = better on return; forgetting would show as <= 0 relative to adaptation) ---")
        rg = sorted(set(reg), key=list(reg).index); P(f"{'arm':14s} " + " ".join(f"{r:>7s}" for r in rg) + "    mean")
        for a, d in data.items():
            s_ = d["sm"]["segments"]; diffs = []
            for r in rg:
                v1 = [x["tau_tree"] for x in s_ if x["regime"] == r and x["pass_"] == 1]; v2 = [x["tau_tree"] for x in s_ if x["regime"] == r and x["pass_"] == 2]; diffs.append(v2[0] - v1[0])
            P(f"{a:14s} " + " ".join(f"{x:+7.3f}" for x in diffs) + f"  {np.mean(diffs):+7.3f}")
        P("\n--- recovery time (requests until rolling-20 tau_tree >= 95% of the segment's final level, median over segments; pass-1 | pass-2) ---")
        for a, d in data.items():
            rc = recovery(d["npz"]["tree"], seg_id); P(f"{a:14s} pass1 median {np.nanmedian(rc[pas == 1]):6.1f}  pass2 median {np.nanmedian(rc[pas == 2]):6.1f}   per-seg: " + " ".join(f"{x:.0f}" for x in rc))


def hypotheses(A, B_data):
    P("\n" + "=" * 100 + "\nHYPOTHESES (stream A; paired bootstrap over requests, 2000 resamples; primary metric tau_tree, tau_chain also shown)\n" + "=" * 100)
    seg = A["FROZEN"]["npz"]["seg_id"]; segs = A["FROZEN"]["sm"]["segments"]; ret = np.isin(seg, [i for i, s in enumerate(segs) if s["pass_"] == 2])
    verdict = {}
    T = lambda a, m="tree": A[a]["npz"][m]
    for met in ("tree", "chain"):
        if "SINGLE" in A and "FROZEN" in A:
            b = boot(T("SINGLE", met) - T("FROZEN", met)); P(f"H11.2 [{met}] SINGLE - FROZEN = {fmt(b)}  -> {'PASS' if (b[0] >= 0.05 and b[1] > 0) else 'FAIL'} (>= +0.05, CI>0)")
            if met == "tree": verdict["H11.2"] = (b[0] >= 0.05 and b[1] > 0, b)
    if "MoE-FL" in A and "SINGLE+R" in A:
        cands = [a for a in ("SINGLE+R", "SINGLE-wide+R") if a in A]; best = max(cands, key=lambda a: np.nanmean(T(a)))
        for met in ("tree", "chain"):
            d = T("MoE-FL", met) - T(best, met); b_all = boot(d); b_ret = boot(d, ret)
            ok = b_all[0] >= 0.05 and b_ret[0] >= 0.05
            P(f"H11.3 [{met}] MoE-FL - {best} (best single-head baseline by stream mean): all = {fmt(b_all)}; return segments = {fmt(b_ret)}  -> {'PASS' if ok else 'FAIL'} (>= +0.05 on both)")
            if met == "tree": verdict["H11.3"] = (ok, b_all, b_ret, best)
        for a in cands:
            P(f"      (vs {a}: all = {fmt(boot(T('MoE-FL') - T(a)))}; return = {fmt(boot(T('MoE-FL') - T(a), ret))})")
    if "MoE-FL" in A and "MoE-oracle" in A:
        for met in ("tree", "chain"):
            b = boot(T("MoE-FL", met) - T("MoE-oracle", met)); P(f"H11.4 [{met}] MoE-FL - MoE-oracle = {fmt(b)}")
        sm = A["MoE-FL"]["sm"]; mi, h = sm.get("MI_regime_expert"), sm.get("H_regime"); b = boot(T("MoE-FL") - T("MoE-oracle"))
        ok = (b[0] >= -0.03) and mi is not None and mi >= 0.5 * h
        P(f"       MI(regime;expert) = {mi:.3f} nats, H(regime) = {h:.3f} nats, ratio {mi / h:.2f}; #experts = {sm.get('n_experts_final')}  -> H11.4 {'PASS' if ok else 'FAIL'} (within 0.03 of oracle [diff >= -0.03] AND MI >= 0.5 H)")
        verdict["H11.4"] = (ok, b, mi, h)
    if "MoE-FL" in A and "FROZEN" in A:
        n_ = A["MoE-FL"]["npz"]; fb = n_["fallback"].astype(bool)
        for met in ("tree", "chain"):
            b_fb = boot(T("MoE-FL", met) - T("FROZEN", met), fb); b_nf = boot(T("MoE-FL", met) - T("FROZEN", met), ~fb)
            P(f"H11.5 [{met}] MoE-FL - FROZEN on fallback-routed requests = {fmt(b_fb)}; on expert-routed requests = {fmt(b_nf)}; fallback rate {fb.mean():.3f}")
            if met == "tree":
                ok = (b_fb[3] == 0) or b_fb[0] >= -0.02; verdict["H11.5"] = (ok, b_fb, b_nf, float(fb.mean()))
        P(f"       -> H11.5 {'PASS' if verdict['H11.5'][0] else 'FAIL'} (MoE-FL >= FROZEN - 0.02 on fallback requests; n/a=PASS if no fallbacks)")
        reg = n_["regime"]; fbr = {r: float(fb[reg == r].mean()) for r in sorted(set(reg), key=list(reg).index)}; P("       fallback rate per regime: " + ", ".join(f"{r}:{v:.2f}" for r, v in fbr.items()))
        # per-regime MoE-FL - FROZEN
        P("       per-regime (MoE-FL - FROZEN), tau_tree: " + ", ".join(f"{r}:{np.nanmean((T('MoE-FL') - T('FROZEN'))[reg == r]):+.3f}" for r in fbr))
    # H11.6 novelty
    if "MoE-FL-BS" in A:
        n_ = A["MoE-FL-BS"]["npz"]; nov = n_["nov"]; js = n_["js"]; seg_id = n_["seg_id"]; sg = A["MoE-FL-BS"]["sm"]["segments"]
        pos = np.zeros(len(nov), bool); before = np.zeros(len(nov), bool)
        for si in range(1, len(sg)):
            if sg[si]["regime"] == sg[si - 1]["regime"]: continue
            b0 = int(np.where(seg_id == si)[0][0]); pos[b0:b0 + 10] = True; before[max(0, b0 - 10):b0] = True
        for nm, v in (("top-1 disagreement", nov), ("JS", js)):
            a1 = auroc(v[pos], v[~pos & ~np.isnan(v)]); a2 = auroc(v[pos], v[before])
            rng = np.random.default_rng(0); pp = v[pos][~np.isnan(v[pos])]; rr = v[~pos][~np.isnan(v[~pos])]
            bs = [auroc(pp[rng.integers(0, len(pp), len(pp))], rr[rng.integers(0, len(rr), len(rr))]) for _ in range(300)] if len(pp) and len(rr) else [np.nan]
            P(f"H11.6 novelty={nm}: AUROC(first 10 after shift vs all other requests) = {a1:.3f} [boot {np.nanpercentile(bs, 2.5):.3f}, {np.nanpercentile(bs, 97.5):.3f}]; AUROC(first 10 after vs last 10 before) = {a2:.3f}; mean after {np.nanmean(v[pos]):.3f} vs before {np.nanmean(v[before]):.3f} vs rest {np.nanmean(v[~pos]):.3f}")
            if nm.startswith("top"): verdict["H11.6"] = (a1 >= 0.75 and np.nanmean(v[pos]) > np.nanmean(v[before]), a1, a2)
        P(f"       -> H11.6 {'PASS' if verdict['H11.6'][0] else 'FAIL'} (AUROC >= 0.75 and mean novelty after > before)")
        P(f"       note: the novelty is computed against the nearest expert's members; after a spawn the new expert's members are identical copies (novelty 0), so the first request after a boundary is the informative one.")
    if "MoE-FL-BS" in A and "MoE-FL" in A:
        for met in ("tree", "chain"):
            b_all = boot(T("MoE-FL-BS", met) - T("MoE-FL", met)); b_ret = boot(T("MoE-FL-BS", met) - T("MoE-FL", met), ret)
            ok = b_all[0] >= 0.02 and b_ret[0] >= 0
            P(f"H11.7 [{met}] MoE-FL-BS - MoE-FL: all = {fmt(b_all)}; return segments = {fmt(b_ret)}  -> {'PASS' if ok else 'FAIL'} (>= +0.02 overall and return-seg estimate >= 0)")
            if met == "tree": verdict["H11.7"] = (ok, b_all, b_ret)
    # extra comparisons
    P("\n--- additional paired comparisons (tau_tree, stream A) ---")
    for a, b in [("MoE-oracle", "SINGLE+R"), ("MoE-oracle", "SINGLE-wide+R"), ("MoE-FL", "SINGLE+R"), ("MoE-FL", "SINGLE"), ("HEDGE-SEL", "MoE-oracle"), ("HEDGE-SEL", "MoE-FL"), ("MoE-FL", "OFFLINE-MT"), ("MoE-oracle", "OFFLINE-MT"),
                 ("SINGLE+R", "OFFLINE-MT"), ("SINGLE+R", "SINGLE"), ("MoE-FL", "FROZEN"), ("MoE-oracle", "FROZEN"), ("OFFLINE-MT", "FROZEN")]:
        if a in A and b in A: P(f"  {a} - {b}: all {fmt(boot(T(a) - T(b)))};  return {fmt(boot(T(a) - T(b), ret))}")
    return verdict


def specialization(A):
    P("\n" + "=" * 100 + "\nSPECIALISATION / SPAWN / FALLBACK (stream A)\n" + "=" * 100)
    for a in ("MoE-FL", "MoE-FL-BS"):
        if a not in A: continue
        n_ = A[a]["npz"]; sm = A[a]["sm"]; reg = list(n_["regime"]); mi, h, lab, u, M = mi_h(reg, n_["near"])
        P(f"\n{a}: final experts {sm.get('n_experts_final')}, MI(regime;expert) = {mi:.3f} nats, H(regime) = {h:.3f} (ratio {mi / h:.2f}); fallback rate {n_['fallback'].mean():.3f}; spawns {int(n_['spawn'].sum())}")
        P("  contingency (rows = true regime, cols = routed expert id [near]):"); P("  " + " " * 6 + " ".join(f"e{k:<3d}" for k in u))
        for i, r in enumerate(lab): P(f"  {r:6s}" + " ".join(f"{int(x):<4d}" for x in M[i]))
        # assigned-expert MI (training allocation)
        asg = n_["assigned"]; m_ = asg >= 0
        if m_.any(): mi2, h2, *_ = mi_h(list(np.array(reg)[m_]), asg[m_]); P(f"  training-allocation MI(regime;assigned expert) = {mi2:.3f} nats (ratio {mi2 / h2:.2f})")
        P("  spawn timeline (request index: parent -> new, reason, distance, novelty): " + "; ".join(f"{e['req']}:{e['parent']}->{e['new']} {e['reason']} d={e['d']:.2f}" + (f" nov={e['nov']:.2f}" if e.get('nov') == e.get('nov') else "") for e in sm["spawn_events"]))
        # regime of request at each spawn
        P("  regime at each spawn: " + ", ".join(f"{e['req']}:{reg[e['req']]}" for e in sm["spawn_events"] if e["req"] is not None))
    for a in ("MoE-FL", "MoE-FL-BS", "HEDGE-SEL"):
        if a in A:
            n_ = A[a]["npz"]; reg = n_["regime"]; fb = n_["fallback"]; P(f"{a} fallback rate per regime: " + ", ".join(f"{r}:{fb[reg == r].mean():.2f}" for r in sorted(set(reg), key=list(reg).index)))
    if "HEDGE-SEL" in A:
        n_ = A["HEDGE-SEL"]["npz"]; ser = n_["serve"]; reg = list(n_["regime"]); P("HEDGE-SEL fraction served by the trunk (-1): " + f"{(ser == -1).mean():.3f}; share where served expert == request's own-regime expert (ids by first appearance): see MI below")
        mi, h, *_ = mi_h(reg, ser); P(f"  MI(regime; served expert id) = {mi:.3f} nats vs H(regime) {h:.3f}")


def costs(A):
    P("\n" + "=" * 100 + "\nCOSTS\n" + "=" * 100)
    P(f"{'arm':14s} {'train FLOPs':>12s} {'full-info FLOPs':>16s} {'FLOPs/served resp tok':>22s}  mem(tok)  wall(s)")
    for a, d in A.items():
        s = d["sm"]; P(f"{a:14s} {s['train_flops']:12.3e} {s['fullinfo_flops']:16.3e} {s['flops_per_served_token']:22.3e}  {s.get('extra', {}).get('mem_tokens', '')!s:>8s}  {s['wall']:.0f}")
    if "MoE-FL-BS" in A and "bs" in A["MoE-FL-BS"]["sm"]:
        b = A["MoE-FL-BS"]["sm"]["bs"]; P(f"\nMoE-FL-BS novelty pass: total (M={b['M']} members on <=32 prompt positions) = {b['_total']:.4f} of tree-draft serving FLOPs; extra beyond the serving member's own prefill = {b['_extra']:.4f} (-> BS draft cost x {1 + b['_extra']:.3f})")
        P("  (draft serving cost per cycle in target-forward units = 5c = %.3f; the BS arm's draft cost is multiplied by 1 + extra)" % (5 * C_DRAFT))
    P("Serving compute of all MoE arms = 1 draft per request (router cost ~0: mean of prefill states + 7-10 distance computations); LoRA is merged at request start; MoE-FL-BS adds the prompt pass above.")
    P("Memory: FL experts/members = K * 23.6M-param LoRA each at r=64 (about 25 MB state each).")


def fig_b(A):
    arms = [a for a in ("FROZEN", "SINGLE+R", "MoE-oracle", "MoE-FL", "MoE-FL-BS", "OFFLINE-MT", "HEDGE-SEL") if a in A]
    seg_id = A["FROZEN"]["npz"]["seg_id"]; segs = A["FROZEN"]["sm"]["segments"]; n = len(seg_id)
    fig = plt.figure(figsize=(17, 14)); gs = fig.add_gridspec(4, 2, height_ratios=[3, 1, 1.6, 2.4], hspace=0.38)
    cmap = plt.get_cmap("tab10"); rc = {r: cmap(i) for i, r in enumerate(["code", "sum", "ml", "math", "qa", "sql", "chat"])}
    def shade(ax, lab=False):
        for i, s in enumerate(segs):
            b0 = int(np.where(seg_id == i)[0][0]); b1 = int(np.where(seg_id == i)[0][-1]) + 1; ax.axvspan(b0, b1, color=rc.get(s["regime"], "gray"), alpha=0.13, lw=0)
            if lab: ax.text((b0 + b1) / 2, 1.01, f"{s['regime']}{s['pass_']}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, rotation=0)
    ax = fig.add_subplot(gs[0, :]); w = 50; x = np.arange(n)
    for a in arms:
        t = A[a]["npz"]["tree"]; t = np.where(np.isnan(t), np.nanmean(t), t); r = np.convolve(t, np.ones(w) / w, mode="same"); r[:w // 2] = np.nan; r[-w // 2:] = np.nan
        ax.plot(x, r, label=a, lw=1.3, ls="--" if a in ("OFFLINE-MT", "FROZEN") else "-")
    shade(ax, True); ax.set_xlim(0, n); ax.set_ylabel("rolling-50 tau_tree"); ax.legend(ncol=7, fontsize=8, loc="lower center"); ax.grid(alpha=.3); ax.set_title("E11b stream A: rolling tau_tree (segment shading = regime; label = regime+pass)", pad=14)
    # expert id strips
    ax = fig.add_subplot(gs[1, :]); strips = [a for a in ("MoE-FL", "MoE-FL-BS") if a in A]
    for si, a in enumerate(strips):
        ids = A[a]["npz"]["near"].astype(int); fb = A[a]["npz"]["fallback"].astype(bool); K = ids.max() + 1; im = np.array([ids]); cm = plt.get_cmap("tab20")
        for k in range(K): m = ids == k; ax.scatter(x[m], np.full(m.sum(), si) + 0.0, s=6, color=cm(k % 20), marker="|", linewidths=1.2)
        ax.scatter(x[fb], np.full(fb.sum(), si) - 0.3, s=3, color="k", marker=".")
        sp = np.where(A[a]["npz"]["spawn"] == 1)[0]; ax.scatter(sp, np.full(len(sp), si) + 0.35, s=14, color="red", marker="v")
    shade(ax); ax.set_yticks(range(len(strips))); ax.set_yticklabels(strips); ax.set_ylim(-0.6, len(strips) - 0.3); ax.set_xlim(0, n); ax.set_title("routed expert id (colour per id), black dots = fallback to trunk, red triangles = spawns")
    # novelty trace
    ax = fig.add_subplot(gs[2, :])
    if "MoE-FL-BS" in A:
        nov = A["MoE-FL-BS"]["npz"]["nov"]; ax.plot(x, nov, lw=0.4, color="#888"); v = np.where(np.isnan(nov), 0, nov); ax.plot(x, np.convolve(v, np.ones(10) / 10, mode="same"), color="C3", lw=1.2, label="rolling-10 mean")
        for i in range(1, len(segs)): ax.axvline(int(np.where(seg_id == i)[0][0]), color="k", lw=0.6, ls=":")
        ax.set_ylabel("novelty (top-1 disagr.)"); ax.set_xlim(0, n); ax.legend(fontsize=8); ax.set_title("MoE-FL-BS prompt-novelty trace (dotted = regime boundaries)")
    # return segment bars
    ax = fig.add_subplot(gs[3, 0]); regs = sorted({s["regime"] for s in segs}, key=lambda r: [s["regime"] for s in segs].index(r)); wd = 0.8 / len(arms)
    for j, a in enumerate(arms):
        s_ = A[a]["sm"]["segments"]; v2 = [[q["tau_tree"] for q in s_ if q["regime"] == r and q["pass_"] == 2][0] for r in regs]; ax.bar(np.arange(len(regs)) + j * wd - 0.4 + wd / 2, v2, wd, label=a)
    lo = min(min(q["tau_tree"] for q in A[a]["sm"]["segments"]) for a in arms); ax.set_ylim(lo - 0.2, None); ax.set_xticks(range(len(regs))); ax.set_xticklabels(regs); ax.set_ylabel("tau_tree (pass-2 return segment)"); ax.set_title("Return segments (pass 2) per regime"); ax.grid(axis="y", alpha=.3)
    ax = fig.add_subplot(gs[3, 1])
    for j, a in enumerate(arms):
        s_ = A[a]["sm"]["segments"]; d = [[q["tau_tree"] for q in s_ if q["regime"] == r and q["pass_"] == 2][0] - [q["tau_tree"] for q in s_ if q["regime"] == r and q["pass_"] == 1][0] for r in regs]
        ax.bar(np.arange(len(regs)) + j * wd - 0.4 + wd / 2, d, wd, label=a)
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(len(regs))); ax.set_xticklabels(regs); ax.set_ylabel("pass2 - pass1 tau_tree"); ax.set_title("Return gain (pass 2 - pass 1)"); ax.legend(ncol=2, fontsize=7); ax.grid(axis="y", alpha=.3)
    plt.savefig(os.path.join(RES, "fig_e11b.png"), dpi=110, bbox_inches="tight"); plt.close()


def sensitivity():
    rows = []
    for arm in ("SINGLE+R", "MoE-oracle", "MoE-FL", "MoE-FL-BS", "HEDGE-SEL"):
        r = {}
        for bsz, kind in ((10, "AB10"), (50, "A"), (200, "AB200")):
            d = load_stream(kind, arm)
            if d is not None: r[bsz] = (float(np.nanmean(d["npz"]["tree"])), float(np.nanmean(d["npz"]["chain"])))
        if len(r) > 1: rows.append((arm, r))
    if rows:
        P("\n=== Batch-size sensitivity (stream A, stream-mean tau_tree / tau_chain) ===")
        for arm, r in rows: P(f"  {arm:12s} " + "  ".join(f"B={b}: {v[0]:.4f}/{v[1]:.4f}" for b, v in sorted(r.items())))


def main():
    P("E11 REPORT\n")
    a_res = e11a()
    sel = os.path.join(RES, "e11b_dev_selection.json")
    if os.path.exists(sel): P("\n=== E11b dev selection (frozen before test streams) ===\n" + json.dumps(json.load(open(sel)), indent=1)[:6000])
    A = {a: load_stream("A", a) for a in ARMS_MAIN}; A = {k: v for k, v in A.items() if v is not None}
    if "FROZEN" not in A: P("no stream A results yet"); open(os.path.join(RES, "e11_report.txt"), "w").write("\n".join(OUT)); return
    stream_tables("A", A); verdict = hypotheses(A, None); specialization(A); costs(A)
    Bd = {a: load_stream("B", a) for a in ARMS_MAIN}; Bd = {k: v for k, v in Bd.items() if v is not None}
    if Bd and "FROZEN" in Bd:
        stream_tables("B", Bd)
        P("\n--- stream B paired comparisons (tau_tree) ---")
        for a, b in [("SINGLE", "FROZEN"), ("MoE-FL", "SINGLE+R"), ("MoE-FL", "SINGLE-wide+R"), ("MoE-oracle", "SINGLE+R"), ("MoE-FL", "MoE-oracle"), ("MoE-FL-BS", "MoE-FL"), ("HEDGE-SEL", "MoE-oracle")]:
            if a in Bd and b in Bd: P(f"  {a} - {b}: {fmt(boot(Bd[a]['npz']['tree'] - Bd[b]['npz']['tree']))}")
    sensitivity()
    try: fig_b(A)
    except Exception as e: P(f"[fig_e11b failed] {e!r}")
    P("\n=== Verdict summary ===")
    if a_res: P(f"H11.1 {'PASS' if a_res['h111'] else 'FAIL'}")
    for k in sorted(verdict): P(f"{k} {'PASS' if verdict[k][0] else 'FAIL'}")
    open(os.path.join(RES, "e11_report.txt"), "w").write("\n".join(OUT))


if __name__ == "__main__":
    main()
