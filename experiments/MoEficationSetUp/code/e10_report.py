"""E10 report: tables, H10.1-H10.3 verdicts, figure. python code/e10_report.py (after e10_select.py and e6_sim.py --prefix e10 for the arms)"""
import os, sys, json, re, glob, torch
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results"); LOGS = os.path.join(HERE, "logs"); VIEWS = os.path.join(HERE, "cache", "views")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]; REF = "sharegpt_val"
NB = 2000; C = 0.0358; F1 = 5
sel = json.load(open(os.path.join(RES, "e10_select.json"))); SM, SF, FAM = sel["selected"]["miss"], sel["selected"]["focal"], sel["selected"]["family"]
NM = {"T1long": "T1-long", "missA1": "BOOST-miss a=1", "missA3": "BOOST-miss a=3", "focalG1": "BOOST-focal g=1", "focalG2": "BOOST-focal g=2"}
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
ARMS = {"B0": "e6_B0", "T1-12k": "e9_T1k12", "T1-long": "e10_T1long", NM[SM] + " (sel)": f"e10_{SM}", NM[SF] + " (sel)": f"e10_{SF}"}
nM, nF = NM[SM] + " (sel)", NM[SF] + " (sel)"; nB = nM if FAM == SM else nF; nO = nF if FAM == SM else nM
D = {}
for n, stem in ARMS.items():
    for s in EVAL + [REF]:
        p = os.path.join(RES, f"{stem}_{s}.npz"); assert os.path.exists(p), p; D[(n, s)] = dict(np.load(p))
rng = np.random.default_rng(0); W = {}; Q4 = {}
for s in EVAL + [REF]:
    pid = D[("B0", s)]["pid"]; jj = D[("B0", s)]["j"]
    for n in ARMS: assert np.array_equal(D[(n, s)]["pid"], pid) and np.array_equal(D[(n, s)]["j"], jj), (n, s)
    u, inv = np.unique(pid, return_inverse=True); Pn = len(u)
    idx = rng.integers(0, Pn, (NB, Pn)); w = np.zeros((NB, Pn)); np.add.at(w, (np.arange(NB)[:, None], idx), 1)
    W[s] = (w, inv, Pn, np.bincount(inv, minlength=Pn).astype(float))
    meta = torch.load(os.path.join(VIEWS, f"{s}_meta.pt")); ent = np.asarray(meta["ent"], np.float64); poff = np.asarray(meta["poff"]); lo = np.asarray(meta["lo"]); hi = np.asarray(meta["hi"])
    k = poff[pid] + (jj - lo[pid]); assert (jj >= lo[pid]).all() and (jj < hi[pid]).all(), s
    e = ent[k]; Q4[s] = e >= np.quantile(e, 0.75)
def pp(s, x): return np.bincount(W[s][1], weights=np.asarray(x, float), minlength=W[s][2])
def ci(a): return np.percentile(a, [2.5, 97.5])
def ratio(s, num, den=None):
    """bootstrap vector of sum(num)/sum(den) over prompts; den None -> all starts"""
    w = W[s][0]; return (w @ pp(s, num)) / (w @ (W[s][3] if den is None else pp(s, den)))
def macro(fn): return np.mean([fn(s) for s in EVAL], 0)          # fn(s) -> bootstrap vector; point estimate computed separately
def point(fn0): return float(np.mean([fn0(s) for s in EVAL]))
def stat_tree(n, key="tau_tree", mask=None):
    f = lambda s: D[(n, s)][key].astype(float)
    m = (lambda s: mask(s)) if mask else (lambda s: None)
    boot = macro(lambda s: ratio(s, f(s) * (1 if m(s) is None else m(s)), m(s)))
    pt = point(lambda s: f(s).mean() if m(s) is None else f(s)[m(s)].mean()); return boot, pt
q4 = lambda s: Q4[s]; nq4 = lambda s: ~Q4[s]
ST = {}
for n in ARMS:
    for key in ("tau_tree", "tau_chain"):
        ST[(n, key, "all")] = stat_tree(n, key); ST[(n, key, "q4")] = stat_tree(n, key, q4); ST[(n, key, "nq4")] = stat_tree(n, key, nq4)
def tp(n, key="tau_tree", sub="all"): return ST[(n, key, sub)][1]
def fd(a, b, key="tau_tree", sub="all"):
    bs = ST[(a, key, sub)][0] - ST[(b, key, sub)][0]; return tp(a, key, sub) - tp(b, key, sub), *ci(bs)
def fs(a, b, key="tau_tree", sub="all"):
    pt, lo, hi = fd(a, b, key, sub); return f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]"
def spd(n): return tp(n) / (1 + F1 * C)
def spd_b(n): return ST[(n, "tau_tree", "all")][0] / (1 + F1 * C)

# conditional per-depth acceptance with bootstrap
def hit(n, s):
    x = D[(n, s)]; h = x["chain_ids"][:, :, 0] == x["teach"]; return h, np.cumprod(h, 1).astype(bool)
def cond_boot(n, k, mask=None):
    v = []; v0 = []
    for s in EVAL:
        h, pre = hit(n, s); m = np.ones(len(h), bool) if k == 0 else pre[:, k - 1]
        if mask is not None: m = m & mask(s)
        v.append(ratio(s, h[:, k] & m, m)); v0.append(h[m, k].mean())
    return np.mean(v, 0), float(np.mean(v0))
DEPTH = 5
CB = {(n, k): cond_boot(n, k) for n in ARMS for k in range(DEPTH)}
CBq = {(n, k, t): cond_boot(n, k, q4 if t == "q4" else nq4) for n in ARMS for k in range(DEPTH) for t in ("q4", "nq4")}

P("=== E10 report: token-level boosting (miss / focal weighting) inside one TTT draft ===")
P("Setup: every arm continues from cache/ckpt/e9_T1_12k.pt on the E9 12k training set (11,918 exact seqs, val-duplicate exclusion as in E9), 2 more epochs of TTT (U=3, lr 1e-5, bs ~8k padded tokens, 3% warmup, seed 1 = fresh batch order), "
  "val every 0.25 epoch on the fixed 100-prompt sharegpt_val subset (early stopping on val chain tau; val tree tau recorded at every validation). Weights: per position per unroll step from the current model's own logits, detached, normalised to mean 1 per unroll step over the batch's valid positions (total over micro-batches). "
  "Eval: E6 exact simulator, mc_sim_7b_63 tree, macro over 8 sets; paired bootstrap over prompts, 2000 resamples, 95% CI. Speedup = tau/(1+5*0.0358) (one head). Q4 = top quartile of teacher entropy (meta ent) at the start position, per set.")
P(f"Selections on val (val tree tau at the early-stopping-selected checkpoint): miss -> {SM}, focal -> {SF}; family -> {FAM}\n")
P("--- unit check (logs/e10_unit_check.log) ---"); P(open(os.path.join(LOGS, "e10_unit_check.log")).read().strip())
curves = {n: json.load(open(os.path.join(RES, f"e10_{n}.json"))) for n in NM}
P("\n--- training / validation curves (100-prompt sharegpt_val subset) ---")
P(f"step0 (= T1-12k start): chain {curves['T1long']['curve'][0]['sel']:.4f}  tree {curves['T1long']['curve'][0]['tree']:.4f}")
for n, j in curves.items():
    P(f"{NM[n]} [{n}]: best step {j['best_step']} (epoch {j['best_step']/j['steps_per_epoch']:.2f}) val chain {j['best_val']:.4f}; val tree at selected {sel[n]['val_tree']:.4f}; max val tree over trained steps {sel[n]['max_tree_any_step']:.4f}; all trained below step0: {j['all_trained_below_step0']}; wall {j['wall']:.0f}s")
    P("   epoch : " + " ".join(f"{c['epoch']:.2f}" for c in j["curve"])); P("   chain : " + " ".join(f"{c['sel']:.3f}" for c in j["curve"])); P("   tree  : " + " ".join(f"{c['tree']:.3f}" for c in j["curve"]))

names = list(ARMS)
P("\n--- macro tau over 8 eval sets, 95% bootstrap CI; speedup = tau/(1+5c) ---")
P(f"{'arm':28s}{'tree tau':>9s}{'  95% CI':>16s}{'chain tau':>10s}{'  95% CI':>16s}{'speedup':>9s}{'  95% CI':>16s}")
for n in names:
    c1 = ci(ST[(n, 'tau_tree', 'all')][0]); c2 = ci(ST[(n, 'tau_chain', 'all')][0]); s1 = ci(spd_b(n))
    P(f"{n:28s}{tp(n):9.3f}  [{c1[0]:.3f},{c1[1]:.3f}]{tp(n,'tau_chain'):10.3f}  [{c2[0]:.3f},{c2[1]:.3f}]{spd(n):9.3f}  [{s1[0]:.3f},{s1[1]:.3f}]")
for key, lab in (("tau_tree", "tree"), ("tau_chain", "chain")):
    P(f"\n--- per-set {lab} tau ---"); P(f"{'set':11s}" + "".join(f"{n[:26]:>28s}" for n in names))
    for s in EVAL + [REF]: P(f"{s:11s}" + "".join(f"{D[(n,s)][key].mean():28.3f}" for n in names))
    P(f"{'MACRO(8)':11s}" + "".join(f"{tp(n,key):28.3f}" for n in names))
P("\n--- per-set tree tau on entropy-Q4 start positions (n starts in Q4 per set in last col) ---"); P(f"{'set':11s}" + "".join(f"{n[:26]:>28s}" for n in names) + "   nQ4")
for s in EVAL: P(f"{s:11s}" + "".join(f"{D[(n,s)]['tau_tree'][Q4[s]].mean():28.3f}" for n in names) + f"   {Q4[s].sum()}")
P(f"{'MACRO(8)':11s}" + "".join(f"{tp(n,'tau_tree','q4'):28.3f}" for n in names))
P(f"{'MACRO non-Q4':11s}" + "".join(f"{tp(n,'tau_tree','nq4'):28.3f}" for n in names))
P("\n--- per-depth conditional top-1 acceptance, chain (macro over 8 sets): P(depth d correct | 1..d-1 correct) ---")
for n in names: P(f"{n:28s}: " + " ".join(f"d{k+1}={CB[(n,k)][1]:.3f}" for k in range(DEPTH)))
P("\n--- per-depth conditional acceptance gain over T1-long (points, 95% CI) ---")
GD = {}
for n in names:
    if n == "T1-long": continue
    GD[n] = [(100 * (CB[(n, k)][1] - CB[("T1-long", k)][1]), *(100 * ci(CB[(n, k)][0] - CB[("T1-long", k)][0]))) for k in range(DEPTH)]
    P(f"{n:28s}: " + " ".join(f"d{k+1}={g[0]:+.2f}[{g[1]:+.2f},{g[2]:+.2f}]" for k, g in enumerate(GD[n])))

P("\n=== Hypothesis verdicts ===")
d1 = fd("T1-long", "T1-12k"); ok1 = d1[0] >= 0.02
P(f"H10.1 (informational) extra TTT helps: T1-long {tp('T1-long'):.3f} vs T1-12k {tp('T1-12k'):.3f}: {fs('T1-long','T1-12k')} (rule point diff >= +0.02) -> {'PASS' if ok1 else 'FAIL'}{'' if d1[1] > 0 else ' (CI includes 0)'}; chain {fs('T1-long','T1-12k','tau_chain')}")
def h102(n):
    d = fd(n, "T1-long"); ok_t = d[0] >= 0.03 and d[1] > 0
    per = {s: D[(n, s)]["tau_tree"].mean() - D[("T1-long", s)]["tau_tree"].mean() for s in EVAL}; worst = min(per.values())
    return ok_t, worst, per, d
for lab, n in [("val-selected family", nB), ("other family", nO)]:
    ok_t, worst, per, d = h102(n); ok = ok_t and worst >= -0.05
    P(f"H10.2 [{lab}] {n}: tree tau {tp(n):.3f} minus T1-long {fs(n,'T1-long')} (need >= +0.03 and CI > 0): {'ok' if ok_t else 'fail'}; worst per-set diff {worst:+.3f} on {min(per, key=per.get)} (need >= -0.05): {'ok' if worst >= -0.05 else 'fail'} => {'PASS' if ok else 'FAIL'}")
    P("      per-set diff vs T1-long: " + ", ".join(f"{s} {v:+.3f}" for s, v in per.items()))
P("H10.2 (descriptive) vs T1-12k and B0: " + "; ".join(f"{n}: {fs(n,'T1-12k')} / {fs(n,'B0')}" for n in (nM, nF)) + f"; T1-long: {fs('T1-long','T1-12k')} / {fs('T1-long','B0')}")
P(f"      speedup: " + ", ".join(f"{n} {spd(n):.3f}" for n in names))
def h103(n):
    bq = ST[(n, "tau_tree", "q4")][0] - ST[("T1-long", "tau_tree", "q4")][0]; bnq = ST[(n, "tau_tree", "nq4")][0] - ST[("T1-long", "tau_tree", "nq4")][0]
    gq, gnq = fd(n, "T1-long", "tau_tree", "q4"), fd(n, "T1-long", "tau_tree", "nq4"); dq = bq - bnq
    dbs = [CB[(n, k)][0] - CB[("T1-long", k)][0] for k in range(DEPTH)]; dg = 100 * (np.mean(dbs[2:], 0) - np.mean(dbs[:2], 0))
    ptd = 100 * (np.mean([CB[(n, k)][1] - CB[("T1-long", k)][1] for k in range(2, DEPTH)]) - np.mean([CB[(n, k)][1] - CB[("T1-long", k)][1] for k in range(2)]))
    # also depth>=3 mean gain level
    return gq, gnq, (gq[0] - gnq[0], *ci(dq)), (ptd, *ci(dg)), 100 * np.mean(np.array(dbs[2:]), 0)
for lab, n in [("val-selected family", nB), ("other family", nO)]:
    gq, gnq, dq, dd, lv = h103(n)
    okq = dq[1] > 0; okd = dd[1] > 0
    P(f"H10.3 [{lab}] {n}: tree tau gain over T1-long on Q4 {gq[0]:+.3f} [{gq[1]:+.3f},{gq[2]:+.3f}] vs non-Q4 {gnq[0]:+.3f} [{gnq[1]:+.3f},{gnq[2]:+.3f}]; Q4 minus non-Q4 {dq[0]:+.3f} [{dq[1]:+.3f},{dq[2]:+.3f}] -> {'larger on Q4' if okq else 'not larger (CI includes 0 or negative)'}")
    P(f"      per-depth conditional gain, mean d>=3 minus mean d<=2: {dd[0]:+.2f} [{dd[1]:+.2f},{dd[2]:+.2f}] pts; mean d>=3 gain {lv.mean() if np.ndim(lv) else lv:+.2f} pts -> {'larger at depth >= 3' if okd else 'not larger (CI includes 0 or negative)'}")
P("\n--- other macro paired tree-tau differences (95% CI) ---")
for a, b in [("T1-12k", "B0"), ("T1-long", "B0"), (nM, "T1-12k"), (nF, "T1-12k"), (nM, nF)]: P(f"{a:28s} - {b:24s}: {fs(a,b)}")
P("\n--- wall times ---")
for n, j in curves.items(): P(f"train {NM[n]}: {j['wall']:.0f}s")
for f in sorted(glob.glob(os.path.join(LOGS, "e10_sim_*.log"))):
    t = open(f).read(); ws_ = [int(x) for x in re.findall(r"wall=(\d+)s", t)]
    if ws_: P(f"{os.path.basename(f)}: {sum(ws_)}s over {len(ws_)} sets")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(21, 6.5))
col = {"T1long": "#555555", "missA1": "#fdae6b", "missA3": "#d94801", "focalG1": "#9ecae1", "focalG2": "#08519c"}
for n, j in curves.items():
    ep = [c["epoch"] for c in j["curve"]]
    c0 = j["curve"][0]
    ax[0].plot(ep, [c["sel"] - c0["sel"] for c in j["curve"]], "-o", ms=3, color=col[n], label=f"{NM[n]} chain")
    ax[0].plot(ep, [c["tree"] - c0["tree"] for c in j["curve"]], "--s", ms=3, color=col[n], label=f"{NM[n]} tree")
    bs_ = j["best_step"] / j["steps_per_epoch"]; ax[0].plot(bs_, j["best_val"] - c0["sel"], "*", color="k", ms=11)
ax[0].set_xlabel("epoch (of the 2 extra; epoch 0 = T1-12k)"); ax[0].axhline(0, color="k", lw=.6); ax[0].set_ylabel("val tau minus value at start (T1-12k: chain 3.269, tree 3.862)"); ax[0].set_title("(a) val tau change: solid chain (stop metric), dashed tree, star = selected")
ax[0].legend(fontsize=7, ncol=2, loc="lower left"); ax[0].grid(alpha=.3)

cc = {"B0": "#bbbbbb", "T1-12k": "#6baed6", "T1-long": "#555555", nM: "#d94801", nF: "#08519c"}
vals = [tp(n) for n in names]; err = [[tp(n) - ci(ST[(n, 'tau_tree', 'all')][0])[0] for n in names], [ci(ST[(n, 'tau_tree', 'all')][0])[1] - tp(n) for n in names]]
ax[1].bar(range(len(names)), vals, yerr=err, color=[cc[n] for n in names], capsize=4)
for i, v in enumerate(vals): ax[1].text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels([n.replace(" (sel)", "\n(sel)").replace(" a=", "\na=").replace(" g=", "\ng=") for n in names], fontsize=8)
ax[1].set_ylim(min(vals) - 0.1, max(vals) + 0.1); ax[1].set_ylabel("macro tree tau, 8 eval sets (95% CI), axis truncated"); ax[1].set_title("(b) macro tree tau"); ax[1].grid(alpha=.3, axis="y")
for i, (n, c, off) in enumerate([("T1-12k", "#6baed6", -.12), (nM, "#d94801", 0), (nF, "#08519c", .12)]):
    g = GD[n]; ax[2].errorbar(np.arange(1, DEPTH + 1) + off, [t[0] for t in g], yerr=[[t[0] - t[1] for t in g], [t[2] - t[0] for t in g]], color=c, marker="o", capsize=3, label=n + " minus T1-long")
ax[2].axhline(0, color="k", lw=.7); ax[2].set_xlabel("depth d"); ax[2].set_ylabel("conditional top-1 acceptance gain over T1-long, points (95% CI)"); ax[2].set_title("(c) per-depth acceptance gains over T1-long"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e10.png"), dpi=110)
open(os.path.join(RES, "e10_report.txt"), "w").write("\n".join(out) + "\n")
