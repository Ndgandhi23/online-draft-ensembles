"""E7 report: tables, H7.1-H7.4 verdicts, figure. python code/e7_report.py"""
import os, json, re, glob
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results"); LOGS = os.path.join(HERE, "logs")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]; REF = "sharegpt_val"
SINGLE = ["B0", "T1", "T1s", "MCLA", "MCLB"]
MIXES = ["MIX_T1_T1s", "MIX_MCLA_MCLB", "MIX_B0_T1"]
NB = 2000; C = 0.24 / 6.7; F1, F2 = 5, 10          # draft forwards per cycle: tree depth 5 -> 5 sequential forwards; MIX doubles
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def load(d, s):
    p = os.path.join(RES, f"{'e6' if d == 'B0' else 'e7'}_{d}_{s}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None
D = {(d, s): load(d, s) for d in SINGLE + MIXES for s in EVAL + [REF]}
for k, v in D.items(): assert v is not None, f"missing {k}"
rng = np.random.default_rng(0)
W = {}
for s in EVAL + [REF]:
    pid = D[("B0", s)]["pid"]
    for d in SINGLE + MIXES: assert np.array_equal(D[(d, s)]["pid"], pid) and np.array_equal(D[(d, s)]["j"], D[("B0", s)]["j"]), (d, s)
    u, inv = np.unique(pid, return_inverse=True); Pn = len(u)
    idx = rng.integers(0, Pn, (NB, Pn)); w = np.zeros((NB, Pn)); np.add.at(w, (np.arange(NB)[:, None], idx), 1)
    W[s] = (w, inv, Pn, np.bincount(inv, minlength=Pn).astype(float))
def pp(s, x): return np.bincount(W[s][1], weights=np.asarray(x, float), minlength=W[s][2])
def boot_tau(d, key):
    """[NB] bootstrap macro tau over the 8 eval sets (and point estimate)."""
    per = np.stack([(W[s][0] @ pp(s, D[(d, s)][key])) / (W[s][0] @ W[s][3]) for s in EVAL])
    return per.mean(0), float(np.mean([D[(d, s)][key].mean() for s in EVAL]))
def ci(a): return np.percentile(a, [2.5, 97.5])
BT = {(d, k): boot_tau(d, k) for d in SINGLE + MIXES for k in (["tau_tree"] + (["tau_chain"] if d in SINGLE else []))}
def tp(d, k="tau_tree"): return BT[(d, k)][1]
def diff(a, b, k="tau_tree"):
    bs = BT[(a, k)][0] - BT[(b, k)][0]; pt = tp(a, k) - tp(b, k); lo, hi = ci(bs); return pt, lo, hi
def fd(a, b, k="tau_tree"):
    pt, lo, hi = diff(a, b, k); return f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]"

P("=== E7 report ===")
curves = {}
for f in sorted(glob.glob(os.path.join(RES, "e7_*_lr*_s*.json"))):
    j = json.load(open(f)); curves[j["tag"]] = j
P("Setup: TTT unroll U=3 (HASS-style parallel, backprop through unroll), full head from B0, frozen embed+lm_head; ShareGPT train (exact seqs, 2983), bs ~8k padded tokens, constant lr after 3% warmup, 2 epochs, E3 uniform feature noise on step 1.")
P("Eval: E6 exact simulator, mc_sim_7b_63 tree, all response positions; macro over 8 sets; paired bootstrap over prompts, 2000 resamples, 95% CI.\n")
P("--- training curves: val tau on fixed 100-prompt sharegpt_val subset (seed 0). T1 arms: chain tau; MCL2: MIX(A,B) tree tau (selection metric) with single-head chain taus ---")
for tag, j in curves.items():
    P(f"{tag}: steps={j['steps']} ({j['steps_per_epoch']}/epoch)  metric={j['val_mode']}  best step={j['best_step']} (epoch {j['best_step']/j['steps_per_epoch']:.2f}) val={j['best_val']:.4f}  B0(step0)={j['B0_val']:.4f}  wall={j['wall']:.0f}s  ckpt={[os.path.basename(c) for c in j['ckpts']]}")
    P("   epoch: " + " ".join(f"{c['epoch']:.2f}:{c['sel']:.3f}" for c in j["curve"]))
    if j["val_mode"] == "tree": P("   chainA : " + " ".join(f"{c['epoch']:.2f}:{c['chainA']:.3f}" for c in j["curve"])); P("   chainB : " + " ".join(f"{c['epoch']:.2f}:{c['chainB']:.3f}" for c in j["curve"]))
    if "win_overall" in j: P(f"   train win share head A: overall {j['win_overall']:.3f}, by unroll step {np.round(j['win_final'], 3).tolist()}")

P("\n--- mean tau per set: chain / tree ---")
names = SINGLE
P(f"{'set':11s}" + "".join(f"{d+' chain':>11s}{d+' tree':>10s}" for d in names) + "".join(f"{m[4:]+' tree':>18s}" for m in MIXES))
for s in EVAL + [REF]:
    P(f"{s:11s}" + "".join(f"{D[(d,s)]['tau_chain'].mean():11.3f}{D[(d,s)]['tau_tree'].mean():10.3f}" for d in names) + "".join(f"{D[(m,s)]['tau_tree'].mean():18.3f}" for m in MIXES))
P(f"{'MACRO(8)':11s}" + "".join(f"{tp(d,'tau_chain'):11.3f}{tp(d):10.3f}" for d in names) + "".join(f"{tp(m):18.3f}" for m in MIXES))
P("macro tree tau 95% CIs (bootstrap): " + "; ".join(f"{d} [{ci(BT[(d,'tau_tree')][0])[0]:.3f},{ci(BT[(d,'tau_tree')][0])[1]:.3f}]" for d in SINGLE + MIXES))
P("macro chain tau 95% CIs: " + "; ".join(f"{d} [{ci(BT[(d,'tau_chain')][0])[0]:.3f},{ci(BT[(d,'tau_chain')][0])[1]:.3f}]" for d in SINGLE))
P("(MIX chains are not defined in the E6 simulator; chain tau reported for single drafts only.)")

P("\n--- speedup estimate tau/(1+F*c), c=0.036 (0.24B/6.7B). F=5 draft forwards/cycle (tree depth 5), MIX doubles to F=10 (serial). Column F=5* for MIX = if second draft were free/parallel ---")
for d in SINGLE: P(f"{d:14s} tau={tp(d):.3f}  speedup(F=5)={tp(d)/(1+F1*C):.3f}")
for m in MIXES: P(f"{m:14s} tau={tp(m):.3f}  speedup(F=10)={tp(m)/(1+F2*C):.3f}   [F=5*: {tp(m)/(1+F1*C):.3f}]")

P("\n--- per-depth conditional acceptance, chain, top-1 (macro over 8 sets): P(depth d correct | 1..d-1 correct) ---")
cond = {}
for d in SINGLE:
    c = []
    for k in range(6):
        v = []
        for s in EVAL:
            x = D[(d, s)]; h = x["chain_ids"][:, :, 0] == x["teach"]; pre = np.cumprod(h, 1)
            m = np.ones(len(h), bool) if k == 0 else pre[:, k - 1].astype(bool); v.append(h[m, k].mean())
        c.append(np.mean(v))
    cond[d] = c; P(f"{d:5s}: " + " ".join(f"d{k+1}={x:.3f}" for k, x in enumerate(c)))

# ------------------------------------------------ union gain (E6b)
def hits(x):
    ids, t = x["chain_ids"].astype(np.int64), x["teach"]
    return ids, t, ids[:, :, 0] == t, (ids[:, :, :2] == t[:, :, None]).any(-1)
def pair_depth(a, b, d):
    ia, t, h1a, h2a = hits(a); ib, _, h1b, h2b = hits(b); m = np.ones(len(t), bool)
    for k in range(d - 1): m &= h1a[:, k] & h1b[:, k]
    a1, a2, b1 = ia[:, d - 1, 0], ia[:, d - 1, 1], ib[:, d - 1, 0]; td = t[:, d - 1]
    u = np.where(a1 != b1, (td == a1) | (td == b1), (td == a1) | (td == a2))
    return dict(m=m, u=u & m, A=h2a[:, d - 1] & m, B=h2b[:, d - 1] & m, dis=(a1 != b1) & m)
UG = {}
PAIRS = [("T1", "T1s"), ("MCLA", "MCLB")]
P("\n--- per-depth union gain (E6b method): filled union@2 minus max(top-2 A, top-2 B), points; conditioned on both chains correct through d-1; macro over 8 sets ---")
for A_, B_ in PAIRS:
    P(f"Pair ({A_}, {B_})")
    for d in range(1, 6):
        gs, ds, dd = [], [], []
        for s in EVAL:
            q = pair_depth(D[(A_, s)], D[(B_, s)], d); w = W[s][0]
            n = w @ pp(s, q["m"]); U, Aa, Bb = w @ pp(s, q["u"]), w @ pp(s, q["A"]), w @ pp(s, q["B"])
            gs.append(100 * (U / n - np.maximum(Aa / n, Bb / n))); ds.append(100 * (w @ pp(s, q["dis"])) / n)
        gs, ds = np.array(gs).mean(0), np.array(ds).mean(0)
        UG[(A_, B_, d)] = (gs.mean(), *ci(gs), ds.mean(), *ci(ds))
        r = UG[(A_, B_, d)]; P(f" d={d} union gain {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] pts   top-1 disagreement {r[3]:.2f}% [{r[4]:.2f},{r[5]:.2f}]")

# ------------------------------------------------ MCL win shares at evaluation
ws_path = os.path.join(RES, "e7_winshare.json"); ws = json.load(open(ws_path)) if os.path.exists(ws_path) else None
win_eval = None
if ws:
    P("\n--- MCL win shares at evaluation (share of positions where head A has lower unrolled loss than head B; ties to A), by unroll step 1/2/3 ---")
    n_tot = np.zeros(3); w_tot = np.zeros(3)
    for s in EVAL + [REF]:
        r = ws[s]; P(f"{s:12s} winA by step {np.round(r['winA'], 3).tolist()}   mean loss A {np.round(r['lossA'], 4).tolist()}  B {np.round(r['lossB'], 4).tolist()}  n={int(r['n'][0])}")
        if s in EVAL: n_tot += np.array(r["n"]); w_tot += np.array(r["winA"]) * np.array(r["n"])
    win_eval = float((w_tot.sum()) / n_tot.sum())
    P(f"pooled over 8 eval sets: winA by step {np.round(w_tot / n_tot, 3).tolist()}, overall {win_eval:.3f} (less-used head share {min(win_eval, 1-win_eval):.3f})")

# ------------------------------------------------ hypotheses
P("\n=== Hypothesis verdicts ===")
d71 = diff("T1", "B0"); ok71 = d71[0] >= 0.05 and d71[1] > 0
P(f"H7.1 (gate): T1 tree - B0 tree = {fd('T1','B0')}  (rule >= +0.05 and CI lower > 0) -> {'PASS' if ok71 else 'FAIL'}")
P(f"      (chain) T1 - B0 = {fd('T1','B0','tau_chain')};  T1s - B0 tree = {fd('T1s','B0')}; T1s - B0 chain = {fd('T1s','B0','tau_chain')}")
P(f"      MIX(B0,T1) - B0 tree = {fd('MIX_B0_T1','B0')};  MIX(B0,T1) - T1 tree = {fd('MIX_B0_T1','T1')}  [extra]")
dis_m, dis_s = UG[("MCLA", "MCLB", 3)][3], UG[("T1", "T1s", 3)][3]
tr_win = curves.get("e7_MCL2_lr1e-05_s0", {}).get("win_overall")
less = min(win_eval, 1 - win_eval) if win_eval is not None else None
ok72a = dis_m >= 2 * dis_s; ok72b = less is not None and less >= 0.20
P(f"H7.2: top-1 disagreement at d=3: MCL pair {dis_m:.2f}% vs seed pair {dis_s:.2f}% (ratio {dis_m/max(dis_s,1e-9):.2f}; need >= 2) -> {'ok' if ok72a else 'fail'};  "
  f"less-used head win share at eval = {less if less is None else round(less,3)} (need >= 0.20) -> {'ok' if ok72b else 'fail'}  => {'PASS' if ok72a and ok72b else 'FAIL'}")
best_single = max(["T1", "MCLA", "MCLB"], key=lambda d: tp(d))
dm = diff("MIX_MCLA_MCLB", best_single); dm2 = diff("MIX_MCLA_MCLB", "MIX_T1_T1s")
ok73 = dm[0] >= 0.05 and dm[1] > 0 and dm2[1] > 0
P(f"H7.3 (main): best single among T1/MCLA/MCLB = {best_single} ({tp(best_single):.3f}). MIX(MCLA,MCLB) tree {tp('MIX_MCLA_MCLB'):.3f}; minus {best_single} = {fd('MIX_MCLA_MCLB', best_single)} (need >= +0.05, CI>0);")
P(f"      minus T1 = {fd('MIX_MCLA_MCLB','T1')}; minus MCLA = {fd('MIX_MCLA_MCLB','MCLA')}; minus MCLB = {fd('MIX_MCLA_MCLB','MCLB')};  minus MIX(T1,T1s) = {fd('MIX_MCLA_MCLB','MIX_T1_T1s')} (CI>0 needed) -> {'PASS' if ok73 else 'FAIL'}")
P(f"      MIX(T1,T1s) - T1 = {fd('MIX_T1_T1s','T1')} (seed-ensemble gain, reference)")
def spd(d, f): return BT[(d, "tau_tree")][0] / (1 + f * C)
bs = spd("MIX_MCLA_MCLB", F2) - np.maximum.reduce([spd(d, F1) for d in ("T1", "MCLA", "MCLB")])
bs_b0 = spd("MIX_MCLA_MCLB", F2) - spd("B0", F1)
pt = tp("MIX_MCLA_MCLB") / (1 + F2 * C) - max(tp(d) / (1 + F1 * C) for d in ("T1", "MCLA", "MCLB"))
ok74 = ok73 and pt > 0 and ci(bs)[0] > 0
P(f"H7.4: speedup MIX(MCL) F=10: {tp('MIX_MCLA_MCLB')/(1+F2*C):.3f} vs best single (F=5) {max(tp(d)/(1+F1*C) for d in ('T1','MCLA','MCLB')):.3f}: diff {pt:+.3f} [{ci(bs)[0]:+.3f},{ci(bs)[1]:+.3f}]; "
  f"vs B0 {tp('B0')/(1+F1*C):.3f}: diff {tp('MIX_MCLA_MCLB')/(1+F2*C)-tp('B0')/(1+F1*C):+.3f} [{ci(bs_b0)[0]:+.3f},{ci(bs_b0)[1]:+.3f}] -> {'PASS' if ok74 else 'FAIL'} (requires H7.3 pass, diff>0 with CI>0)")

# ------------------------------------------------ extra paired differences
P("\n--- macro paired tree-tau differences (95% CI) ---")
for a, b in [("T1", "B0"), ("T1s", "B0"), ("MCLA", "B0"), ("MCLB", "B0"), ("T1", "T1s"), ("MCLA", "MCLB"), ("MIX_T1_T1s", "B0"), ("MIX_MCLA_MCLB", "B0"), ("MIX_MCLA_MCLB", "T1")]:
    P(f"{a:14s} - {b:5s}: {fd(a,b)}")

# ------------------------------------------------ wall times
P("\n--- wall times ---")
for tag, j in curves.items(): P(f"train {tag}: {j['wall']:.0f}s")
for f in sorted(glob.glob(os.path.join(LOGS, "e7_sim_*.log"))):
    ws_ = [int(x) for x in re.findall(r"wall=(\d+)s", open(f).read())]; P(f"simulate {os.path.basename(f)}: {sum(ws_)}s over {len(ws_)} sets")

# ------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
cm = {"B0": "k", "T1": "#1f77b4", "T1s": "#17becf", "MCLA": "#d62728", "MCLB": "#ff7f0e"}
cv = lambda tag: curves.get(tag)
for tag, col, lab in [("e7_T1_lr1e-05_s0", "#1f77b4", "T1 lr1e-5"), ("e7_T1_lr3e-05_s0", "#7f7fcc", "T1 lr3e-5"), ("e7_T1_lr1e-05_s1", "#17becf", "T1s lr1e-5")]:
    if cv(tag): ax[0].plot([c["epoch"] for c in cv(tag)["curve"]], [c["sel"] for c in cv(tag)["curve"]], marker="o", color=col, label=lab)
for tag, ls in [("e7_MCL2_lr1e-05_s0", "-"), ("e7_MCL2_lr3e-05_s0", "--")]:
    if cv(tag):
        e = [c["epoch"] for c in cv(tag)["curve"]]
        ax[0].plot(e, [c["chainA"] for c in cv(tag)["curve"]], ls, color="#d62728", marker="s", ms=4, label=f"MCL-A chain {tag.split('_')[2][2:]}")
        ax[0].plot(e, [c["chainB"] for c in cv(tag)["curve"]], ls, color="#ff7f0e", marker="^", ms=4, label=f"MCL-B chain {tag.split('_')[2][2:]}")
ax[0].axhline(curves["e7_T1_lr1e-05_s0"]["B0_val"], color="k", ls=":", label="B0 (step 0)")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val chain tau (100-prompt subset)"); ax[0].set_title("(a) validation chain tau during training"); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(alpha=.3)
labs = SINGLE + MIXES; vals = [tp(d) for d in labs]; lo = [tp(d) - ci(BT[(d, 'tau_tree')][0])[0] for d in labs]; hi = [ci(BT[(d, 'tau_tree')][0])[1] - tp(d) for d in labs]
cols = [cm.get(d, "#8c564b") for d in labs]
ax[1].barh(range(len(labs)), vals, xerr=[lo, hi], color=cols, capsize=3); ax[1].set_yticks(range(len(labs))); ax[1].set_yticklabels([d.replace("MIX_", "MIX(").replace("_", ",") + (")" if d.startswith("MIX") else "") for d in labs], fontsize=8)
lim = (min(vals) - 0.05, max(vals) + 0.05); ax[1].set_xlim(*lim)
for i, v in enumerate(vals): ax[1].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
ax[1].invert_yaxis(); ax[1].set_xlabel("macro tree tau, 8 eval sets (95% bootstrap CI)"); ax[1].set_title("(b) tree tau per arm (axis truncated)"); ax[1].grid(alpha=.3, axis="x")
for d in SINGLE: ax[2].plot(range(1, 7), cond[d], marker="o", color=cm[d], label=d)
ax[2].set_xlabel("depth d"); ax[2].set_ylabel("conditional top-1 acceptance (solid)"); ax[2].grid(alpha=.3)
a2 = ax[2].twinx()
for (A_, B_), c, ls in [(PAIRS[0], "#1f77b4", "--"), (PAIRS[1], "#d62728", "--")]:
    g = [UG[(A_, B_, d)] for d in range(1, 6)]
    a2.errorbar(np.arange(1, 6) + 0.05, [x[0] for x in g], yerr=[[x[0] - x[1] for x in g], [x[2] - x[0] for x in g]], color=c, ls=ls, marker="x", capsize=2, label=f"union gain ({A_},{B_})")
a2.set_ylabel("union@2 gain, points (dashed)"); a2.axhline(0, color="gray", lw=.5)
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax[2].legend(h1 + h2, l1 + l2, fontsize=7, loc="lower left"); ax[2].set_title("(c) per-depth acceptance and union gain")
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e7.png"), dpi=120)
open(os.path.join(RES, "e7_report.txt"), "w").write("\n".join(out) + "\n")
