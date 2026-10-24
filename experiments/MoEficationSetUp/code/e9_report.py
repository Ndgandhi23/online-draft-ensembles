"""E9 report: tables, H9.1-H9.3 verdicts, figure. python code/e9_report.py"""
import os, sys, json, re, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results"); LOGS = os.path.join(HERE, "logs")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]; REF = "sharegpt_val"
NB = 2000; C = 0.0358; F1, F2 = 5, 10
import e6_sim
PL = {g: e6_sim.partner_levels(g)[0] for g in (1, 2, 3)}
sel = json.load(open(os.path.join(RES, "e9_select.json")))
GT, GM = sel["T1k12+MCLAk12"]["best_g"], sel["MCLAk12+MCLBk12"]["best_g"]
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def gs(g): return f"_g{g}" if g > 1 else ""
# name -> (npz stem, F, has_chain)
ARMS = {
    "B0": ("e6_B0", F1, True), "T1-3k": ("e7_T1", F1, True), "T1-12k": ("e9_T1k12", F1, True), "T1s-3k": ("e7_T1s", F1, True), "T1s-12k": ("e9_T1sk12", F1, True),
    "MCL-A-3k": ("e7_MCLA", F1, True), "MCL-B-3k": ("e7_MCLB", F1, True), "MCL-A-12k": ("e9_MCLAk12", F1, True), "MCL-B-12k": ("e9_MCLBk12", F1, True),
    "MIX(MCL-A,B)-3k naive": ("e7_MIX_MCLA_MCLB", F2, False),
    "MIX(MCL-A,B)-12k naive": ("e9_MIX_MCLAk12_MCLBk12", F2, False),
    f"gated MIX(T1,MCL-A)-12k g={GT}": (f"e9_MIX_T1k12_MCLAk12{gs(GT)}", F1 + PL[GT], False),
    f"gated MIX(MCL-A,MCL-B)-12k g={GM}": (f"e9_MIX_MCLAk12_MCLBk12{gs(GM)}", F1 + PL[GM], False),
}
GATED = [n for n in ARMS if n.startswith("gated")]
D = {}
for n, (stem, *_r) in ARMS.items():
    for s in EVAL + [REF]:
        p = os.path.join(RES, f"{stem}_{s}.npz"); assert os.path.exists(p), p; D[(n, s)] = dict(np.load(p))
rng = np.random.default_rng(0); W = {}
for s in EVAL + [REF]:
    pid = D[("B0", s)]["pid"]
    for n in ARMS: assert np.array_equal(D[(n, s)]["pid"], pid) and np.array_equal(D[(n, s)]["j"], D[("B0", s)]["j"]), (n, s)
    u, inv = np.unique(pid, return_inverse=True); Pn = len(u)
    idx = rng.integers(0, Pn, (NB, Pn)); w = np.zeros((NB, Pn)); np.add.at(w, (np.arange(NB)[:, None], idx), 1)
    W[s] = (w, inv, Pn, np.bincount(inv, minlength=Pn).astype(float))
def pp(s, x): return np.bincount(W[s][1], weights=np.asarray(x, float), minlength=W[s][2])
def boot(n, key="tau_tree"):
    per = np.stack([(W[s][0] @ pp(s, D[(n, s)][key])) / (W[s][0] @ W[s][3]) for s in EVAL])
    return per.mean(0), float(np.mean([D[(n, s)][key].mean() for s in EVAL]))
def ci(a): return np.percentile(a, [2.5, 97.5])
BT = {(n, k): boot(n, k) for n in ARMS for k in (["tau_tree"] + (["tau_chain"] if ARMS[n][2] else []))}
def tp(n, k="tau_tree"): return BT[(n, k)][1]
def fd(a, b, k="tau_tree"):
    bs = BT[(a, k)][0] - BT[(b, k)][0]; lo, hi = ci(bs); return tp(a, k) - tp(b, k), lo, hi
def fs(a, b, k="tau_tree"):
    pt, lo, hi = fd(a, b, k); return f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]"
def spd_b(n): return BT[(n, "tau_tree")][0] / (1 + ARMS[n][1] * C)
def spd(n): return tp(n) / (1 + ARMS[n][1] * C)

P("=== E9 report: does self-specialization grow with data scale? ===")
P("Setup: E7 recipes unchanged (TTT U=3, lr 1e-5, bs ~8k padded tokens, 3% warmup, <=2 epochs, val every 0.25 epoch on the fixed 100-prompt sharegpt_val subset; MCL2 eps=0.1 separate heads from B0, validated on MIX-tree tau). Training set 12k = sharegpt_train + 4 sharegpt_more shards, exact sequences only. "
  "Eval: E6 exact simulator, mc_sim_7b_63 tree, macro over 8 sets; paired bootstrap over prompts, 2000 resamples, 95% CI. Speedup = tau/(1+F*c), c=0.0358, F=5 (one head), 10 (two separate heads, naive MIX); gated pairs F=5+partner levels (e6_sim.partner_levels): "
  + ", ".join(f"g={g}: {5+PL[g]}" for g in (1, 2, 3)) + ".")
P(f"Gate selection on val (g in 1,2,3): " + "; ".join(f"{k}: " + ", ".join(f"g={g} {sel[k][str(g)]:.4f}" for g in (1, 2, 3)) + f" -> g={sel[k]['best_g']}" for k in ("T1k12+MCLAk12", "MCLAk12+MCLBk12")))
P("val own-tree tau: " + ", ".join(f"{k} {v:.4f}" for k, v in sel["own"].items()) + "\n")

curves = {}
for f in sorted(glob.glob(os.path.join(RES, "e9_*_lr*_s*.json"))):
    j = json.load(open(f)); curves[j["tag"]] = j
P("--- training curves (val on 100-prompt sharegpt_val subset: chain tau for TTT, MIX-tree tau for MCL2) ---")
for tag, j in curves.items():
    P(f"{tag}: train seqs={j['n_train_seqs']} steps={j['steps']} ({j['steps_per_epoch']}/epoch) metric={j['val_mode']} best step={j['best_step']} (epoch {j['best_step']/j['steps_per_epoch']:.2f}) val={j['best_val']:.4f} step0(B0)={j['B0_val']:.4f} all trained ckpts below step0: {j['all_trained_below_step0']} wall={j['wall']:.0f}s ckpt={[os.path.basename(c) for c in j['ckpts']]}")
    P("   epoch: " + " ".join(f"{c['epoch']:.2f}:{c['sel']:.3f}" for c in j["curve"]))
    if j["val_mode"] == "tree":
        P("   chainA : " + " ".join(f"{c['epoch']:.2f}:{c['chainA']:.3f}" for c in j["curve"])); P("   chainB : " + " ".join(f"{c['epoch']:.2f}:{c['chainB']:.3f}" for c in j["curve"]))
        P(f"   train win share head A: overall {j['win_overall']:.3f}, by unroll step {np.round(j['win_final'], 3).tolist()}")

names = list(ARMS)
P("\n--- macro tau over 8 eval sets, 95% bootstrap CI; speedup = tau/(1+F*c) ---")
P(f"{'arm':38s}{'tree tau':>9s}{'  95% CI':>16s}{'chain tau':>10s}{'  F':>4s}{'speedup':>9s}{'  95% CI':>16s}")
for n in names:
    c1 = ci(BT[(n, 'tau_tree')][0]); s1 = ci(spd_b(n)); ch = f"{tp(n,'tau_chain'):.3f}" if ARMS[n][2] else "-"
    P(f"{n:38s}{tp(n):9.3f}  [{c1[0]:.3f},{c1[1]:.3f}]{ch:>10s}{ARMS[n][1]:4d}{spd(n):9.3f}  [{s1[0]:.3f},{s1[1]:.3f}]")
P("\n--- per-set tree tau (tree) ---")
P(f"{'set':11s}" + "".join(f"{n[:21]:>23s}" for n in names))
for s in EVAL + [REF]: P(f"{s:11s}" + "".join(f"{D[(n,s)]['tau_tree'].mean():23.3f}" for n in names))
P(f"{'MACRO(8)':11s}" + "".join(f"{tp(n):23.3f}" for n in names))
cn = [n for n in names if ARMS[n][2]]
P("\n--- per-set chain tau (single drafts) ---"); P(f"{'set':11s}" + "".join(f"{n[:14]:>16s}" for n in cn))
for s in EVAL + [REF]: P(f"{s:11s}" + "".join(f"{D[(n,s)]['tau_chain'].mean():16.3f}" for n in cn))
P(f"{'MACRO(8)':11s}" + "".join(f"{tp(n,'tau_chain'):16.3f}" for n in cn))

P("\n--- per-depth conditional top-1 acceptance, chain (macro over 8 sets): P(depth d correct | 1..d-1 correct) ---")
cond = {}
for n in cn:
    c = []
    for k in range(6):
        v = []
        for s in EVAL:
            x = D[(n, s)]; h = x["chain_ids"][:, :, 0] == x["teach"]; pre = np.cumprod(h, 1)
            m = np.ones(len(h), bool) if k == 0 else pre[:, k - 1].astype(bool); v.append(h[m, k].mean())
        c.append(np.mean(v))
    cond[n] = c; P(f"{n:12s}: " + " ".join(f"d{k+1}={x:.3f}" for k, x in enumerate(c)))
P("\n--- per-depth unconditional chain acceptance (all depths 1..d correct), macro over 8 sets ---")
for n in cn:
    P(f"{n:12s}: " + " ".join(f"d{k+1}={np.mean([np.cumprod(D[(n,s)]['chain_ids'][:,:,0]==D[(n,s)]['teach'],1)[:,k].mean() for s in EVAL]):.3f}" for k in range(6)))

def hits(x):
    ids, t = x["chain_ids"].astype(np.int64), x["teach"]
    return ids, t, ids[:, :, 0] == t, (ids[:, :, :2] == t[:, :, None]).any(-1)
def pair_depth(a, b, d):
    ia, t, h1a, h2a = hits(a); ib, _, h1b, h2b = hits(b); m = np.ones(len(t), bool)
    for k in range(d - 1): m &= h1a[:, k] & h1b[:, k]
    a1, a2, b1 = ia[:, d - 1, 0], ia[:, d - 1, 1], ib[:, d - 1, 0]; td = t[:, d - 1]
    u = np.where(a1 != b1, (td == a1) | (td == b1), (td == a1) | (td == a2))
    return dict(m=m, u=u & m, A=h2a[:, d - 1] & m, B=h2b[:, d - 1] & m, dis=(a1 != b1) & m)
PAIRS = {"MCL 12k": ("MCL-A-12k", "MCL-B-12k"), "MCL 3k (E7)": ("MCL-A-3k", "MCL-B-3k"), "seeds 12k": ("T1-12k", "T1s-12k"), "seeds 3k (E7)": ("T1-3k", "T1s-3k")}
UG = {}
P("\n--- per-depth union gain (E6b method: filled union@2 minus max(top-2 A, top-2 B), points) and top-1 disagreement (%), conditioned on both chains correct through d-1; macro over 8 sets ---")
for lab, (A_, B_) in PAIRS.items():
    P(f"Pair {lab} ({A_}, {B_})")
    for d in range(1, 6):
        g_, ds = [], []
        for s in EVAL:
            q = pair_depth(D[(A_, s)], D[(B_, s)], d); w = W[s][0]; n_ = w @ pp(s, q["m"])
            U_, Aa, Bb = w @ pp(s, q["u"]), w @ pp(s, q["A"]), w @ pp(s, q["B"])
            g_.append(100 * (U_ / n_ - np.maximum(Aa / n_, Bb / n_))); ds.append(100 * (w @ pp(s, q["dis"])) / n_)
        g_, ds = np.array(g_).mean(0), np.array(ds).mean(0)
        UG[(lab, d)] = (g_.mean(), *ci(g_), ds.mean(), *ci(ds)); r = UG[(lab, d)]
        P(f" d={d} union gain {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]   top-1 disagreement {r[3]:.2f}% [{r[4]:.2f},{r[5]:.2f}]")
# union-gain ratio 12k vs 3k MCL, paired bootstrap at d=3 requires per-bootstrap values: recompute
def ug_boot(A_, B_, d):
    g_ = []
    for s in EVAL:
        q = pair_depth(D[(A_, s)], D[(B_, s)], d); w = W[s][0]; n_ = w @ pp(s, q["m"])
        g_.append(100 * ((w @ pp(s, q["u"])) / n_ - np.maximum((w @ pp(s, q["A"])) / n_, (w @ pp(s, q["B"])) / n_)))
    return np.mean(g_, 0)
dd12 = ug_boot("MCL-A-12k", "MCL-B-12k", 3) - ug_boot("MCL-A-3k", "MCL-B-3k", 3)
P(f"MCL union gain at d=3, 12k minus 3k: {dd12.mean():+.2f} [{ci(dd12)[0]:+.2f},{ci(dd12)[1]:+.2f}] points")

ws12 = json.load(open(os.path.join(RES, "e9_winshare.json"))); ws7 = json.load(open(os.path.join(RES, "e7_winshare.json")))
def pooled(ws):
    n = np.zeros(3); w = np.zeros(3)
    for s in EVAL: n += np.array(ws[s]["n"]); w += np.array(ws[s]["winA"]) * np.array(ws[s]["n"])
    return w / n, float(w.sum() / n.sum())
P("\n--- MCL win shares at evaluation (share of positions where head A has lower unrolled loss; ties to A), by unroll step 1/2/3 ---")
for lab, ws in [("MCL-12k", ws12), ("MCL-3k (E7)", ws7)]:
    for s in EVAL + [REF]: P(f"{lab:12s} {s:12s} winA {np.round(ws[s]['winA'], 3).tolist()} lossA {np.round(ws[s]['lossA'], 4).tolist()} lossB {np.round(ws[s]['lossB'], 4).tolist()}")
    by, ov = pooled(ws); P(f"{lab:12s} pooled 8 sets: winA by step {np.round(by,3).tolist()} overall {ov:.3f} (less-used share {min(ov,1-ov):.3f})")
less12 = min(pooled(ws12)[1], 1 - pooled(ws12)[1])

P("\n=== Hypothesis verdicts ===")
d1 = fd("T1-12k", "T1-3k"); ok1 = d1[0] >= 0.03
P(f"H9.1 TTT scales: T1-12k tree tau {tp('T1-12k'):.3f} vs T1-3k {tp('T1-3k'):.3f}: diff {fs('T1-12k','T1-3k')} (rule point diff >= +0.03) -> {'PASS' if ok1 else 'FAIL'}"
  f"{'' if d1[1] > 0 else ' (CI includes 0)'}; chain diff {fs('T1-12k','T1-3k','tau_chain')}; T1s-12k minus T1s-3k {fs('T1s-12k','T1s-3k')}; T1-12k minus T1s-12k {fs('T1-12k','T1s-12k')}; T1-12k minus B0 {fs('T1-12k','B0')}")
u12, u3 = UG[("MCL 12k", 3)], UG[("MCL 3k (E7)", 3)]
ok2a = u12[0] >= 2.0; ok2b = u12[3] >= u3[3]
P(f"H9.2 specialization grows: MCL-12k union gain at d=3 {u12[0]:+.2f} [{u12[1]:+.2f},{u12[2]:+.2f}] (need >= 2.0; E7 3k {u3[0]:+.2f}) -> {'ok' if ok2a else 'fail'}; top-1 disagreement d=3 {u12[3]:.2f}% [{u12[4]:.2f},{u12[5]:.2f}] vs E7 {u3[3]:.2f}% (need >=) -> {'ok' if ok2b else 'fail'} => {'PASS' if ok2a and ok2b else 'FAIL'}")
P(f"      [extra] MCL-12k less-used head win share {less12:.3f} (E7: {min(pooled(ws7)[1],1-pooled(ws7)[1]):.3f}); seeds-12k disagreement d=3 {UG[('seeds 12k',3)][3]:.2f}% union gain {UG[('seeds 12k',3)][0]:+.2f}")
val_best = max(GATED, key=lambda n: sel["T1k12+MCLAk12" if "T1,MCL-A" in n else "MCLAk12+MCLBk12"][str(GT if 'T1,MCL-A' in n else GM)])
ev_best = max(GATED, key=tp)
for lab, nm in [("val-selected best gated tree", val_best), ("eval-best gated tree (optimistic)", ev_best)]:
    dt = fd(nm, "T1-12k"); sb = spd_b(nm) - spd_b("T1-12k"); ok = dt[0] >= 0.05 and spd(nm) >= spd("T1-12k")
    P(f"H9.3 [{lab}] {nm}: tau {tp(nm):.3f} minus T1-12k {fs(nm,'T1-12k')} (need >= +0.05); speedup {spd(nm):.3f} vs T1-12k {spd('T1-12k'):.3f} (diff {spd(nm)-spd('T1-12k'):+.3f} [{ci(sb)[0]:+.3f},{ci(sb)[1]:+.3f}]) -> {'PASS' if ok else 'FAIL'}")
for nm in GATED + ["MIX(MCL-A,B)-12k naive"]: P(f"      {nm}: tau {tp(nm):.3f}; minus T1-12k {fs(nm,'T1-12k')}; minus MCL-A-12k {fs(nm,'MCL-A-12k')}; speedup {spd(nm):.3f}")
P("\n--- other macro paired tree-tau differences (95% CI) ---")
for a, b in [("T1-3k", "B0"), ("T1-12k", "B0"), ("T1s-12k", "B0"), ("MCL-A-12k", "B0"), ("MCL-B-12k", "B0"), ("MCL-A-12k", "MCL-A-3k"), ("MCL-B-12k", "MCL-B-3k"), ("MCL-A-12k", "T1-12k"),
             ("MIX(MCL-A,B)-12k naive", "MIX(MCL-A,B)-3k naive"), ("MIX(MCL-A,B)-12k naive", "T1-12k")]: P(f"{a:30s} - {b:24s}: {fs(a,b)}")
P("\n--- wall times ---")
for tag, j in curves.items(): P(f"train {tag}: {j['wall']:.0f}s")
for f in sorted(glob.glob(os.path.join(LOGS, "e9_*.log"))):
    t = open(f).read(); ws_ = [int(x) for x in re.findall(r"wall=(\d+)s", t)] or [int(x) for x in re.findall(r"\] positions=\d+\s+(\d+)s", t)]
    if ws_: P(f"{os.path.basename(f)}: {sum(ws_)}s over {len(ws_)} entries")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
groups = [("T1", "T1-3k", "T1-12k"), ("T1s", "T1s-3k", "T1s-12k"), ("MCL-A", "MCL-A-3k", "MCL-A-12k"), ("MCL-B", "MCL-B-3k", "MCL-B-12k"), ("MIX(MCL-A,B)\nnaive", "MIX(MCL-A,B)-3k naive", "MIX(MCL-A,B)-12k naive")]
x = np.arange(len(groups)); wd = 0.38
for k, (col, lbl) in enumerate([("#9ecae1", "3k (E7)"), ("#08519c", "12k")]):
    v = [tp(g[1 + k]) for g in groups]; e = [[tp(g[1 + k]) - ci(BT[(g[1 + k], 'tau_tree')][0])[0] for g in groups], [ci(BT[(g[1 + k], 'tau_tree')][0])[1] - tp(g[1 + k]) for g in groups]]
    ax[0].bar(x + (k - .5) * wd, v, wd, yerr=e, color=col, capsize=3, label=lbl)
    for xi, vi in zip(x, v): ax[0].text(xi + (k - .5) * wd, vi + 0.012, f"{vi:.3f}", ha="center", fontsize=8, rotation=90)
gx = len(groups)
for j_, nm in enumerate(GATED):
    ax[0].bar(gx + j_ * 0.5, tp(nm), 0.4, yerr=[[tp(nm) - ci(BT[(nm, 'tau_tree')][0])[0]], [ci(BT[(nm, 'tau_tree')][0])[1] - tp(nm)]], color="#e07b39", capsize=3, label="gated MIX 12k" if j_ == 0 else None)
    ax[0].text(gx + j_ * 0.5, tp(nm) + 0.012, f"{tp(nm):.3f}", ha="center", fontsize=8, rotation=90)
ax[0].axhline(tp("B0"), color="k", ls=":", label=f"B0 {tp('B0'):.3f}")
ax[0].set_xticks(list(x) + [gx + 0.25]); ax[0].set_xticklabels([g[0] for g in groups] + [f"gated MIX\n(T1,A) g={GT} | (A,B) g={GM}"], fontsize=8)
lo_ = min(tp(n) for n in names) - 0.1; ax[0].set_ylim(lo_, max(tp(n) for n in names) + 0.12); ax[0].set_ylabel("macro tree tau, 8 eval sets (95% CI), axis truncated"); ax[0].set_title("(a) tau by arm, 3k vs 12k training prompts"); ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(alpha=.3, axis="y")
sty = {"MCL 3k (E7)": ("#fc9272", "--"), "MCL 12k": ("#cb181d", "-"), "seeds 3k (E7)": ("#9ecae1", "--"), "seeds 12k": ("#08519c", "-")}
for lab, (c, ls) in sty.items():
    g_ = [UG[(lab, d)] for d in range(1, 6)]; xs = np.arange(1, 6) + {"MCL 3k (E7)": -.06, "MCL 12k": -.02, "seeds 3k (E7)": .02, "seeds 12k": .06}[lab]
    ax[1].errorbar(xs, [t[0] for t in g_], yerr=[[t[0] - t[1] for t in g_], [t[2] - t[0] for t in g_]], color=c, ls=ls, marker="o", capsize=2, label=("MCL pair " if "MCL" in lab else "T1 seed pair ") + lab.split(" ", 1)[1])
ax[1].axhline(2.0, color="gray", ls=":", lw=1); ax[1].text(1.0, 2.05, "H9.2 threshold 2.0 (d=3)", fontsize=8, color="gray"); ax[1].axhline(0, color="gray", lw=.5)
ax[1].set_xlabel("depth d"); ax[1].set_ylabel("union@2 gain, points (95% CI)"); ax[1].set_title("(b) union gain by depth: MCL and seed pairs, 3k vs 12k"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
e7c = {t: json.load(open(os.path.join(RES, f"{t}.json"))) for t in ("e7_T1_lr1e-05_s0", "e7_T1_lr1e-05_s1", "e7_MCL2_lr1e-05_s0")}
for j, c, ls, l_ in [(e7c["e7_T1_lr1e-05_s0"], "#9ecae1", "--", "T1 3k (chain)"), (e7c["e7_T1_lr1e-05_s1"], "#c6dbef", "--", "T1s 3k (chain)"), (e7c["e7_MCL2_lr1e-05_s0"], "#fc9272", "--", "MCL2 3k (MIX tree)")]:
    ax[2].plot([c_["epoch"] for c_ in j["curve"]], [c_["sel"] for c_ in j["curve"]], ls, marker="o", ms=3, color=c, label=l_)
for tag, j in curves.items():
    c = {"T1": "#08519c", "T1s": "#3182bd", "MCL2": "#cb181d"}[j["arm"] if j["arm"] != "T1" or j["seed"] == 0 else "T1s"]
    ax[2].plot([c_["epoch"] for c_ in j["curve"]], [c_["sel"] for c_ in j["curve"]], marker="o", ms=4, color=c, label=f"{tag.split('_')[1] if False else {'T1':'T1-12k','T1s':'T1s-12k','MCL2':'MCL2-12k'}[j['arm'] if j['arm']!='T1' or j['seed']==0 else 'T1s']} ({'MIX tree' if j['val_mode']=='tree' else 'chain'})")
    ax[2].plot(j["best_step"] / j["steps_per_epoch"], j["best_val"], "*", color="k", ms=11)
ax[2].set_xlabel("epoch"); ax[2].set_ylabel("val tau (100-prompt sharegpt_val subset)"); ax[2].set_title("(c) validation curves (star = selected checkpoint)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e9.png"), dpi=110)
open(os.path.join(RES, "e9_report.txt"), "w").write("\n".join(out) + "\n")
