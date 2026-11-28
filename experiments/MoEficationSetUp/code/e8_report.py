"""E8 report: tables, H8.1-H8.4 verdicts, figure. python code/e8_report.py"""
import os, sys, json, re, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results"); LOGS = os.path.join(HERE, "logs"); VIEWS = os.path.join(HERE, "cache", "views")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
OOD, CODE = ["cnndm", "nq", "mtbench"], ["humaneval", "mbpp", "spider"]
NB = 2000; C = 0.24 / 6.7
# LoRA overhead: rank-32 LoRA on gate/up/down (r*(in+out) MACs each) vs head MACs/token (fc + qkvo + gate/up/down)
LORA_MACS = 3 * 32 * (4096 + 11008); HEAD_MACS = 2 * 4096 * 4096 + 4 * 4096 ** 2 + 3 * 4096 * 11008
C_EFF = C * (1 + LORA_MACS / HEAD_MACS)
import torch
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def jl(p):
    p = os.path.join(RES, p); return json.load(open(p)) if os.path.exists(p) else None
sel = jl("e8a_select.json")
k2runs = {j["eps"]: j for j in (jl(os.path.basename(f)) for f in glob.glob(os.path.join(RES, "e8_K2_eps*.json"))) if not j["frozen"]}
k2f = [j for j in (jl(os.path.basename(f)) for f in glob.glob(os.path.join(RES, "e8_K2_eps*_frozen.json")))]
k1 = jl("e8_K1.json")
EPS_CH = max(k2runs, key=lambda e: k2runs[e]["best_val"]); G_K2 = k2runs[EPS_CH]["best_g"]; G_K2F = k2f[0]["best_g"] if k2f else None
PAIRS = [("T1", "MCLA"), ("T1", "MCLB"), ("T1", "T1s"), ("MCLA", "MCLB")]
GP = {p: sel[f"{p[0]}+{p[1]}"]["best_g"] for p in PAIRS}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_sim
PL = {g: e6_sim.partner_levels(g)[0] for g in (1, 2, 3)}
# arm -> (npz stem, F levels, c per level, has_chain)
ARMS = {
    "B0": ("e6_B0", 5, C, True), "T1": ("e7_T1", 5, C, True), "T1s": ("e7_T1s", 5, C, True), "MCLA": ("e7_MCLA", 5, C, True), "MCLB": ("e7_MCLB", 5, C, True),
    "K1 control": ("e8_K1.0", 5, C, True),                                  # single LoRA can be merged into the weights -> plain head cost
    "K2 expert0 tree": ("e8_K2.0", 5, C_EFF, True), "K2 expert1 tree": ("e8_K2.1", 5, C_EFF, True),
    f"K2 gated g={G_K2} (main, eps={EPS_CH:g})": (f"e8_MIX_K2.0_K2.1_g{G_K2}", 5, C_EFF, False),
}
if k2f:
    ARMS.update({"K2F expert0 tree": ("e8_K2F.0", 5, C_EFF, True), "K2F expert1 tree": ("e8_K2F.1", 5, C_EFF, True),
                 f"K2F gated g={G_K2F} (frozen trunk)": (f"e8_MIX_K2F.0_K2F.1_g{G_K2F}", 5, C_EFF, False)})
for (a, b) in PAIRS: ARMS[f"E8a {a}+{b} g={GP[(a,b)]}"] = (f"e8_MIX_{a}_{b}_g{GP[(a,b)]}", 5 + PL[GP[(a, b)]], C, False)
MAIN = f"K2 gated g={G_K2} (main, eps={EPS_CH:g})"
MAINF = f"K2F gated g={G_K2F} (frozen trunk)" if k2f else None
def stem_of(n): return ARMS[n][0]
D = {}
for n, (stem, *_r) in ARMS.items():
    for s in EVAL:
        p = os.path.join(RES, f"{stem}_{s}.npz"); assert os.path.exists(p), p; D[(n, s)] = dict(np.load(p))
rng = np.random.default_rng(0); W = {}
for s in EVAL:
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
BT = {(n, k): boot(n, k) for n in ARMS for k in (["tau_tree"] + (["tau_chain"] if ARMS[n][3] else []))}
def tp(n, k="tau_tree"): return BT[(n, k)][1]
def fd(a, b, k="tau_tree"):
    bs = BT[(a, k)][0] - BT[(b, k)][0]; pt = tp(a, k) - tp(b, k); lo, hi = ci(bs); return pt, lo, hi
def fs(a, b, k="tau_tree"):
    pt, lo, hi = fd(a, b, k); return f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]"
def spd_b(n): return BT[(n, "tau_tree")][0] / (1 + ARMS[n][1] * ARMS[n][2])
def spd(n): return tp(n) / (1 + ARMS[n][1] * ARMS[n][2])

P("=== E8 report ===")
P(f"Cost model: speedup = tau/(1+F*c). c={C:.5f} (0.24B/6.7B). LoRA overhead: rank-32 on gate/up/down = {LORA_MACS/1e6:.3f}M MACs/token vs head {HEAD_MACS/1e6:.1f}M MACs/token = +{100*LORA_MACS/HEAD_MACS:.2f}% -> c_eff={C_EFF:.5f}.")
P("F = sequential draft forward levels per cycle: 5 for one head/one trunk (root prefix forward + depth-1..4 internal-node levels). E8a pairs use two separate heads run serially, F = 5 + partner levels (exact count from e6_sim.partner_levels) = "
  + ", ".join(f"g={g}: 5+{PL[g]}" for g in (2, 3)) + ". K1 control: one LoRA merged into the weights, plain head cost. K2: F=5, c_eff.")
P("KERNEL-LATENCY CAVEAT: the K2 estimate assumes each level is ONE batched trunk forward where nodes of expert 0 and expert 1 use their own LoRA. Both experts keep their own feature chain, so at depths >= g up to ~2x the nodes per level are processed "
  "(11 vs 25-node-budget forwards; see node-forward counts below) and the two LoRAs need either grouped/batched-LoRA kernels or two small extra matmul launches per level. At draft batch sizes the head is memory-bound, so extra nodes are nearly free, but launch overhead is NOT modeled. "
  "'K2 serial' row = pessimistic bound where the experts run as two sequential forwards (F=10).")
P(f"Node forwards per cycle (partner, incl. root): g=2: {e6_sim.partner_levels(2)[1]}, g=3: {e6_sim.partner_levels(3)[1]}; primary: 11 (10 internal non-root nodes + root).\n")
P(f"Selected: eps={EPS_CH:g} (val best: " + ", ".join(f"eps={e:g}: {k2runs[e]['best_val']:.4f}@step{k2runs[e]['best_step']}/g{k2runs[e]['best_g']}" for e in sorted(k2runs)) + f"), g={G_K2}")
P("E8a g per pair (val): " + "; ".join(f"{a}+{b}: g=2 {sel[f'{a}+{b}']['2']:.4f}, g=3 {sel[f'{a}+{b}']['3']:.4f}, g=1(naive) {sel[f'{a}+{b}']['1']:.4f} -> g={GP[(a,b)]}" for a, b in PAIRS))
P("val own-tree tau: " + ", ".join(f"{k} {v:.4f}" for k, v in sel["own"].items()) + "\n")
P("--- training curves (val = 100-prompt sharegpt_val subset tree tau; K2: max over g in {2,3}; e0/e1 = single-expert trees) ---")
for j in list(k2runs.values()) + k2f + ([k1] if k1 else []):
    P(f"{j['tag']}: steps={j['steps']} best step={j['best_step']} (epoch {j['best_step']/j['steps_per_epoch']:.2f}) g={j['best_g']} val={j['best_val']:.4f} step0(T1)={j['step0_val']:.4f} wall={j['wall']:.0f}s")
    P("   epoch:sel  " + " ".join(f"{c['epoch']:.2f}:{c['sel']:.3f}" for c in j["curve"]))
    if j["K"] == 2:
        P("   e0 tree " + " ".join(f"{c['epoch']:.2f}:{c['e0_tree']:.3f}" for c in j["curve"])); P("   e1 tree " + " ".join(f"{c['epoch']:.2f}:{c['e1_tree']:.3f}" for c in j["curve"]))
        P("   g2/g3   " + " ".join(f"{c['epoch']:.2f}:{c['g2']:.3f}/{c['g3']:.3f}" for c in j["curve"])); P(f"   train win share expert0: overall {j['win_overall']:.3f}, by unroll step {np.round(j['win_final'],3).tolist()}")

names = list(ARMS)
P("\n--- macro tau (8 eval sets), 95% paired-bootstrap CI over prompts; speedup = tau/(1+F*c) ---")
P(f"{'arm':44s}{'tree tau':>9s}{'  95% CI':>16s}{'chain tau':>10s}{'  F':>4s}{'speedup':>9s}{'  95% CI':>16s}")
for n in names:
    c1 = ci(BT[(n, 'tau_tree')][0]); s1 = ci(spd_b(n)); ch = f"{tp(n,'tau_chain'):.3f}" if ARMS[n][3] else "-"
    P(f"{n:44s}{tp(n):9.3f}  [{c1[0]:.3f},{c1[1]:.3f}]{ch:>10s}{ARMS[n][1]:4d}{spd(n):9.3f}  [{s1[0]:.3f},{s1[1]:.3f}]")
ser = f"K2 serial (F=10) {MAIN}"
P(f"{'K2 main if experts run serially (F=10)':44s}{tp(MAIN):9.3f}{'':16s}{'-':>10s}{10:4d}{tp(MAIN)/(1+10*C_EFF):9.3f}")
P("\n--- per-set tree tau ---")
P(f"{'set':10s}" + "".join(f"{n[:22]:>24s}" for n in names))
for s in EVAL: P(f"{s:10s}" + "".join(f"{D[(n,s)]['tau_tree'].mean():24.3f}" for n in names))
P(f"{'MACRO':10s}" + "".join(f"{tp(n):24.3f}" for n in names))
P("\n--- per-set chain tau (single drafts) ---")
cn = [n for n in names if ARMS[n][3]]
P(f"{'set':10s}" + "".join(f"{n[:16]:>18s}" for n in cn))
for s in EVAL: P(f"{s:10s}" + "".join(f"{D[(n,s)]['tau_chain'].mean():18.3f}" for n in cn))
P(f"{'MACRO':10s}" + "".join(f"{tp(n,'tau_chain'):18.3f}" for n in cn))

# ------------------------------------------------ union gain / disagreement
def hits(x):
    ids, t = x["chain_ids"].astype(np.int64), x["teach"]
    return ids, t, ids[:, :, 0] == t, (ids[:, :, :2] == t[:, :, None]).any(-1)
def pair_depth(a, b, d):
    ia, t, h1a, h2a = hits(a); ib, _, h1b, h2b = hits(b); m = np.ones(len(t), bool)
    for k in range(d - 1): m &= h1a[:, k] & h1b[:, k]
    a1, a2, b1 = ia[:, d - 1, 0], ia[:, d - 1, 1], ib[:, d - 1, 0]; td = t[:, d - 1]
    u = np.where(a1 != b1, (td == a1) | (td == b1), (td == a1) | (td == a2))
    return dict(m=m, u=u & m, A=h2a[:, d - 1] & m, B=h2b[:, d - 1] & m, dis=(a1 != b1) & m)
# E7 arms for comparison (MCL-A/B, T1/T1s) are in ARMS; the E8c experts are 'K2 expert0/1 tree'
SP = [("K2 expert0 tree", "K2 expert1 tree", "E8c experts"), ("MCLA", "MCLB", "MCL-A/B (E7)"), ("T1", "T1s", "T1/T1s (seeds)")]
if k2f: SP.append(("K2F expert0 tree", "K2F expert1 tree", "E8c frozen-trunk experts"))
UG = {}
P("\n--- per-depth union gain (E6b method, points) and top-1 disagreement (%), conditioned on both chains correct through d-1; macro over 8 sets ---")
for A_, B_, lab in SP:
    P(f"Pair {lab}")
    for d in range(1, 6):
        gs, ds = [], []
        for s in EVAL:
            q = pair_depth(D[(A_, s)], D[(B_, s)], d); w = W[s][0]; n_ = w @ pp(s, q["m"])
            U_, Aa, Bb = w @ pp(s, q["u"]), w @ pp(s, q["A"]), w @ pp(s, q["B"])
            gs.append(100 * (U_ / n_ - np.maximum(Aa / n_, Bb / n_))); ds.append(100 * (w @ pp(s, q["dis"])) / n_)
        gs, ds = np.array(gs).mean(0), np.array(ds).mean(0)
        UG[(lab, d)] = (gs.mean(), *ci(gs), ds.mean(), *ci(ds)); r = UG[(lab, d)]
        P(f" d={d} union gain {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}]   top-1 disagreement {r[3]:.2f}% [{r[4]:.2f},{r[5]:.2f}]")
# win shares
ws8, ws7 = jl("e8_winshare_K2.json"), jl("e7_winshare.json"); WS = {}
def pooled(ws):
    n = np.zeros(3); w = np.zeros(3)
    for s in EVAL: n += np.array(ws[s]["n"]); w += np.array(ws[s]["winA"]) * np.array(ws[s]["n"])
    return w / n, float(w.sum() / n.sum())
if ws8:
    P("\n--- win shares at evaluation (share of positions where expert/head A has lower unrolled loss; ties to A), unroll steps 1/2/3, pooled over 8 eval sets ---")
    for lab, ws in [("E8c K2 expert0", ws8), ("E7 MCL-A", ws7)]:
        by, ov = pooled(ws); WS[lab] = (by, ov); P(f"{lab:16s}: by step {np.round(by,3).tolist()} overall {ov:.3f} (less-used share {min(ov,1-ov):.3f})")
    P("E8c per set winA by step: " + "; ".join(f"{s} {np.round(ws8[s]['winA'],3).tolist()}" for s in EVAL))
    P("E8c mean unrolled loss expert0 / expert1 (pooled): " + str([np.round(np.average([ws8[s]['lossA'][k] for s in EVAL], weights=[ws8[s]['n'][k] for s in EVAL]), 4) for k in range(3)]) + " / " + str([np.round(np.average([ws8[s]['lossB'][k] for s in EVAL], weights=[ws8[s]['n'][k] for s in EVAL]), 4) for k in range(3)]))

# ------------------------------------------------ hypotheses
P("\n=== Hypothesis verdicts ===")
e8a_names = [f"E8a {a}+{b} g={GP[(a,b)]}" for a, b in PAIRS]
val_best = max(PAIRS, key=lambda p: sel[f"{p[0]}+{p[1]}"][str(GP[p])]); vb = f"E8a {val_best[0]}+{val_best[1]} g={GP[val_best]}"
ev_best = max(e8a_names, key=tp)
for lab, nm in [("val-selected best pair", vb), ("eval-best pair (optimistic)", ev_best)]:
    d = fd(nm, "T1"); P(f"H8.1 [{lab}] {nm}: tau {tp(nm):.3f}, minus T1 {fs(nm,'T1')} (rule >= +0.03, CI>0) -> {'PASS' if d[0]>=0.03 and d[1]>0 else 'FAIL'}   speedup {spd(nm):.3f} vs T1 {spd('T1'):.3f}")
for nm in e8a_names: P(f"   {nm}: tau {tp(nm):.3f}  minus T1 {fs(nm,'T1')};  minus partner-free primary own tree: {fs(nm, nm.split()[1].split('+')[0] if nm.split()[1].split('+')[0] in ARMS else 'T1')}; F={ARMS[nm][1]} speedup {spd(nm):.3f}")
d1 = UG[("E8c experts", 3)][3]; dref = UG[("T1/T1s (seeds)", 3)][3]; dm = UG[("MCL-A/B (E7)", 3)][3]
less = WS["E8c K2 expert0"][1] if ws8 else None; less = min(less, 1 - less) if less is not None else None
ok2a = d1 >= 2 * dref; ok2b = less is not None and less >= 0.20
P(f"H8.2: top-1 disagreement at d=3: E8c experts {d1:.2f}% vs T1/T1s {dref:.2f}% (ratio {d1/max(dref,1e-9):.2f}, need >=2) -> {'ok' if ok2a else 'fail'}; [E7 MCL-A/B {dm:.2f}%]; less-used expert win share {less if less is None else round(less,3)} (need >=0.20) -> {'ok' if ok2b else 'fail'} => {'PASS' if ok2a and ok2b else 'FAIL'}")
d_t1 = fd(MAIN, "T1"); d_k1 = fd(MAIN, "K1 control"); best_ref = "T1" if tp("T1") >= tp("K1 control") else "K1 control"; d_ref = fd(MAIN, best_ref)
sp_ratio = spd(MAIN) / spd("T1"); sb = spd_b(MAIN) / spd_b("T1") - 1
ok3a = d_ref[0] >= 0.05 and d_ref[1] > 0 and d_t1[1] > 0 and d_k1[1] > 0; ok3b = sp_ratio >= 1.01
P(f"H8.3 (main): K2 gated tau {tp(MAIN):.3f}; minus T1 {fs(MAIN,'T1')}; minus K1 control {fs(MAIN,'K1 control')}; vs max ({best_ref}) {d_ref[0]:+.3f} [{d_ref[1]:+.3f},{d_ref[2]:+.3f}] (need >=+0.05, CI>0) -> {'ok' if ok3a else 'fail'}")
P(f"      speedup K2 {spd(MAIN):.3f} vs T1 {spd('T1'):.3f}: ratio {sp_ratio:.4f} (CI of relative change [{ci(sb)[0]*100:+.2f}%,{ci(sb)[1]*100:+.2f}%]); need >= +1% -> {'ok' if ok3b else 'fail'} => {'PASS' if ok3a and ok3b else 'FAIL'}")
P(f"      other: K2 expert0 tree minus T1 {fs('K2 expert0 tree','T1')}; K1 control minus T1 {fs('K1 control','T1')}; K2 gated minus K2 expert0 tree {fs(MAIN,'K2 expert0 tree')}; K2 e1 tree minus T1 {fs('K2 expert1 tree','T1')}")
if k2f: P(f"      frozen-trunk ablation: tau {tp(MAINF):.3f}; minus T1 {fs(MAINF,'T1')}; minus K2 main {fs(MAINF,MAIN)}; speedup {spd(MAINF):.3f}")
# H8.4: gain over T1 by entropy quartile and domain
GAINS = {}
def gain_stats(nm, ref="T1"):
    res = dict(set={}, q4={}, nq4={})
    for s in EVAL:
        meta = torch.load(os.path.join(VIEWS, f"{s}_meta.pt")); pid, j = D[(nm, s)]["pid"], D[(nm, s)]["j"]
        ent = meta["ent"].float().numpy(); poff = meta["poff"].numpy(); lo = meta["lo"].numpy()
        ix = poff[pid] + (j - lo[pid]); assert ix.min() >= 0 and (ix < poff[pid + 1]).all(), s
        e = ent[ix]; q4 = e >= np.percentile(e, 75)
        diff = D[(nm, s)]["tau_tree"].astype(float) - D[(ref, s)]["tau_tree"].astype(float); w = W[s][0]
        res["set"][s] = (w @ pp(s, diff)) / (w @ W[s][3]); res["q4"][s] = (w @ pp(s, diff * q4)) / (w @ pp(s, q4)); res["nq4"][s] = (w @ pp(s, diff * ~q4)) / (w @ pp(s, ~q4))
    return res
P("\nH8.4: gain over T1 (tree tau) per set; entropy-Q4 = top quartile of meta 'ent' at the start position, per set")
for nm in [MAIN] + ([MAINF] if k2f else []) + ["K1 control"]:
    G = gain_stats(nm); GAINS[nm] = G; P(f"[{nm}]")
    P(f"{'set':10s}{'all':>26s}{'Q4':>26s}{'Q1-3':>26s}")
    for s in EVAL: P(f"{s:10s}" + "".join(f"{np.mean(G[k][s]):+10.3f} [{ci(G[k][s])[0]:+.3f},{ci(G[k][s])[1]:+.3f}]  " for k in ("set", "q4", "nq4")))
    mac = {k: np.mean([G[k][s] for s in EVAL], 0) for k in ("set", "q4", "nq4")}
    P(f"{'MACRO':10s}" + "".join(f"{mac[k].mean():+10.3f} [{ci(mac[k])[0]:+.3f},{ci(mac[k])[1]:+.3f}]  " for k in ("set", "q4", "nq4")))
    dq = mac["q4"] - mac["nq4"]; do = np.mean([G["set"][s] for s in OOD], 0) - np.mean([G["set"][s] for s in CODE], 0)
    P(f"   Q4 gain - Q1-3 gain = {dq.mean():+.3f} [{ci(dq)[0]:+.3f},{ci(dq)[1]:+.3f}];  OOD(cnndm,nq,mtbench) gain {np.mean([G['set'][s] for s in OOD]).mean():+.3f} vs code(humaneval,mbpp,spider) {np.mean([G['set'][s] for s in CODE]).mean():+.3f}: diff {do.mean():+.3f} [{ci(do)[0]:+.3f},{ci(do)[1]:+.3f}]")
    if nm == MAIN: ok4 = dq.mean() > 0 and ci(dq)[0] > 0 and do.mean() > 0 and ci(do)[0] > 0; P(f"H8.4 verdict (K2 main; needs both differences > 0 with CI > 0): {'PASS' if ok4 else 'FAIL'}")

P("\n--- macro paired tree-tau differences (95% CI) ---")
for a, b in [("T1", "B0"), ("K1 control", "T1"), (MAIN, "T1"), (MAIN, "B0"), ("K2 expert0 tree", "T1"), ("K2 expert1 tree", "T1")] + [(n, "T1") for n in e8a_names]: P(f"{a:44s} - {b:5s}: {fs(a,b)}")
P("\n--- wall times ---")
for j in list(k2runs.values()) + k2f + ([k1] if k1 else []): P(f"train {j['tag']}: {j['wall']:.0f}s")
for f in sorted(glob.glob(os.path.join(LOGS, "e8_sim_*.log"))):
    ws_ = [int(x) for x in re.findall(r"wall=(\d+)s", open(f).read())]; P(f"simulate {os.path.basename(f)}: {sum(ws_)}s over {len(ws_)} sets")

# ------------------------------------------------ figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 3, figsize=(21, 11.5))
show = ["B0", "T1", "K1 control"] + e8a_names + ["K2 expert0 tree", "K2 expert1 tree", MAIN] + ([MAINF] if k2f else [])
lab = lambda n: n.replace(" (main, eps=", "\n(main eps=").replace(" (frozen trunk)", "\n(frozen trunk)").replace("E8a ", "E8a\n")
col = lambda n: "#555555" if n == "B0" else "#1f77b4" if n == "T1" else "#7fb3d5" if n == "K1 control" else "#e07b39" if n.startswith("E8a") else "#2ca02c" if n == MAIN else "#98df8a" if "K2F" in n else "#b2df8a"
for a_, (fn, ttl, xl) in zip(ax[0, :2], [(lambda n: (tp(n), ci(BT[(n, 'tau_tree')][0])), "(a1) macro tree tau", "tau (8 sets, 95% CI)"), (lambda n: (spd(n), ci(spd_b(n))), "(a2) speedup estimate tau/(1+F c)", "speedup")]):
    v = [fn(n)[0] for n in show]; lo = [fn(n)[0] - fn(n)[1][0] for n in show]; hi = [fn(n)[1][1] - fn(n)[0] for n in show]
    a_.barh(range(len(show)), v, xerr=[lo, hi], color=[col(n) for n in show], capsize=3); a_.set_yticks(range(len(show))); a_.set_yticklabels([lab(n) for n in show], fontsize=7.5)
    a_.set_xlim(min(v) - 0.12 if "tau" in ttl and "speed" not in ttl else min(v) - 0.25, max(v) + 0.05); a_.invert_yaxis(); a_.grid(alpha=.3, axis="x"); a_.set_xlabel(xl + " (axis truncated)"); a_.set_title(ttl)
    for i, x in enumerate(v): a_.text(x + 0.004, i, f"{x:.3f}", va="center", fontsize=7.5)
# (b) union gain & disagreement by depth
cs = {"E8c experts": "#2ca02c", "MCL-A/B (E7)": "#d62728", "T1/T1s (seeds)": "#1f77b4", "E8c frozen-trunk experts": "#98df8a"}
for lab_, c in cs.items():
    if (lab_, 1) not in UG: continue
    g = [UG[(lab_, d)] for d in range(1, 6)]; x = np.arange(1, 6)
    ax[0, 2].errorbar(x, [t[0] for t in g], yerr=[[t[0] - t[1] for t in g], [t[2] - t[0] for t in g]], color=c, marker="o", capsize=2, label=lab_)
    ax[1, 0].errorbar(x, [t[3] for t in g], yerr=[[t[3] - t[4] for t in g], [t[5] - t[3] for t in g]], color=c, marker="s", capsize=2, label=lab_)
ax[0, 2].set_title("(b1) union@2 gain by depth (points)"); ax[0, 2].set_xlabel("depth"); ax[0, 2].axhline(0, color="gray", lw=.5); ax[0, 2].legend(fontsize=8); ax[0, 2].grid(alpha=.3)
ax[1, 0].set_title("(b2) top-1 disagreement by depth (%)"); ax[1, 0].set_xlabel("depth"); ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=.3)
# (c) per-set gain over T1
arms_c = [("K1 control", "#7fb3d5")] + [(vb, "#e07b39"), (MAIN, "#2ca02c")] + ([(MAINF, "#98df8a")] if k2f else [])
wd = 0.8 / len(arms_c); x = np.arange(len(EVAL))
for i, (nm, c) in enumerate(arms_c):
    G = GAINS.get(nm) or gain_stats(nm); GAINS[nm] = G
    m_ = [np.mean(G["set"][s]) for s in EVAL]; l_ = [ci(G["set"][s]) for s in EVAL]
    ax[1, 1].bar(x + i * wd, m_, wd, yerr=[[a - b[0] for a, b in zip(m_, l_)], [b[1] - a for a, b in zip(m_, l_)]], color=c, capsize=2, label=lab(nm).replace("\n", " "))
ax[1, 1].set_xticks(x + wd * (len(arms_c) - 1) / 2); ax[1, 1].set_xticklabels(EVAL, rotation=25); ax[1, 1].axhline(0, color="k", lw=.6); ax[1, 1].legend(fontsize=7); ax[1, 1].grid(alpha=.3, axis="y")
ax[1, 1].set_title("(c) per-set tree-tau gain over T1 (95% CI)"); ax[1, 1].set_ylabel("tau gain")
# (d) val curves
for j, c, l_ in [(k2runs[e], cc, f"K2 eps={e:g}") for e, cc in zip(sorted(k2runs), ["#2ca02c", "#17a589"])] + [(k1, "#7fb3d5", "K1")] + ([(k2f[0], "#98df8a", "K2 frozen")] if k2f else []):
    ax[1, 2].plot([c_["epoch"] for c_ in j["curve"]], [c_["sel"] for c_ in j["curve"]], marker="o", color=c, label=l_)
ax[1, 2].axhline(k1["step0_val"], color="#1f77b4", ls=":", label="T1 (step 0)"); ax[1, 2].set_title("(d) validation tree tau (val subset)"); ax[1, 2].set_xlabel("epoch"); ax[1, 2].legend(fontsize=8); ax[1, 2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e8.png"), dpi=110)
open(os.path.join(RES, "e8_report.txt"), "w").write("\n".join(out) + "\n")
