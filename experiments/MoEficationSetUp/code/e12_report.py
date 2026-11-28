"""E12 analysis. Stages (each caches to results/ or cache/e12/):
   python code/e12_report.py s1       # step 1: fit (a), (a)+(b); AUROC/logloss/calibration; H12.1; writes cache/e12/pred.pt
   python code/e12_report.py probe    # step 2: probe on h, (a)+(c); H12.2   (runs the z pass)
   python code/e12_report.py final    # step 3 tables + figure + results/e12_report.txt
"""
import os, sys, json, subprocess
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e12_signal import fmat, FEATS, EVAL, REF, KC, E12, probe_apply
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
dev = "cuda"; NB = 500
KEYS = {"a": FEATS["a"], "ab": FEATS["a"] + FEATS["b"], "ac": FEATS["a"] + FEATS["c"]}
OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); OUT.append(s)


def load_sig(s):
    return dict(np.load(os.path.join(E12, f"sig_{s}.npz")))


def rows(s, onchain_only, z=None):
    """flatten [N,D,KC] -> rows. returns dict of torch (cpu) tensors + label, pid."""
    g = load_sig(s); N = len(g["pid"]); D = 6
    dep = np.broadcast_to(np.arange(1, D + 1)[None, :, None], (N, D, KC)); rk = np.broadcast_to(np.arange(KC)[None, None], (N, D, KC))
    ctx = lambda x: np.broadcast_to(x[:, :, None], (N, D, KC))
    p = g["prob"]; logcp = ctx(g["logcpre"]) + np.log(np.clip(p, 1e-12, 1))
    d = dict(p=p, cp=np.exp(logcp), ent=ctx(g["ent"]), rank=rk, depth=dep, top1diff=ctx(g["top1diff"]), jsab=ctx(g["jsab"]), jsta=ctx(g["jsta"]),
             jstb=ctx(g["jstb"]), pA=g["pA"], pB=g["pB"], pid=ctx(g["pid"][:, None].repeat(D, 1)), label=g["label"], j=ctx(g["j"][:, None].repeat(D, 1)))
    if z is not None: d["zdis"] = ctx(z[:, :, 0]); d["zacc"] = ctx(z[:, :, 1])
    m = ctx(g["onchain"]) if onchain_only else np.ones((N, D, KC), bool)
    return {k: torch.from_numpy(np.ascontiguousarray(v[m])) for k, v in d.items()}


def fit_lr(tr, name, C=1.0):
    X = fmat(tr, KEYS[name]).numpy(); mu, sd = X.mean(0), X.std(0) + 1e-8
    lr = LogisticRegression(C=C, max_iter=1000).fit((X - mu) / sd, tr["label"].numpy().astype(int))
    return dict(keys=KEYS[name], mu=torch.tensor(mu), sd=torch.tensor(sd), w=torch.tensor(lr.coef_[0], dtype=torch.float32), b=float(lr.intercept_[0]))


def predict(m, d):
    X = fmat(d, m["keys"]); return torch.sigmoid(((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"])


def logloss_w(p, y, w):
    p = p.double().clamp(1e-7, 1 - 1e-7); l = -(y * torch.log(p) + (1 - y) * torch.log(1 - p)); return (w * l).sum(-1) / w.sum(-1)


def auroc_w(score, y, w):
    """score [n], y [n] (0/1), w [B,n] weights -> AUROC [B] (ties ignored)."""
    o = torch.argsort(score); y = y[o].double(); w = w[:, o]
    neg = w * (1 - y); cn = torch.cumsum(neg, 1) - neg
    pos = w * y
    return (pos * cn).sum(1) / (pos.sum(1) * neg.sum(1))


def evaluate(d, scores, deps, mode):
    """d: rows dict (one set); scores: {name: p}. Returns per group dict (point metrics + bootstrap weights metrics)."""
    pass


def boot_eval(sets_rows, scorers, nb=NB, seed=0):
    """sets_rows: {set: rows}; scorers: {name: fn(rows)->p}. Returns metrics[name][group] -> (point, boots[nb]) macro over sets.
    groups: 'd1'..'d6','d>=2' for auroc and logloss."""
    rng = np.random.default_rng(seed); groups = {f"d{k}": (lambda dp, k=k: dp == k) for k in range(1, 7)}; groups["d>=2"] = lambda dp: dp >= 2
    met = {n: {g: {"auc": [], "ll": []} for g in groups} for n in scorers}
    for s, d in sets_rows.items():
        pid = d["pid"].numpy(); u, inv = np.unique(pid, return_inverse=True); npid = len(u)
        idx = rng.integers(0, npid, (nb, npid)); Wp = np.zeros((nb, npid), np.float32); np.add.at(Wp, (np.arange(nb)[:, None], idx), 1)
        Wp = torch.from_numpy(Wp).to(dev); inv = torch.from_numpy(inv).to(dev); y = d["label"].float().to(dev); dp = d["depth"].to(dev)
        sc = {n: f(d) for n, f in scorers.items()}
        for g, sel in groups.items():
            m = sel(dp); yy = y[m]; ii = inv[m]
            if yy.sum() == 0 or (1 - yy).sum() == 0: continue
            for n in scorers:
                p = sc[n].to(dev)[m]; pt_w = torch.ones(1, len(yy), device=dev, dtype=torch.float64)
                a0 = auroc_w(p, yy, pt_w)[0].item(); l0 = logloss_w(p, yy, pt_w)[0].item()
                ab, lb = [], []
                for c0 in range(0, nb, 50):
                    w = Wp[c0:c0 + 50][:, ii].double()
                    ab.append(auroc_w(p, yy, w).cpu()); lb.append(logloss_w(p, yy, w).cpu())
                met[n][g]["auc"].append((a0, torch.cat(ab).numpy())); met[n][g]["ll"].append((l0, torch.cat(lb).numpy()))
        del Wp
    res = {}
    for n in scorers:
        res[n] = {}
        for g in groups:
            r = {}
            for k in ("auc", "ll"):
                L = met[n][g][k]; r[k] = (float(np.mean([x[0] for x in L])), np.mean([x[1] for x in L], 0))
            res[n][g] = r
    return res


def ci(x): return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def compare(res, a, b, grp):
    """b minus a: dAUC and relative logloss cut (a-b)/a with CIs."""
    da = res[b][grp]["auc"][1] - res[a][grp]["auc"][1]; d0 = res[b][grp]["auc"][0] - res[a][grp]["auc"][0]
    rl = (res[a][grp]["ll"][1] - res[b][grp]["ll"][1]) / res[a][grp]["ll"][1]; r0 = (res[a][grp]["ll"][0] - res[b][grp]["ll"][0]) / res[a][grp]["ll"][0]
    return dict(dauc=d0, dauc_ci=ci(da), rel_ll_cut=r0, rel_ll_ci=ci(rl))


def calib(p, y, nbin=10):
    """quantile bins -> (conf, acc, n), ECE"""
    p = p.numpy(); y = y.numpy().astype(float); o = np.argsort(p); bins = np.array_split(o, nbin)
    cs = [(p[b].mean(), y[b].mean(), len(b)) for b in bins]; n = len(p)
    return cs, float(sum(c[2] / n * abs(c[0] - c[1]) for c in cs))


def table(res, names, title):
    P(f"\n{title}"); P(f"{'':8s}" + "".join(f"{n:>24s}" for n in names))
    for g in ["d1", "d2", "d3", "d4", "d5", "d6", "d>=2"]:
        P(f"{g:8s}" + "".join(f"  AUC {res[n][g]['auc'][0]:.4f} LL {res[n][g]['ll'][0]:.4f}" for n in names))


def h121(res, a, b, tag):
    out = {}
    for g in ["d2", "d3", "d4", "d5", "d6", "d>=2"]:
        c = compare(res, a, b, g); out[g] = c
        P(f"  {tag} {g:5s}: dAUROC {c['dauc']:+.4f} [{c['dauc_ci'][0]:+.4f},{c['dauc_ci'][1]:+.4f}]  rel. logloss cut {100*c['rel_ll_cut']:+.2f}% [{100*c['rel_ll_ci'][0]:+.2f},{100*c['rel_ll_ci'][1]:+.2f}]")
    c = out["d>=2"]
    passed = (c["dauc"] >= 0.01 and c["dauc_ci"][0] > 0) or (c["rel_ll_cut"] >= 0.03 and c["rel_ll_ci"][0] > 0)
    return out, bool(passed)


def stage_s1():
    torch.manual_seed(0)
    tr_on = rows(REF, True); tr_all = rows(REF, False)
    P(f"=== Step 1: signal. Starts: every start position (stride 1), all exact sequences. val rows on-chain={len(tr_on['label'])} general={len(tr_all['label'])} ===")
    preds = {}
    for n in ("a", "ab"): preds[n] = fit_lr(tr_on, n)
    for n in ("a", "ab"): preds["T_" + n] = fit_lr(tr_all, n)
    names = KEYS["a"] and ["a", "ab"]
    for n in names:
        P(f"coef[{n}] (standardized): " + ", ".join(f"{k}={float(v):+.2f}" for k, v in zip(preds[n]["keys"], preds[n]["w"])))
    ev_on = {s: rows(s, True) for s in EVAL}
    res = boot_eval(ev_on, {n: (lambda d, n=n: predict(preds[n], d)) for n in names})
    table(res, names, "AUROC / logloss, on-chain parent rows (spec), macro over the 8 eval sets (per-set metric, then mean)")
    P("\nH12.1: (a)+(b) vs (a), paired bootstrap over prompts within sets (NB=%d), macro over sets" % NB)
    c1, passed = h121(res, "a", "ab", "(a)+(b)-(a)")
    P(f"H12.1 {'PASS' if passed else 'FAIL'}")
    # per-set breakdown at d>=2 (point)
    P("\nper-set d>=2 AUROC (a -> a+b):")
    for s in EVAL:
        d = ev_on[s]; m = d["depth"] >= 2; y = d["label"][m].float().to(dev)
        r = []
        for n in names:
            p = predict(preds[n], d)[m].to(dev); r.append(auroc_w(p, y, torch.ones(1, len(y), device=dev, dtype=torch.float64))[0].item())
        P(f"   {s:10s} {r[0]:.4f} -> {r[1]:.4f}   rows={len(y)}")
    # general (all teacher-path) rows, same comparison with the tree predictors
    ev_all = {s: rows(s, False) for s in EVAL}
    res_g = boot_eval(ev_all, {n: (lambda d, n=n: predict(preds["T_" + n], d)) for n in names}, nb=200)
    P("\nSupplementary: general rows (all teacher-path contexts, any parent rank; the distribution the dynamic tree sees), predictors fit on general val rows")
    table(res_g, names, "AUROC / logloss, general rows"); c2, p2 = h121(res_g, "a", "ab", "general (a)+(b)-(a)")
    # calibration of (a) by depth, pooled over eval sets (on-chain rows)
    cal = {}; P("\nCalibration of (a) (logistic on T1 features) and of the raw T1 node probability, pooled eval rows, on-chain parents; ECE (10 quantile bins)")
    pool = {k: torch.cat([ev_on[s][k] for s in EVAL]) for k in ev_on[EVAL[0]]}
    pa = predict(preds["a"], pool)
    for dd in range(1, 7):
        m = pool["depth"] == dd; cs, e = calib(pa[m], pool["label"][m]); cs2, e2 = calib(pool["p"][m], pool["label"][m]); cs3, e3 = calib(pool["cp"][m], pool["label"][m])
        # EAGLE-2 style: raw cumulative path prob as the acceptance score, compared to joint acceptance (all ancestors accepted too) is by construction conditional here
        cal[dd] = dict(curve=[[float(c[0]), float(c[1]), int(c[2])] for c in cs], ece=e, ece_raw_p=e2, ece_raw_cp=e3, curve_raw=[[float(c[0]), float(c[1]), int(c[2])] for c in cs2],
                       mean_pred=float(pa[m].mean()), mean_label=float(pool["label"][m].float().mean()))
        P(f"  depth {dd}: n={int(m.sum())}  base rate {cal[dd]['mean_label']:.3f}  ECE(a)={e:.4f}  ECE(raw node prob)={e2:.4f}  ECE(raw cum. path prob)={e3:.4f}")
    # by-rank calibration of raw p at depth>=2 (is it systematically over/under confident?)
    m = pool["depth"] >= 2
    P("  raw node-prob over-confidence (mean p - acc) at d>=2 by depth: " + ", ".join(f"d{dd}: {float(pool['p'][pool['depth']==dd].mean() - pool['label'][pool['depth']==dd].float().mean()):+.3f}" for dd in range(2, 7)))
    torch.save(preds, os.path.join(E12, "pred.pt"))
    json.dump(dict(res={n: {g: {k: [res[n][g][k][0], ci(res[n][g][k][1])] for k in ("auc", "ll")} for g in res[n]} for n in names}, h121=c1, h121_pass=passed, h121_general=c2, h121_general_pass=p2, cal=cal),
              open(os.path.join(RES, "e12_s1.json"), "w"), indent=1)
    open(os.path.join(RES, "e12_s1.txt"), "w").write("\n".join(OUT))


def stage_probe():
    s1 = json.load(open(os.path.join(RES, "e12_s1.json")))
    if not s1["h121_pass"]: P("H12.1 failed: step 2 not run."); return
    preds = torch.load(os.path.join(E12, "pred.pt"))
    h = torch.from_numpy(np.load(os.path.join("/dev/shm/djk255_e12", f"h_{REF}.npy"))); h = h[:len(load_sig(REF)["pid"])]   # [N,6,H] fp16 (tmpfs: /common/users quota was full)
    g = load_sig(REF); N = len(g["pid"]); pid = g["pid"]
    ydis = torch.from_numpy(g["top1diff"].astype(np.float32)); yacc = torch.from_numpy(g["label"][:, :, 0].astype(np.float32))
    hh = h.float(); mu = hh.mean(0, keepdim=True)[0] if False else hh.mean((0, 1)); sd = hh.std((0, 1)) + 1e-6
    # per-depth standardisation uses global mu/sd (same as probe_apply)
    u = np.unique(pid); rng = np.random.default_rng(0); fold_of = dict(zip(u, rng.integers(0, 5, len(u)))); fold = np.array([fold_of[p] for p in pid])
    Y = torch.stack([ydis, yacc], -1)                                                   # [N,6,2]
    def fit(Xtr, Ytr, lam, iters=60):
        W = torch.zeros(Xtr.shape[1], 2, device=dev, requires_grad=True); b = torch.zeros(2, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")
        def cl():
            opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ W + b, Ytr) + lam * (W ** 2).sum(); l.backward(); return l
        opt.step(cl); return W.detach(), b.detach()
    lams = [1e-4, 1e-3, 1e-2, 1e-1]; best = {}
    zcf = torch.zeros(N, 6, 2)
    Wd = torch.zeros(6, hh.shape[2], 2); bd = torch.zeros(6, 2); P("=== Step 2: probe on T1 hidden state (4096-d, no PCA), per-depth logistic probes, ridge chosen by 5-fold CV (folds by prompt) on sharegpt_val ===")
    for d in range(6):
        X = ((hh[:, d] - mu) / sd).to(dev); Yd = Y[:, d].to(dev); scores = {}
        for lam in lams:
            ll = 0.0; zz = torch.zeros(N, 2)
            for f in range(5):
                tr = torch.from_numpy(fold != f).to(dev); te = ~tr
                W, b = fit(X[tr], Yd[tr], lam); z = (X[te] @ W + b); zz[te.cpu()] = z.cpu()
                ll += torch.nn.functional.binary_cross_entropy_with_logits(z, Yd[te], reduction="sum").item()
            scores[lam] = (ll / (N * 2), zz)
        lam = min(scores, key=lambda k: scores[k][0]); best[d + 1] = lam; zcf[:, d] = scores[lam][1]
        W, b = fit(X, Yd, lam); Wd[d] = W.cpu(); bd[d] = b.cpu()
        P(f"  depth {d+1}: best ridge {lam:g}  cv logloss {scores[lam][0]:.4f}  (by lam: " + ", ".join(f"{k:g}:{v[0]:.4f}" for k, v in scores.items()) + ")")
    pr = dict(mu=mu.cpu(), sd=sd.cpu(), W=Wd, b=bd); torch.save(pr, os.path.join(E12, "probe.pt")); np.save(os.path.join(E12, f"z_{REF}_cf.npy"), zcf.numpy())
    del h, hh
    for s in EVAL: subprocess.run([sys.executable, os.path.join(HERE, "code", "e12_signal.py"), "--zpass", "--sets", s], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")})
    # fit (a)+(c): on-chain (spec) and general (tree). val z = cross-fitted (honest)
    zval = zcf.numpy(); tr_on = rows(REF, True, zval); tr_all = rows(REF, False, zval)
    preds["ac"] = fit_lr(tr_on, "ac"); preds["T_ac"] = fit_lr(tr_all, "ac")
    P("coef[ac]: " + ", ".join(f"{k}={float(v):+.2f}" for k, v in zip(preds["ac"]["keys"], preds["ac"]["w"])))
    zev = {s: np.load(os.path.join(E12, f"z_{s}.npy")) for s in EVAL}
    ev_on = {s: rows(s, True, zev[s]) for s in EVAL}
    # probe quality on eval contexts
    from sklearn.metrics import roc_auc_score
    P("probe zdis vs true top-1-differ AUROC by depth (eval sets pooled): " + ", ".join(
        f"d{d+1}:{roc_auc_score(np.concatenate([load_sig(s)['top1diff'][:, d] for s in EVAL]), np.concatenate([zev[s][:, d, 0] for s in EVAL])):.3f}" for d in range(6)))
    P("probe zacc vs T1 top-1 correct AUROC by depth: " + ", ".join(
        f"d{d+1}:{roc_auc_score(np.concatenate([load_sig(s)['label'][:, d, 0] for s in EVAL]), np.concatenate([zev[s][:, d, 1] for s in EVAL])):.3f}" for d in range(6)))
    names = ["a", "ab", "ac"]
    res = boot_eval(ev_on, {n: (lambda d, n=n: predict(preds[n], d)) for n in names})
    table(res, names, "AUROC / logloss, on-chain parent rows, 8 eval sets (macro)")
    P("\n(a)+(c) vs (a):"); cc, _ = h121(res, "a", "ac", "(a)+(c)-(a)")
    P("(a)+(b) vs (a) [step 1, repeated]:"); cb, _ = h121(res, "a", "ab", "(a)+(b)-(a)")
    # H12.2: recover >=50% of step-1 gain, in AUROC and logloss terms (d>=2)
    gA = cb["d>=2"]; gC = cc["d>=2"]
    fa = gC["dauc"] / gA["dauc"] if gA["dauc"] > 0 else float("nan"); fl = gC["rel_ll_cut"] / gA["rel_ll_cut"] if gA["rel_ll_cut"] > 0 else float("nan")
    # bootstrap CI on the recovery ratio (AUROC)
    da_c = res["ac"]["d>=2"]["auc"][1] - res["a"]["d>=2"]["auc"][1]; da_b = res["ab"]["d>=2"]["auc"][1] - res["a"]["d>=2"]["auc"][1]
    ratio = da_c / da_b
    P(f"H12.2: recovery of (a)+(b) gain by (a)+(c), d>=2: AUROC {fa:.2f} (boot 95% CI [{np.percentile(ratio,2.5):.2f},{np.percentile(ratio,97.5):.2f}]), logloss {fl:.2f}")
    p2 = bool(fa >= 0.5 and fl >= 0.5) if not (np.isnan(fa) or np.isnan(fl)) else False
    P(f"H12.2 {'PASS' if p2 else 'FAIL'} (needs >=50% of the step-1 gain; both AUROC and logloss recovery are reported; pass requires the metric(s) on which H12.1 passed)")
    torch.save(preds, os.path.join(E12, "pred.pt"))
    json.dump(dict(h122=dict(recovery_auc=fa, recovery_ll=fl, pass_=p2, ratio_ci=ci(ratio)), ac_vs_a=cc, best_ridge=best), open(os.path.join(RES, "e12_s2.json"), "w"), indent=1)
    open(os.path.join(RES, "e12_s2.txt"), "w").write("\n".join(OUT))


def stage_final():
    """Gate failed at H12.1 => steps 2/3 not run. Supplementary diagnostics (do not alter the gate), figure, report."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    s1 = json.load(open(os.path.join(RES, "e12_s1.json"))); preds = torch.load(os.path.join(E12, "pred.pt"))
    ev_on = {s: rows(s, True) for s in EVAL}; names = ["a", "ab"]
    sup = ["", "Supplementary diagnostics (not part of the gate)"]
    # (i) rank-0 children only: does disagreement help decide whether the TOP-1 draft token is accepted?
    r0 = {s: {k: v[d["rank"] == 0] for k, v in d.items()} for s, d in ev_on.items()}
    res0 = boot_eval(r0, {n: (lambda d, n=n: predict(preds[n], d)) for n in names}, nb=300)
    sup.append("(i) rank-0 children only (is T1's top-1 token accepted), on-chain parents, macro over 8 sets:")
    for g in ["d2", "d3", "d4", "d5", "d6", "d>=2"]:
        c = compare(res0, "a", "ab", g)
        sup.append(f"   {g:5s} AUROC a {res0['a'][g]['auc'][0]:.4f} -> a+b {res0['ab'][g]['auc'][0]:.4f}: d {c['dauc']:+.4f} [{c['dauc_ci'][0]:+.4f},{c['dauc_ci'][1]:+.4f}]; rel. logloss cut {100*c['rel_ll_cut']:+.2f}% [{100*c['rel_ll_ci'][0]:+.2f},{100*c['rel_ll_ci'][1]:+.2f}]")
    # (ii) raw signal check: disagreement is informative marginally but redundant given T1 confidence
    pool = {k: torch.cat([r0[s][k] for s in EVAL]) for k in r0[EVAL[0]]}; y = pool["label"].float(); dd = pool["depth"]
    sup.append("(ii) rank-0 acceptance rate by MCL top-1 disagreement and T1 confidence tercile (pooled eval, on-chain parents):")
    for d_ in (2, 3, 4):
        m = dd == d_; p = pool["p"][m]; q = torch.quantile(p, torch.tensor([1 / 3, 2 / 3])); terc = (p > q[0]).long() + (p > q[1]).long(); dis = pool["top1diff"][m].bool(); yy = y[m]
        sup.append(f"   depth {d_}: overall agree {float(yy[~dis].mean()):.3f} (n={int((~dis).sum())}) vs disagree {float(yy[dis].mean()):.3f} (n={int(dis.sum())});  by confidence tercile (low/mid/high) agree "
                   + "/".join(f"{float(yy[(~dis) & (terc == t)].mean()):.3f}" for t in range(3)) + " disagree " + "/".join(f"{float(yy[dis & (terc == t)].mean()):.3f}" for t in range(3)))
    # (iii) standalone AUROC of each feature at d>=2 (all rank rows, pooled eval sets)
    from sklearn.metrics import roc_auc_score
    allr = {k: torch.cat([ev_on[s][k] for s in EVAL]) for k in ev_on[EVAL[0]]}; m = allr["depth"] >= 2; yl = allr["label"][m].numpy()
    feats = {"T1 node prob": allr["p"][m], "T1 cum path prob": allr["cp"][m], "p_A(node tok)": allr["pA"][m], "p_B(node tok)": allr["pB"][m], "-JS(A,B)": -allr["jsab"][m], "-top1diff": -allr["top1diff"][m].float()}
    sup.append("(iii) standalone AUROC at d>=2 (all rank rows): " + ", ".join(f"{k} {roc_auc_score(yl, v.numpy()):.4f}" for k, v in feats.items()))
    # ---- static references that exist already (E9 simulator outputs), for panel (c) context only
    def tau(stem, key="tau_tree"): return float(np.mean([np.load(os.path.join(RES, f"{stem}_{s}.npz"))[key].mean() for s in EVAL]))
    st = tau("e9_T1k12"); ch = tau("e9_T1k12", "tau_chain"); mix = tau("e9_MIX_MCLAk12_MCLBk12")
    sup.append(f"(iv) reference (E9, macro over 8 sets): T1-12k static mc_sim_7b_63 tau={st:.3f}; T1-12k chain tau={ch:.3f}; naive MIX(MCL-A,B)-12k tau={mix:.3f}. Dynamic arms were NOT run (gate H12.1 failed).")
    # ---- figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 5)); cm = plt.get_cmap("viridis")
    for d_ in range(1, 7):
        c = np.array(s1["cal"][str(d_)]["curve"]); ax[0].plot(c[:, 0], c[:, 1], "o-", color=cm((d_ - 1) / 6), label=f"depth {d_} (ECE {s1['cal'][str(d_)]['ece']:.3f})", ms=4)
    ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("predicted acceptance, (a) logistic"); ax[0].set_ylabel("observed acceptance"); ax[0].set_title("(a) calibration of (a) by depth (8 eval sets pooled)"); ax[0].legend(fontsize=8)
    w = 0.38; ds = np.arange(1, 7)
    for i, (n, lab) in enumerate([("a", "(a) T1 confidence"), ("ab", "(a)+(b) + MCL disagreement")]):
        ax[1].bar(ds + (i - .5) * w, [s1["res"][n][f"d{d_}"]["auc"][0] for d_ in ds], w, label=lab, color=["#4c72b0", "#dd8452"][i])
    ax[1].set_ylim(0.90, 0.96); ax[1].set_xlabel("depth"); ax[1].set_ylabel("AUROC (macro over 8 sets)"); ax[1].set_title("(b) AUROC by depth; (a)+(c) not run (gate failed)"); ax[1].legend(fontsize=8)
    for d_ in ds: ax[1].text(d_, 0.9035, f"+{s1['res']['ab'][f'd{d_}']['auc'][0]-s1['res']['a'][f'd{d_}']['auc'][0]:.4f}", ha="center", fontsize=7)
    bars = [("static\nmc_sim_7b_63", st), ("chain", ch), ("naive MIX\n(MCL A,B)", mix)]
    ax[2].bar(range(3), [b[1] for b in bars], color="#8c8c8c"); ax[2].set_xticks(range(3)); ax[2].set_xticklabels([b[0] for b in bars], fontsize=8)
    ax[2].set_ylim(min(b[1] for b in bars) - 0.3, max(b[1] for b in bars) + 0.2)
    for i, b in enumerate(bars): ax[2].text(i, b[1] + 0.01, f"{b[1]:.3f}", ha="center", fontsize=8)
    ax[2].set_title("(c) tau: dynamic-tree arms NOT RUN (H12.1 failed)\nE9 references only", fontsize=10); ax[2].set_ylabel("tau (macro, 8 sets)")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e12.png"), dpi=110)
    txt = open(os.path.join(RES, "e12_s1.txt")).read() + "\n" + "\n".join(sup) + "\n"
    verdict = ["", "=== Gate decisions ===", f"H12.1: {'PASS' if s1['h121_pass'] else 'FAIL'}; d>=2 (a)+(b) vs (a): dAUROC {s1['h121']['d>=2']['dauc']:+.4f} [{s1['h121']['d>=2']['dauc_ci'][0]:+.4f},{s1['h121']['d>=2']['dauc_ci'][1]:+.4f}] (needs >=0.01), rel. logloss cut {100*s1['h121']['d>=2']['rel_ll_cut']:.2f}% [{100*s1['h121']['d>=2']['rel_ll_ci'][0]:.2f},{100*s1['h121']['d>=2']['rel_ll_ci'][1]:.2f}] (needs >=3%).",
               "Step 2 (probe, H12.2) and step 3 (dynamic trees, H12.3): NOT RUN, per the binding gate 'Steps 2 and 3 run only if H12.1 passes'. (The step-3 text in the brief says to run step 3 if H12.1 passes, even when H12.2 fails; it has no clause for H12.1 failing.)"]
    open(os.path.join(RES, "e12_report.txt"), "w").write(txt + "\n".join(verdict) + "\n"); print(txt + "\n".join(verdict))


if __name__ == "__main__":
    {"s1": stage_s1, "probe": stage_probe, "final": stage_final}[sys.argv[1]]()
