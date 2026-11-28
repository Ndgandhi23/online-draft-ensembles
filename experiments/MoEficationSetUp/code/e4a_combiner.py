"""E4a: logistic-regression combiner over pooled top-64 candidates of K=3 drafts. CPU only.
python code/e4a_combiner.py"""
import os, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
TEST = ["gsm_test", "spider", "mbpp"]; VAL = ["val_gsm", "val_spider"]; NS = [1, 2, 4]
SETS = {"views": [("V_final", 0), ("V24", 0), ("V16", 0)], "seeds": [("V_final", 0), ("V_final", 1), ("V_final", 2)]}
C = 24            # candidates kept per position (top by mean prob); also the scorer's training pool
rng = np.random.default_rng(0)
torch.set_num_threads(16)


def ld(a, s, sp): return dict(np.load(os.path.join(RES, f"e3_{a}_s{s}_{sp}.npz")))


def build(ds):
    """ds: list of K npz dicts. Returns cand ids [n,C], feats [n,C,F], base-order = by mean p (B3 order)."""
    K = len(ds); n = len(ds[0]["label"])
    CI, CF = [], []
    for s in range(0, n, 2048):
        sl = slice(s, s + 2048)
        I = [torch.tensor(d["ids64"][sl]).long() for d in ds]; P = [torch.tensor(d["p64"][sl]).float() for d in ds]
        cat = torch.cat(I, 1); m = cat.shape[0]; L = cat.shape[1]
        dup = (cat[:, :, None] == cat[:, None, :]).__and__(torch.tril(torch.ones(L, L, dtype=torch.bool), -1)).any(-1)
        p, rk = [], []
        for k in range(K):
            mt = cat[:, :, None] == I[k][:, None, :]
            p.append((mt * P[k][:, None, :]).sum(-1))
            rk.append(torch.where(mt.any(-1), mt.float().argmax(-1), torch.full((m, L), 64)).float())
        p = torch.stack(p, -1); rk = torch.stack(rk, -1)                   # [m,L,K]
        mean = p.mean(-1).masked_fill(dup, -1.0)
        top = mean.topk(C, -1).indices
        g = lambda t: torch.gather(t, 1, top[:, :, None].expand(-1, -1, K))
        pc, rc = g(p), g(rk)
        ent = torch.stack([torch.tensor(d["ent"][sl]).float() for d in ds], -1)[:, None, :].expand(-1, C, -1)
        # ent: use entropy of truncated top-64 distribution (renormalised)
        te = torch.stack([-(q / q.sum(1, keepdim=True).clamp_min(1e-12) * (q / q.sum(1, keepdim=True).clamp_min(1e-12)).clamp_min(1e-12).log()).sum(1) for q in P], -1)[:, None, :].expand(-1, C, -1)
        lp = pc.clamp_min(1e-8).log()
        f = torch.cat([lp, rc, te, lp * te, pc.max(-1, keepdim=True).values.clamp_min(1e-8).log(), pc.mean(-1, keepdim=True).clamp_min(1e-8).log()], -1)
        CI.append(torch.gather(cat, 1, top).numpy()); CF.append(f.numpy())
    return np.concatenate(CI), np.concatenate(CF)


def fnames(K):
    return [f"logp_{k}" for k in range(K)] + [f"rank_{k}" for k in range(K)] + [f"ent64_{k}" for k in range(K)] + \
           [f"logp_x_ent_{k}" for k in range(K)] + ["log_max_p", "log_mean_p"]


def pooled(ids8, y, N):
    """round-robin by rank, dedupe, first N unique. ids8 [n,K,R]"""
    n, K, R = ids8.shape
    cand = ids8.transpose(0, 2, 1).reshape(n, R * K)
    hit = np.zeros(n, bool)
    for i in range(n):
        seen = []
        for t in cand[i]:
            if t not in seen: seen.append(t)
            if len(seen) == N: break
        hit[i] = y[i] in seen
    return hit


def boot(a, b, pid, n=2000):
    u, inv = np.unique(pid, return_inverse=True)
    da = np.bincount(inv, weights=a.astype(float) - b, minlength=len(u)); cnt = np.bincount(inv, minlength=len(u)).astype(float)
    S = rng.integers(0, len(u), (n, len(u)))
    r = da[S].sum(1) / cnt[S].sum(1)
    return [float((a.astype(float) - b).mean()) * 100, *[float(x) * 100 for x in np.percentile(r, [2.5, 97.5])]]


res = {}; md = []
def W(s=""): print(s); md.append(s)

fused = {sp: ld("V_fused", 0, sp) for sp in TEST}
for name, arms in SETS.items():
    K = 3; fn = fnames(K)
    W(f"\n## Set: {name}  ({', '.join(f'{a}_s{s}' for a, s in arms)})")
    # train
    Xs, ys = [], []; vcov = {}
    for sp in VAL:
        ds = [ld(a, s, sp) for a, s in arms]; ci, cf = build(ds); y = ds[0]["label"]
        hit = ci == y[:, None]; vcov[sp] = float(hit.any(1).mean())
        Xs.append(cf.reshape(-1, cf.shape[-1])); ys.append(hit.reshape(-1))
    X = np.concatenate(Xs); Y = np.concatenate(ys)
    sc = StandardScaler().fit(X); clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), Y)
    coefs = dict(zip(fn, [float(c) for c in clf.coef_[0]]))
    W(f"train rows {len(Y)}, positives {int(Y.sum())}, val pool(top-{C}) coverage {vcov}")
    W("standardized coefficients: " + ", ".join(f"{k}={v:+.2f}" for k, v in coefs.items()))
    res[name] = {"coefs": coefs, "val_pool_cov": vcov, "test": {}}
    for sp in TEST:
        ds = [ld(a, s, sp) for a, s in arms]; y = ds[0]["label"]; pid = ds[0]["pid"]; n = len(y)
        ci, cf = build(ds)
        score = clf.decision_function(sc.transform(cf.reshape(-1, cf.shape[-1]))).reshape(n, C)
        order = np.argsort(-score, 1); cs = np.take_along_axis(ci, order, 1)
        H = {}
        for N in NS:
            H[f"combiner@{N}"] = (cs[:, :N] == y[:, None]).any(1)
            H[f"B3@{N}"] = (ci[:, :N] == y[:, None]).any(1)           # ci is sorted by mean p
            H[f"V_final@{N}"] = (ds[0]["ids"][:, :N] == y[:, None]).any(1)
            H[f"roundrobin@{N}"] = pooled(np.stack([d["ids"] for d in ds], 1), y, N)
            H[f"oracle@{N}"] = np.any([(d["ids"][:, :N] == y[:, None]).any(1) for d in ds], 0)
            if name == "views": H[f"V_fused@{N}"] = (fused[sp]["ids"][:, :N] == y[:, None]).any(1)
        tr = {"n": int(n), "cov%": {k: float(v.mean() * 100) for k, v in H.items()}}
        c = tr["cov%"]
        tr["gap_recovered@2"] = (c["combiner@2"] - c["V_final@2"]) / (c["oracle@2"] - c["V_final@2"])
        tr["boot"] = {}
        for N in [2, 4]:
            tr["boot"][f"comb-Vfinal@{N}"] = boot(H[f"combiner@{N}"], H[f"V_final@{N}"], pid)
            tr["boot"][f"comb-B3@{N}"] = boot(H[f"combiner@{N}"], H[f"B3@{N}"], pid)
        res[name]["test"][sp] = tr
    methods = ["V_final", "roundrobin", "B3", "combiner", "oracle"] + (["V_fused"] if name == "views" else [])
    W("\ncoverage@N (%)\n```"); W(f"{'set':9s}{'method':12s}" + "".join(f"{'@'+str(N):>7s}" for N in NS))
    for sp in TEST:
        for m in methods: W(f"{sp:9s}{m:12s}" + "".join(f"{res[name]['test'][sp]['cov%'][f'{m}@{N}']:7.2f}" for N in NS))
    W("```\n\ngap recovered @2 = (combiner - V_final)/(oracle - V_final)\n```")
    for sp in TEST:
        t = res[name]["test"][sp]; W(f"{sp:9s} {t['gap_recovered@2']*100:6.1f}%   (V_final {t['cov%']['V_final@2']:.2f}, comb {t['cov%']['combiner@2']:.2f}, oracle {t['cov%']['oracle@2']:.2f})")
    W("```\n\npaired bootstrap over prompts, pts [95% CI]\n```")
    for sp in TEST:
        for k, v in res[name]["test"][sp]["boot"].items(): W(f"{sp:9s} {k:18s} {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]")
    W("```")
    npass = sum(res[name]["test"][sp]["gap_recovered@2"] >= 0.30 for sp in TEST)
    res[name]["sets_passing"] = int(npass); res[name]["verdict"] = "PASS" if npass >= 2 else "FAIL"
    W(f"\nVerdict ({name}): {npass}/3 test sets recover >=30% at N=2 -> **{res[name]['verdict']}**")

json.dump(res, open(os.path.join(RES, "e4a_combiner.json"), "w"), indent=1)
open(os.path.join(RES, "e4a_report.md"), "w").write("# E4a combiner report\n" + f"Candidate pool per position: union of top-64, reduced to top-{C} by mean prob for scoring (train and test). Costs K=3x draft compute.\n" + "\n".join(md) + "\n")
