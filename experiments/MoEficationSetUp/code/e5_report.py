"""E5 report (offline, no GPU): routing readouts, tables, bootstrap, hypotheses, figure.   python code/e5_report.py"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
EVALS = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
ALL = EVALS + ["sharegpt_val"]
NS = (1, 2, 4)
M = 16
NB = 2000
out_lines = []
def P(s=""):
    print(s); out_lines.append(str(s))

def ld(c, s):
    return np.load(os.path.join(RES, f"e5_{c}_{s}.npz"))

# ---------------------------------------------------------------- structure of each set
STR, DATA = {}, {}
for s in ALL:
    z = ld("B0", s)
    u, start, cnt = np.unique(z["pid"], return_index=True, return_counts=True)
    req = np.repeat(np.arange(len(u)), cnt)
    pos = np.arange(len(req)) - start[req]
    STR[s] = dict(start=start, cnt=cnt, req=req, pos=pos, n=len(u), label=z["label"], pid=z["pid"])

def cand_names(K):
    return ["D1b", "B0"] + [f"K{K}_SP{k+1}" for k in range(K)]       # D1b first: wins ties

def get(c, s):
    if (c, s) not in DATA:
        z = ld(c, s)
        top, lab = z["top"], z["label"][:, None]
        DATA[(c, s)] = dict(t1=z["t1"], hit={N: (top[:, :N] == lab).any(1) for N in NS})
    return DATA[(c, s)]

def req_mean(x, s):
    st = STR[s]
    return np.bincount(st["req"], weights=x, minlength=st["n"]) / st["cnt"]

def first_m_loss(c, s):
    st = STR[s]
    msk = st["pos"] < M
    return np.bincount(st["req"][msk], weights=get(c, s)["t1"][msk], minlength=st["n"]) / np.minimum(st["cnt"], M)

# ---------------------------------------------------------------- routing
def assemble(s, cands, choice, long_ok=None):
    """choice [n_req] index into cands. Positions < M use D1b; requests with cnt <= M entirely D1b."""
    st = STR[s]
    d1 = cands.index("D1b")
    ch = choice.copy(); ch[st["cnt"] <= M] = d1
    cp = ch[st["req"]]
    cp = np.where(st["pos"] < M, d1, cp)
    H = {N: np.stack([get(c, s)["hit"][N] for c in cands]) for N in NS}
    return {N: H[N][cp, np.arange(len(cp))].astype(float) for N in NS}, ch

def route_loss(s, cands):
    L = np.stack([first_m_loss(c, s) for c in cands], 1)
    return L.argmin(1)

def cluster(K):
    return np.load(os.path.join(RES, f"e5_cluster_K{K}.npz"))

def route_centroid(s, cands, K):
    cz = cluster(K)
    emb = (np.load(os.path.join(RES, f"e5_emb_{s}.npy")) - cz["mu"]) / cz["sd"]
    d = np.linalg.norm(emb[:, None] - cz["centroids"][None], axis=-1)
    near = d.argmin(1); dm = d.min(1)
    idx = np.array([cands.index(f"K{K}_SP{k+1}") for k in range(K)])[near]
    return np.where(dm > float(cz["thr"]), cands.index("B0"), idx), dm > float(cz["thr"])

def oracle(s, cands):
    st = STR[s]; res = {}; chs = {}
    for N in NS:
        sc = np.stack([req_mean(get(c, s)["hit"][N].astype(float), s) for c in cands], 1)
        ch = sc.argmax(1)                                           # ties -> D1b (first)
        H = np.stack([get(c, s)["hit"][N] for c in cands])
        res[N] = H[ch[st["req"]], np.arange(len(st["req"]))].astype(float); chs[N] = ch
    return res, chs

METHODS = {}   # name -> {set: {N: hit}}
ROUTE = {}     # name -> {set: (cands, choice)}
def add_plain(name, c):
    METHODS[name] = {s: {N: get(c, s)["hit"][N].astype(float) for N in NS} for s in ALL}
add_plain("B0", "B0"); add_plain("D1b", "D1b"); add_plain("D1b-long", "D1b-long")
Ks = [K for K in (4, 8) if os.path.exists(os.path.join(RES, f"e5_K{K}_SP{K}_mbpp.npz"))]
for K in Ks:
    sfx = "" if K == 4 else "-K8"
    cands = cand_names(K)
    for nm in ("GS-loss", "GS-centroid", "ORACLE-req"):
        METHODS[nm + sfx] = {}; ROUTE[nm + sfx] = {}
    for s in ALL:
        h, ch = assemble(s, cands, route_loss(s, cands)); METHODS["GS-loss" + sfx][s] = h; ROUTE["GS-loss" + sfx][s] = (cands, ch)
        c2, ood = route_centroid(s, cands, K); h, ch = assemble(s, cands, c2); METHODS["GS-centroid" + sfx][s] = h; ROUTE["GS-centroid" + sfx][s] = (cands, ch)
        h, chs = oracle(s, cands); METHODS["ORACLE-req" + sfx][s] = h; ROUTE["ORACLE-req" + sfx][s] = (cands, chs[1])
    if K == 4:
        METHODS["G-only-loss"] = {}; ROUTE["G-only-loss"] = {}
        g = ["D1b", "B0"]
        for s in ALL:
            h, ch = assemble(s, g, route_loss(s, g)); METHODS["G-only-loss"][s] = h; ROUTE["G-only-loss"][s] = (g, ch)

# ---------------------------------------------------------------- bootstrap
rng = np.random.default_rng(0)
IDX = {s: rng.integers(0, STR[s]["n"], (NB, STR[s]["n"])) for s in ALL}
PS = {}  # per set per method per N: per-prompt hit sums
def boot_sets(name, N):
    """returns point [n_set], boot [n_set, NB] of set means (prompt-resampled, position-weighted)"""
    pt, bt = [], []
    for s in EVALS:
        st = STR[s]
        a = np.bincount(st["req"], weights=METHODS[name][s][N], minlength=st["n"]); c = st["cnt"].astype(float)
        pt.append(a.sum() / c.sum())
        bt.append(a[IDX[s]].sum(1) / c[IDX[s]].sum(1))
    return np.array(pt), np.array(bt)
BOOT = {}
def B(name, N):
    if (name, N) not in BOOT: BOOT[(name, N)] = boot_sets(name, N)
    return BOOT[(name, N)]
def diff(a, b, N, s=None):
    """(point, lo, hi) in percentage points; s=None -> macro over EVALS, else a set name"""
    pa, ba = B(a, N); pb, bb = B(b, N)
    if s is None:
        d, bd = (pa - pb).mean(), (ba - bb).mean(0)
    else:
        i = EVALS.index(s); d, bd = pa[i] - pb[i], ba[i] - bb[i]
    return 100 * d, 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
def fd(t): return f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
def cov(name, N, s=None):
    p, _ = B(name, N); return 100 * (p.mean() if s is None else p[EVALS.index(s)])

def val_cov(name, N):
    s = "sharegpt_val"; return 100 * METHODS[name][s][N].mean()

# ---------------------------------------------------------------- reporting
order = ["B0", "D1b", "D1b-long", "GS-loss", "GS-centroid", "G-only-loss", "ORACLE-req"]
order += [m for m in ("GS-loss-K8", "GS-centroid-K8", "ORACLE-req-K8") if m in METHODS]
J = {a: json.load(open(os.path.join(RES, f"e5_{a}.json"))) for a in ("D1b", "D1b-long")}
S = J["D1b"]["S"]

P("=== MAIN TABLE: macro-average over 8 eval sets (coverage %, diff vs B0 in points with 95% paired-bootstrap CI) ===")
P(f"{'method':16s} " + "  ".join(f"cov@{N:<1d}  diff-vs-B0@{N:<1d}        " for N in NS) + "  sharegpt_val cov@1/2/4")
for m in order:
    P(f"{m:16s} " + "  ".join(f"{cov(m,N):5.2f}  {fd(diff(m,'B0',N)) if m!='B0' else '-':24s}" for N in NS)
      + "  " + "/".join(f"{val_cov(m,N):.2f}" for N in NS))
for N in NS:
    P(); P(f"=== per-set coverage@{N} (%) ===")
    P(f"{'method':16s} " + " ".join(f"{s[:9]:>9s}" for s in EVALS) + "     macro | val")
    for m in order:
        P(f"{m:16s} " + " ".join(f"{cov(m,N,s):9.2f}" for s in EVALS) + f" {cov(m,N):9.2f} | {val_cov(m,N):.2f}")

P(); P("=== HYPOTHESES ===")
d51 = diff("D1b", "B0", 2)
P(f"H5.1 D1b-B0 macro cov@2 = {fd(d51)} pts (rule: >= +0.5 and CI lo > 0) -> {'PASS' if d51[0]>=0.5 and d51[1]>0 else 'FAIL'}")
d52 = {s: diff("D1b", "B0", 2, s) for s in EVALS}
worst = min(d52, key=lambda s: d52[s][0])
P("H5.2 per-set D1b-B0 @2: " + ", ".join(f"{s} {fd(d52[s])}" for s in EVALS))
P(f"     worst = {worst} {d52[worst][0]:+.2f} (rule: no set worse than -0.5) -> {'PASS' if all(v[0]>=-0.5 for v in d52.values()) else 'FAIL'}; sets violating: {[s for s in EVALS if d52[s][0] < -0.5]}")
d53 = diff("GS-loss", "D1b-long", 2)
g53 = {s: diff("GS-loss", "B0", 2, s) for s in EVALS}
okb = all(v[0] >= -0.5 for v in g53.values())
P(f"H5.3 GS-loss - D1b-long macro cov@2 = {fd(d53)} (rule: >= +0.5 and CI lo > 0): {'ok' if d53[0]>=0.5 and d53[1]>0 else 'not met'}")
P("     GS-loss - B0 per set @2: " + ", ".join(f"{s} {fd(g53[s])}" for s in EVALS))
P(f"     all sets >= -0.5: {'ok' if okb else 'not met'}; violating: {[s for s in EVALS if g53[s][0] < -0.5]} -> {'PASS' if (d53[0]>=0.5 and d53[1]>0 and okb) else 'FAIL'}")

def mi_bits(labels, chosen, nl, nc):
    J_ = np.zeros((nl, nc))
    np.add.at(J_, (labels, chosen), 1); J_ /= J_.sum()
    pl, pc = J_.sum(1, keepdims=True), J_.sum(0, keepdims=True)
    nz = J_ > 0
    return float((J_[nz] * np.log2(J_[nz] / (pl @ pc)[nz])).sum())

def routing(name):
    cands = ROUTE[name][EVALS[0]][0]
    lab, ch = [], []
    tab = np.zeros((len(EVALS) + 1, len(cands)))
    for i, s in enumerate(EVALS + ["sharegpt_val"]):
        c = ROUTE[name][s][1]
        tab[i] = np.bincount(c, minlength=len(cands)) / len(c)
        if s in EVALS:
            lab.append(np.full(len(c), i)); ch.append(c)
    lab, ch = np.concatenate(lab), np.concatenate(ch)
    spec = np.array([cc.startswith("K") for cc in cands])
    return cands, tab, mi_bits(lab, ch, len(EVALS), len(cands)), float(spec[ch].mean())
RT = {}
for nm in [m for m in ("GS-loss", "GS-centroid", "G-only-loss", "GS-loss-K8", "GS-centroid-K8") if m in METHODS]:
    RT[nm] = routing(nm)
mi, fs = RT["GS-loss"][2], RT["GS-loss"][3]
P(f"H5.4 GS-loss: dataset-candidate MI over eval sets = {mi:.3f} bits (>= 0.3), specialist share of eval requests = {100*fs:.1f}% (>= 30%) -> {'PASS' if mi>=0.3 and fs>=0.3 else 'FAIL'}")

P(); P("=== SECONDARY COMPARISONS (diff in points, 95% CI) ===")
pairs = [("D1b-long", "D1b", "D1b-long vs D1b"), ("GS-loss", "GS-centroid", "GS-loss vs GS-centroid"), ("GS-loss", "G-only-loss", "GS-loss vs G-only-loss"),
         ("ORACLE-req", "GS-loss", "ORACLE-req vs GS-loss (gap)"), ("GS-loss", "D1b", "GS-loss vs D1b"), ("GS-centroid", "D1b-long", "GS-centroid vs D1b-long"),
         ("G-only-loss", "D1b", "G-only-loss vs D1b"), ("G-only-loss", "B0", "G-only-loss vs B0")]
if "GS-loss-K8" in METHODS:
    pairs += [("GS-loss-K8", "D1b-long", "GS-loss K8 vs D1b-long"), ("GS-loss-K8", "GS-loss", "GS-loss K8 vs K4"), ("GS-centroid-K8", "GS-centroid", "GS-centroid K8 vs K4"),
              ("GS-centroid-K8", "D1b-long", "GS-centroid K8 vs D1b-long"), ("ORACLE-req-K8", "GS-loss-K8", "ORACLE-req K8 vs GS-loss K8 (gap)")]
for a, b, lab in pairs:
    P(f"{lab:38s} " + "  ".join(f"@{N}: {fd(diff(a,b,N)):24s}" for N in NS))
P("K8 per-set GS-loss-K8 - B0 @2: " + (", ".join(f"{s} {diff('GS-loss-K8','B0',2,s)[0]:+.2f}" for s in EVALS) if "GS-loss-K8" in METHODS else "n/a"))

P(); P("=== ROUTING TABLES (fraction of requests; rows = eval set) ===")
for nm, (cands, tab, mi_, fs_) in RT.items():
    P(f"-- {nm}: MI(eval-set; candidate) = {mi_:.3f} bits; routed to specialists (eval sets pooled) = {100*fs_:.1f}%")
    P(f"{'set':13s}" + "".join(f"{c.replace('_SP','/SP'):>9s}" for c in cands) + "  spec%")
    for i, s in enumerate(EVALS + ["sharegpt_val"]):
        sp = sum(tab[i][j] for j, c in enumerate(cands) if c.startswith("K"))
        P(f"{s:13s}" + "".join(f"{v:9.3f}" for v in tab[i]) + f"  {100*sp:5.1f}")
P(); P("-- ORACLE-req choice (cov@1) share of requests, eval sets pooled:")
cands, _ = ROUTE["ORACLE-req"][EVALS[0]]
allc = np.concatenate([ROUTE["ORACLE-req"][s][1] for s in EVALS])
P("  " + ", ".join(f"{c}: {np.mean(allc==i):.3f}" for i, c in enumerate(cands)))

# cluster contents
P(); P("=== CLUSTERS (sharegpt_train) ===")
lines = [json.loads(l) for l in open(os.path.join(HERE, "cache", "responses_sharegpt_train.jsonl"))]
cnt_tr = STR_tr = np.unique(np.load(os.path.join(RES, "e5_emb_sharegpt_train.npy"))[:, 0], return_counts=True)[1].sum()
ntr = np.load(os.path.join(RES, "e5_cluster_K4.npz"))["labels"].shape[0]
# pid -> line index check: response length (chars) vs number of cached positions, same order as jsonl
import torch
pidtr = torch.load(os.path.join(HERE, "cache", "sharegpt_train.pt"))["pid"].numpy()
npos = np.bincount(pidtr)
rlen = np.array([len(l["response"]) for l in lines])
from scipy.stats import spearmanr
P(f"pid->line check: {len(lines)} jsonl lines, {len(npos)} pids; spearman(response chars, #positions) with pid=line index: {spearmanr(npos, rlen)[0]:.3f} (shuffled-control {spearmanr(npos, np.random.default_rng(0).permutation(rlen))[0]:+.3f})")
def user_text(p):
    t = p.split("USER:", 1)[-1].rsplit("ASSISTANT:", 1)[0].strip()
    return t.replace("\n", " ")[:150]
for K in Ks:
    cz = cluster(K); P(f"-- K={K}: thr(95th pct of train distances)={float(cz['thr']):.2f}  (z-scored 4096-d embedding, euclid)")
    for k in range(K):
        mem = np.where(cz["labels"] == k)[0]
        ex = np.random.default_rng(k).choice(mem, 3, replace=False)
        P(f"  cluster {k+1}: n={len(mem)} prompts, {int(npos[mem].sum())} positions, p95 dist={cz['p95'][k]:.1f}, mean response positions {npos[mem].mean():.0f}")
        for e in ex: P(f"      [pid {e}] {user_text(lines[e]['prompt'])}")

# costs
P(); P("=== COSTS ===")
def overhead(s, ncand):
    st = STR[s]; n = st["cnt"].astype(float)
    return np.where(n > M, ncand * M / n, 0.0).mean()
for K in Ks:
    oh = np.mean([overhead(s, K + 2) for s in EVALS])
    P(f"K={K}: GS-loss routing overhead = ({K}+2) cand x {M} positions / request positions, mean over requests (no routing for requests <= {M} positions), eval sets avg = {100*oh:.1f}% of one request's FFN forwards"
      + "  per set: " + ", ".join(f"{s} {100*overhead(s,K+2):.1f}%" for s in EVALS))
P(f"G-only-loss overhead (2 cand): {100*np.mean([overhead(s,2) for s in EVALS]):.1f}%; GS-centroid: embedding is the mean of the 16 positions' ffn_in (already computed) + K distance evals, ~0 FFN forwards")
P(f"training steps: B0 0 | D1b {J['D1b']['steps']} (S={S}) | D1b-long {J['D1b-long']['steps']} | " + " | ".join(
    f"K={K} specialists {json.load(open(os.path.join(RES, f'e5_SP_K{K}.json')))['steps']} (sum {sum(json.load(open(os.path.join(RES, f'e5_SP_K{K}.json')))['steps'])}; GS total = S + sum)" for K in Ks))
P("wall (s): " + ", ".join(f"{a} {J[a]['wall_s']}" for a in J) + ", " + ", ".join(
    f"SP_K{K} {json.load(open(os.path.join(RES, f'e5_SP_K{K}.json')))['wall_s']}" for K in Ks))

# ---------------------------------------------------------------- figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
meths = ["D1b", "D1b-long", "GS-loss", "GS-centroid", "G-only-loss", "ORACLE-req"]
cols = ["#7f7f7f", "#bdbdbd", "#1b7837", "#762a83", "#e08214", "#2166ac"]
fig, ax = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw=dict(width_ratios=[2.1, 1]))
xs = np.arange(len(EVALS) + 1); w = 0.13
for i, (m, c) in enumerate(zip(meths, cols)):
    v = [cov(m, 2, s) - cov("B0", 2, s) for s in EVALS] + [cov(m, 2) - cov("B0", 2)]
    ax[0].bar(xs + (i - 2.5) * w, v, w, label=m, color=c)
ax[0].axhline(0, color="k", lw=0.8); ax[0].set_xticks(xs); ax[0].set_xticklabels(EVALS + ["MACRO"], rotation=30, ha="right")
ax[0].set_ylabel("coverage@2 minus B0 (points)"); ax[0].set_title("E5: coverage@2 relative to the public EAGLE head (B0)"); ax[0].legend(ncol=3, fontsize=9)
cands, tab, _, _ = RT["GS-loss"]
im = ax[1].imshow(tab, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax[1].set_xticks(range(len(cands))); ax[1].set_xticklabels([c.replace("K4_", "") for c in cands], rotation=30, ha="right")
ax[1].set_yticks(range(len(EVALS) + 1)); ax[1].set_yticklabels(EVALS + ["sharegpt_val"])
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]):
        ax[1].text(j, i, f"{tab[i,j]:.2f}", ha="center", va="center", fontsize=9, color="white" if tab[i, j] > 0.5 else "black")
ax[1].set_title("GS-loss routing: fraction of requests"); fig.colorbar(im, ax=ax[1], fraction=0.046)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e5.png"), dpi=150)
open(os.path.join(RES, "e5_report.txt"), "w").write("\n".join(out_lines))
