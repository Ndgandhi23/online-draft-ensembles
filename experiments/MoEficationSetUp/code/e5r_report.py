"""E5r report (offline): early-stopped D1b*/specialists, routing variants, tests, figure.   python code/e5r_report.py"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
EVALS = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
ALL = EVALS + ["sharegpt_val"]
NS = (1, 2, 4); NB = 2000
out_lines = []
def P(s=""):
    print(s); out_lines.append(str(s))
J = lambda n: json.load(open(os.path.join(RES, n)))
INITJ = J("e5r_INIT.json"); INIT = "B0" if INITJ["INIT"] == "B0" else "D1bstar"
SPJ = {K: J(f"e5r_SP_K{K}.json") for K in (4, 8) if os.path.exists(os.path.join(RES, f"e5r_SP_K{K}.json"))}
Ks = list(SPJ)

def path(c, s): return os.path.join(RES, f"e5_B0_{s}.npz" if c == "B0" else f"e5r_{c}_{s}.npz")
STR, DATA = {}, {}
for s in ALL:
    z = np.load(path("B0", s)); u, start, cnt = np.unique(z["pid"], return_index=True, return_counts=True)
    req = np.repeat(np.arange(len(u)), cnt)
    STR[s] = dict(start=start, cnt=cnt, req=req, pos=np.arange(len(req)) - start[req], n=len(u))
def get(c, s):
    if (c, s) not in DATA:
        z = np.load(path(c, s)); lab = z["label"][:, None]
        DATA[(c, s)] = dict(t1=z["t1"], hit={N: (z["top"][:, :N] == lab).any(1) for N in NS})
    return DATA[(c, s)]
def req_mean(x, s): return np.bincount(STR[s]["req"], weights=x, minlength=STR[s]["n"]) / STR[s]["cnt"]
def first_m_loss(c, s, m):
    st = STR[s]; k = st["pos"] < m
    return np.bincount(st["req"][k], weights=get(c, s)["t1"][k], minlength=st["n"]) / np.minimum(st["cnt"], m)

def survivors(K): return [f"K{K}_SP{c['k']}" for c in SPJ[K]["clusters"] if c["survives"]]
def cands_for(K): return [INIT] + [c for c in ("B0", "D1bstar") if c != INIT] + survivors(K)

def assemble(s, cands, choice, m):
    """first m positions (and whole requests with <= m positions) use INIT; the rest the chosen candidate"""
    st = STR[s]; d0 = cands.index(INIT)
    ch = np.where(st["cnt"] <= m, d0, choice)
    cp = np.where(st["pos"] < m, d0, ch[st["req"]])
    H = {N: np.stack([get(c, s)["hit"][N] for c in cands]) for N in NS}
    return {N: H[N][cp, np.arange(len(cp))].astype(float) for N in NS}, ch

def dist(s, K):
    cz = np.load(os.path.join(RES, f"e5_cluster_K{K}.npz"))
    emb = (np.load(os.path.join(RES, f"e5_emb_{s}.npy")) - cz["mu"]) / cz["sd"]
    return np.linalg.norm(emb[:, None] - cz["centroids"][None], axis=-1), float(cz["thr"])

def route_loss(s, cands, m, allowed=None):
    L = np.stack([first_m_loss(c, s, m) for c in cands], 1)
    if allowed is not None: L = np.where(allowed, L, np.inf)
    return L.argmin(1)
def spec_idx(cands, K, k):
    n = f"K{K}_SP{k+1}"; return cands.index(n) if n in cands else cands.index("B0")
def route_centroid(s, cands, K):
    d, thr = dist(s, K); near = d.argmin(1)
    idx = np.array([spec_idx(cands, K, k) for k in range(K)])[near]
    return np.where(d.min(1) > thr, cands.index("B0"), idx)
def shortlist_mask(s, cands, K):
    d, _ = dist(s, K); two = np.argsort(d, 1)[:, :2]
    mask = np.zeros((len(d), len(cands)), bool)
    for c in ("B0", "D1bstar"): mask[:, cands.index(c)] = True
    for j in range(2):
        for k in range(K):
            n = f"K{K}_SP{k+1}"
            if n in cands: mask[two[:, j] == k, cands.index(n)] = True
    return mask
def oracle(s, cands):
    st = STR[s]; res = {}; ch1 = None
    for N in NS:
        sc = np.stack([req_mean(get(c, s)["hit"][N].astype(float), s) for c in cands], 1); ch = sc.argmax(1)
        H = np.stack([get(c, s)["hit"][N] for c in cands]); res[N] = H[ch[st["req"]], np.arange(len(st["req"]))].astype(float)
        if N == 1: ch1 = ch
    return res, ch1

METHODS, ROUTE, NCAND, SHORT = {}, {}, {}, {}
for nm, c in (("B0", "B0"), ("D1b*", "D1bstar")):
    METHODS[nm] = {s: {N: get(c, s)["hit"][N].astype(float) for N in NS} for s in ALL}
def put(nm, s, h, cands, ch, ncand):
    METHODS.setdefault(nm, {})[s] = h; ROUTE.setdefault(nm, {})[s] = (cands, ch); NCAND[nm] = ncand
for K in Ks:
    sf = "" if K == 4 else "-K8"; cands = cands_for(K); g = [INIT] + [c for c in ("B0", "D1bstar") if c != INIT]
    for s in ALL:
        for m in (8, 16):
            h, ch = assemble(s, cands, route_loss(s, cands, m), m); put(f"GS-loss-m{m}{sf}", s, h, cands, ch, len(cands))
            if K == 4:
                h, ch = assemble(s, g, route_loss(s, g, m), m); put(f"G-only-loss-m{m}", s, h, g, ch, 2)
        h, ch = assemble(s, cands, route_centroid(s, cands, K), 16); put(f"GS-centroid{sf}", s, h, cands, ch, 0)
        mk = shortlist_mask(s, cands, K)
        h, ch = assemble(s, cands, route_loss(s, cands, 8, mk), 8); put(f"GS-2stage{sf}", s, h, cands, ch, 4)
        h, ch1 = oracle(s, cands); put(f"ORACLE-req{sf}", s, h, cands, ch1, 0)
    NCAND[f"GS-2stage{sf}"] = 2 + min(2, len(survivors(K)))
    NCAND[f"GS-centroid{sf}"] = 0

rng = np.random.default_rng(0)
IDX = {s: rng.integers(0, STR[s]["n"], (NB, STR[s]["n"])) for s in ALL}
BOOT = {}
def B(name, N):
    if (name, N) not in BOOT:
        pt, bt = [], []
        for s in EVALS:
            st = STR[s]; a = np.bincount(st["req"], weights=METHODS[name][s][N], minlength=st["n"]); c = st["cnt"].astype(float)
            pt.append(a.sum() / c.sum()); bt.append(a[IDX[s]].sum(1) / c[IDX[s]].sum(1))
        BOOT[(name, N)] = (np.array(pt), np.array(bt))
    return BOOT[(name, N)]
def diff(a, b, N, s=None):
    pa, ba = B(a, N); pb, bb = B(b, N)
    if s is None: d, bd = (pa - pb).mean(), (ba - bb).mean(0)
    else: i = EVALS.index(s); d, bd = pa[i] - pb[i], ba[i] - bb[i]
    return 100 * d, 100 * np.percentile(bd, 2.5), 100 * np.percentile(bd, 97.5)
fd = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
def cov(n, N, s=None): p, _ = B(n, N); return 100 * (p.mean() if s is None else p[EVALS.index(s)])
val_cov = lambda n, N: 100 * METHODS[n]["sharegpt_val"][N].mean()

# ---------------------------------------------------------------- val curves & specialists
P(f"=== E5r: INIT = {INITJ['INIT']} (B0 val cov@1 {100*INITJ['b0_val_cov1']:.2f}); D1b* = lr {INITJ['best_lr']:g}, step {INITJ['best']['step']} (epoch {INITJ['best']['epoch']}), val cov@1 {100*INITJ['best']['cov1']:.2f} ===")
P("D1b val curve (sharegpt_val; step 0 = B0): epoch: cov@1 / cov@2 / T1")
for lr in (1e-5, 3e-5):
    j = J(f"e5r_D1b_lr{lr:g}.json")
    P(f" lr={lr:g}: " + " | ".join(f"{c['epoch']:g}: {100*c['cov1']:.2f}/{100*c['cov2']:.2f}/{c['t1']:.4f}" for c in j["curve"]) + f"   best step {j['best']['step']}")
for K in Ks:
    P(f"\n-- K={K} specialists (init {SPJ[K]['INIT']}); val cluster sizes (prompts) {SPJ[K]['val_cluster_sizes']}")
    for c in SPJ[K]["clusters"]:
        P(f" SP{c['k']}: train pos {c['n_train_pos']}, val prompts {c['n_val_prompts']} ({c['n_val_pos']} pos); init val cov@1 {100*c['init_val']['cov1']:.2f}; "
          f"best {100*c['best']['cov1']:.2f} (lr {c['best_lr']:g}, step {c['best']['step']}, {c['best']['epoch']:g} cluster-epochs) -> {'SURVIVES' if c['survives'] else 'pruned'}")
        for lr, cu in c["curves"].items():
            P(f"    lr={lr}: " + " ".join(f"{x['epoch']:g}:{100*x['cov1']:.2f}" for x in cu))
    P(f" survivors: {survivors(K)}")

order = ["B0", "D1b*"] + [m for m in METHODS if m not in ("B0", "D1b*")]
order = ["B0", "D1b*", "GS-loss-m8", "GS-loss-m16", "G-only-loss-m8", "G-only-loss-m16", "GS-centroid", "GS-2stage", "ORACLE-req"] + [m for m in order if m.endswith("K8")]
order = [m for m in order if m in METHODS]
ref = INIT if INIT == "B0" else "D1b*"; REF = "B0"
P(); P(f"=== MAIN TABLE: macro over 8 eval sets (coverage %, diff vs B0 with 95% paired-bootstrap CI). Control INIT = {INITJ['INIT']} ===")
P(f"{'method':18s} " + "  ".join(f"cov@{N}  diff@{N:<1d}                " for N in NS) + "  val cov@1/2/4")
for m in order:
    P(f"{m:18s} " + "  ".join(f"{cov(m,N):5.2f}  {fd(diff(m,'B0',N)) if m!='B0' else '-':23s}" for N in NS) + "  " + "/".join(f"{val_cov(m,N):.2f}" for N in NS))
for N in NS:
    P(); P(f"=== per-set coverage@{N} (%) ===")
    P(f"{'method':18s} " + " ".join(f"{s[:9]:>9s}" for s in EVALS) + "     macro | val")
    for m in order: P(f"{m:18s} " + " ".join(f"{cov(m,N,s):9.2f}" for s in EVALS) + f" {cov(m,N):9.2f} | {val_cov(m,N):.2f}")

# ---------------------------------------------------------------- routing stats
def mi_bits(lab, ch, nl, nc):
    Jt = np.zeros((nl, nc)); np.add.at(Jt, (lab, ch), 1); Jt /= Jt.sum()
    pl, pc = Jt.sum(1, keepdims=True), Jt.sum(0, keepdims=True); nz = Jt > 0
    return float((Jt[nz] * np.log2(Jt[nz] / (pl @ pc)[nz])).sum())
def routing(name):
    cands = ROUTE[name][EVALS[0]][0]; lab, ch = [], []; tab = np.zeros((len(ALL), len(cands)))
    for i, s in enumerate(EVALS + ["sharegpt_val"]):
        c = ROUTE[name][s][1]; tab[i] = np.bincount(c, minlength=len(cands)) / len(c)
        if s in EVALS: lab.append(np.full(len(c), i)); ch.append(c)
    lab, ch = np.concatenate(lab), np.concatenate(ch); spec = np.array([x.startswith("K") for x in cands])
    return cands, tab, mi_bits(lab, ch, len(EVALS), len(cands)), float(spec[ch].mean())
RT = {m: routing(m) for m in METHODS if m.startswith(("GS-", "G-only", "ORACLE"))}

GSV = [m for m in ("GS-loss-m8", "GS-loss-m16", "GS-centroid", "GS-2stage") if m in METHODS]
chosen = max(GSV, key=lambda m: val_cov(m, 2))
P(); P("=== HYPOTHESES (control = INIT, H5.1/H5.2 on D1b*) ===")
P("GS variant selection by sharegpt_val cov@2: " + ", ".join(f"{m} {val_cov(m,2):.2f}" for m in GSV) + f"  -> chosen: {chosen} (highest val cov@2; val also drove early stopping / pruning, so val numbers are optimistic)")
d51 = diff("D1b*", "B0", 2)
P(f"H5.1 D1b* - B0 macro cov@2 = {fd(d51)} (>= +0.5, CI lo > 0) -> {'PASS' if d51[0]>=0.5 and d51[1]>0 else 'FAIL'}")
d52 = {s: diff("D1b*", "B0", 2, s) for s in EVALS}
P("H5.2 per set: " + ", ".join(f"{s} {fd(d52[s])}" for s in EVALS))
P(f"     sets worse than -0.5: {[s for s in EVALS if d52[s][0] < -0.5]} -> {'PASS' if all(v[0]>=-0.5 for v in d52.values()) else 'FAIL'}")
d53 = diff(chosen, INIT if INIT == 'B0' else 'D1b*', 2); g53 = {s: diff(chosen, "B0", 2, s) for s in EVALS}
okb = all(v[0] >= -0.5 for v in g53.values())
P(f"H5.3 {chosen} - INIT({INITJ['INIT']}) macro cov@2 = {fd(d53)} (>= +0.5, CI lo > 0): {'ok' if d53[0]>=0.5 and d53[1]>0 else 'not met'}")
P("     vs B0 per set: " + ", ".join(f"{s} {fd(g53[s])}" for s in EVALS))
P(f"     all sets >= B0 - 0.5: {'ok' if okb else 'not met'} {[s for s in EVALS if g53[s][0] < -0.5]} -> {'PASS' if (d53[0]>=0.5 and d53[1]>0 and okb) else 'FAIL'}")
mi, fs = RT[chosen][2], RT[chosen][3]
P(f"H5.4 {chosen}: MI = {mi:.3f} bits (>= 0.3), specialists chosen on {100*fs:.1f}% of eval requests (>= 30%) -> {'PASS' if mi>=0.3 and fs>=0.3 else 'FAIL'}")
for m in GSV: P(f"     [{m}] MI {RT[m][2]:.3f} bits, specialist share {100*RT[m][3]:.1f}%, GS-INIT macro@2 {fd(diff(m,'B0',2))} vs B0")

P(); P("=== SECONDARY COMPARISONS (points, 95% CI) ===")
pairs = [("D1b*", "B0", "D1b* vs B0"), ("GS-loss-m8", "GS-loss-m16", "GS-loss m8 vs m16"), ("GS-loss-m8", "GS-centroid", "GS-loss m8 vs GS-centroid"),
         ("GS-loss-m16", "GS-centroid", "GS-loss m16 vs GS-centroid"), ("GS-loss-m8", "G-only-loss-m8", "GS-loss m8 vs G-only m8"),
         ("GS-loss-m16", "G-only-loss-m16", "GS-loss m16 vs G-only m16"), ("GS-2stage", "GS-loss-m8", "GS-2stage vs GS-loss m8"),
         ("GS-2stage", "GS-centroid", "GS-2stage vs GS-centroid"), ("G-only-loss-m8", "B0", "G-only m8 vs B0"), ("GS-loss-m8", "D1b*", "GS-loss m8 vs D1b*"),
         ("ORACLE-req", chosen, f"ORACLE-req vs {chosen} (gap)"), ("ORACLE-req", "B0", "ORACLE-req vs B0")]
if "GS-loss-m8-K8" in METHODS:
    pairs += [("GS-loss-m8-K8", "GS-loss-m8", "GS-loss m8 K8 vs K4"), ("GS-centroid-K8", "GS-centroid", "GS-centroid K8 vs K4"), ("GS-2stage-K8", "GS-2stage", "GS-2stage K8 vs K4"),
              ("GS-loss-m8-K8", "B0", "GS-loss m8 K8 vs B0"), ("GS-loss-m16-K8", "B0", "GS-loss m16 K8 vs B0"), ("GS-centroid-K8", "B0", "GS-centroid K8 vs B0"),
              ("GS-2stage-K8", "B0", "GS-2stage K8 vs B0"), ("ORACLE-req-K8", "B0", "ORACLE-req K8 vs B0")]
for a, b, lab in pairs:
    if a in METHODS and b in METHODS: P(f"{lab:36s} " + "  ".join(f"@{N}: {fd(diff(a,b,N)):24s}" for N in NS))
P("GS-loss m8 K4 vs B0 per set @2: " + ", ".join(f"{s} {diff('GS-loss-m8','B0',2,s)[0]:+.2f}" for s in EVALS))

P(); P("=== ROUTING TABLES (fraction of requests) ===")
for nm, (cands, tab, mi_, fs_) in RT.items():
    if nm.startswith("ORACLE"):
        P(f"-- {nm}: share chosen (cov@1, eval pooled): " + ", ".join(f"{c} {np.mean(np.concatenate([ROUTE[nm][s][1] for s in EVALS])==i):.3f}" for i, c in enumerate(cands))); continue
    if "K8" in nm and not nm.startswith(("GS-loss-m8", "GS-centroid", "GS-2stage")): continue
    P(f"-- {nm}: MI = {mi_:.3f} bits; specialists on {100*fs_:.1f}% of eval requests")
    P(f"{'set':13s}" + "".join(f"{c.replace('_SP','/SP'):>9s}" for c in cands) + "  spec%")
    for i, s in enumerate(ALL):
        P(f"{s:13s}" + "".join(f"{v:9.3f}" for v in tab[i]) + f"  {100*sum(tab[i][j] for j,c in enumerate(cands) if c.startswith('K')):5.1f}")

P(); P("=== OVERHEADS (extra FFN forwards for routing / request positions, mean over requests; none if request <= m) ===")
def overhead(s, nc, m):
    n = STR[s]["cnt"].astype(float); return np.where(n > m, nc * m / n, 0.0).mean()
OHM = lambda nm: 8 if ("m8" in nm or "2stage" in nm) else 16
for nm in [m for m in METHODS if m.startswith(("GS-", "G-only"))]:
    nc = NCAND[nm]
    P(f"{nm:18s} candidates scored = {nc}: " + (f"{100*np.mean([overhead(s,nc,OHM(nm)) for s in EVALS]):.1f}% (" + ", ".join(f"{s} {100*overhead(s,nc,OHM(nm)):.0f}%" for s in EVALS) + ")" if nc else "~0 (centroid distances only)"))
P("(the shortlist for GS-2stage = 2 nearest specialists that survive + B0 + D1b*, so 2-4 candidates)")
tot = {k: SPJ[k]["wall_s"] for k in Ks}
P(f"training: D1b grid wall {J('e5r_D1b_lr1e-05.json')['wall_s']} s + {J('e5r_D1b_lr3e-05.json')['wall_s']} s (parallel), INIT eval {INITJ['wall_s']} s, specialists wall {tot}")
P("steps: D1b best-ckpt step " + str(INITJ['best']['step']) + " of max 2064 per lr; specialists best steps K4: " + str([c['best']['step'] for c in SPJ[4]['clusters']]) + (" K8: " + str([c['best']['step'] for c in SPJ[8]['clusters']]) if 8 in SPJ else ""))

# ---------------------------------------------------------------- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
meths = [m for m in ("D1b*", "GS-loss-m8", "GS-loss-m16", "GS-centroid", "GS-2stage", "G-only-loss-m8", "ORACLE-req") if m in METHODS]
cols = ["#7f7f7f", "#1b7837", "#5aae61", "#762a83", "#c51b7d", "#e08214", "#2166ac"][:len(meths)]
fig, ax = plt.subplots(1, 3, figsize=(24, 6.5), gridspec_kw=dict(width_ratios=[2.2, 1, 1.1]))
xs = np.arange(len(EVALS) + 1); w = 0.8 / len(meths)
for i, (m, c) in enumerate(zip(meths, cols)):
    v = [cov(m, 2, s) - cov("B0", 2, s) for s in EVALS] + [cov(m, 2) - cov("B0", 2)]
    ax[0].bar(xs + (i - (len(meths) - 1) / 2) * w, v, w, label=m, color=c)
ax[0].axhline(0, color="k", lw=0.8); ax[0].set_xticks(xs); ax[0].set_xticklabels(EVALS + ["MACRO"], rotation=30, ha="right")
ax[0].set_ylabel("coverage@2 minus B0 (points)"); ax[0].set_title("E5r: coverage@2 relative to B0"); ax[0].legend(ncol=3, fontsize=8)
cands, tab, _, _ = RT[chosen]
im = ax[1].imshow(tab, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax[1].set_xticks(range(len(cands))); ax[1].set_xticklabels([c.replace("K4_", "") for c in cands], rotation=30, ha="right")
ax[1].set_yticks(range(len(ALL))); ax[1].set_yticklabels(ALL)
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]): ax[1].text(j, i, f"{tab[i,j]:.2f}", ha="center", va="center", fontsize=9, color="white" if tab[i, j] > 0.5 else "black")
ax[1].set_title(f"{chosen} routing (fraction of requests)")
for lr, c in ((1e-5, "#1b7837"), (3e-5, "#e08214")):
    cu = J(f"e5r_D1b_lr{lr:g}.json")["curve"]; ax[2].plot([x["epoch"] for x in cu], [100 * x["cov1"] for x in cu], "o-", color=c, label=f"D1b lr={lr:g}")
ax[2].axhline(100 * INITJ["b0_val_cov1"], color="k", ls="--", label="B0 (step 0)")
ax[2].set_xlabel("epochs"); ax[2].set_ylabel("sharegpt_val coverage@1 (%)"); ax[2].set_title("D1b early-stopping val curves"); ax[2].legend()
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e5r.png"), dpi=150)
open(os.path.join(RES, "e5r_report.txt"), "w").write("\n".join(out_lines))
