"""Cross-validated per-request routing headroom (split-half / first-16 selectors).  python code/e5r_splithalf.py"""
import os, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
EVALS = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
CANDS = ["B0", "D1bstar", "K4_SP1", "K4_SP4"]; NB = 2000; MINP = 32; M = 16
out = []
def P(s=""): print(s); out.append(str(s))
def path(c, s): return os.path.join(RES, f"e5_B0_{s}.npz" if c == "B0" else f"e5r_{c}_{s}.npz")
rng = np.random.default_rng(0)

def prep(s):
    zs = [np.load(path(c, s)) for c in CANDS]
    u, start, cnt = np.unique(zs[0]["pid"], return_index=True, return_counts=True)
    assert (np.diff(start) > 0).all()
    req = np.repeat(np.arange(len(u)), cnt); pos = np.arange(len(req)) - start[req]
    hit = {N: np.stack([(z["top"][:, :N] == z["label"][:, None]).any(1) for z in zs]).astype(float) for N in (1, 2)}
    t1 = np.stack([z["t1"] for z in zs]); keep = cnt >= MINP
    return dict(req=req, pos=pos, cnt=cnt, hit=hit, t1=t1, keep=keep, n=len(u))

def rsum(x, d):  # x: (C,P) -> (C,R) per-request sums
    return np.stack([np.bincount(d["req"], weights=r, minlength=d["n"]) for r in x])

def run(s):
    d = prep(s); R = d["n"]; cnt = d["cnt"].astype(float); half = (cnt // 2)[d["req"]]
    inA = d["pos"] < half
    res = {}
    # per-request count/hit sums for sets of positions
    masks = dict(all=np.ones(len(inA), bool), A=inA, B=~inA, f16=d["pos"] < M, r16=d["pos"] >= M)
    n_ = {k: np.bincount(d["req"], weights=m.astype(float), minlength=R) for k, m in masks.items()}
    H = {N: {k: rsum(d["hit"][N] * m, d) for k, m in masks.items()} for N in (1, 2)}
    T = {k: rsum(d["t1"] * m, d) for k, m in masks.items()}
    # choices (ties -> B0 = index 0, argmax/argmin return first)
    def amax(x): return x.argmax(0)
    ch = {}
    ch["covA"] = amax(H[2]["A"]); ch["covB"] = amax(H[2]["B"])
    ch["lossA"] = (T["A"] / np.maximum(n_["A"], 1)).argmin(0); ch["lossB"] = (T["B"] / np.maximum(n_["B"], 1)).argmin(0)
    ch["f16"] = amax(H[2]["f16"])
    ar = np.arange(R); k = d["keep"]
    sc = {}  # per-request (hits, count) arrays for each method, per N
    for N in (1, 2):
        h = H[N]; o = {}
        o["B0"] = (h["all"][0], n_["all"]); o["D1b*"] = (h["all"][1], n_["all"])
        o["ORACLE"] = (h["all"][ [h["all"][:, i].argmax() for i in range(R)] , ar] if False else None, n_["all"])
        om = h["all"].argmax(0) if N else None
        o["ORACLE"] = (h["all"][om, ar], n_["all"])
        # oracle selected on cov@N of the request itself
        o["SH-cov"] = (h["B"][ch["covA"], ar] + h["A"][ch["covB"], ar], n_["all"])
        o["SH-loss"] = (h["B"][ch["lossA"], ar] + h["A"][ch["lossB"], ar], n_["all"])
        o["B0_r16"] = (h["r16"][0], n_["r16"]); o["F16"] = (h["r16"][ch["f16"], ar], n_["r16"])
        o["D1b*_r16"] = (h["r16"][1], n_["r16"]); o["ORACLE_r16"] = (h["r16"][h["r16"].argmax(0), ar], n_["r16"])
        sc[N] = o
    stab = dict(cov=(ch["covA"] == ch["covB"])[k].mean(), loss=(ch["lossA"] == ch["lossB"])[k].mean(),
                nonB0_cov=0.5 * ((ch["covA"] != 0)[k].mean() + (ch["covB"] != 0)[k].mean()),
                nonB0_loss=0.5 * ((ch["lossA"] != 0)[k].mean() + (ch["lossB"] != 0)[k].mean()))
    idx = rng.integers(0, int(k.sum()), (NB, int(k.sum())))
    return sc, k, idx, stab, int(k.sum()), R

data = {s: run(s) for s in EVALS}
def pt_boot(s, N, name, ref=None):
    sc, k, idx, *_ = data[s]
    def f(nm):
        h, c = sc[N][nm]; h, c = h[k], c[k]; return h.sum() / c.sum(), h[idx].sum(1) / c[idx].sum(1)
    p, b = f(name)
    if ref: p0, b0 = f(ref); return p - p0, b - b0
    return p, b
def macro(N, name, ref=None):
    pb = [pt_boot(s, N, name, ref) for s in EVALS]
    return 100 * np.mean([x[0] for x in pb]), 100 * np.mean([x[1] for x in pb], 0)
def ci(N, name, ref):
    p, b = macro(N, name, ref); return p, *np.percentile(b, [2.5, 97.5])
fd = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"

P(f"=== E5r split-half routing headroom. Candidates {CANDS}; requests with >= {MINP} positions only (all columns on the same requests). ===")
P("n requests kept / total: " + ", ".join(f"{s} {data[s][4]}/{data[s][5]}" for s in EVALS))
P("Columns: B0; ORACLE (biased, best-of-4 per request on its own cov@N, all positions); SH-cov / SH-loss = split-half cross-validated selector"
  " (select on half A by cov@2 / mean T1, ties -> B0, score on half B; and reverse; pooled over both directions = every position scored by a choice made from the other half);"
  " D1b*. SH selectors choose by cov@2 and the same choice is scored for cov@1.")
P(f"First-{M} block: select on positions < {M} by cov@2, score on positions >= {M}; its own B0/D1b*/ORACLE references are on positions >= {M} of the same requests.")
for N in (1, 2):
    for blk, cols in (("full positions", ["B0", "ORACLE", "SH-cov", "SH-loss", "D1b*"]), (f"positions >= {M}", ["B0_r16", "F16", "D1b*_r16", "ORACLE_r16"])):
        P(); P(f"--- coverage@{N} (%), {blk} ---")
        P(f"{'set':10s}" + "".join(f"{c:>12s}" for c in cols))
        for s in EVALS: P(f"{s:10s}" + "".join(f"{100*pt_boot(s,N,c)[0]:12.2f}" for c in cols))
        P(f"{'MACRO':10s}" + "".join(f"{macro(N,c)[0]:12.2f}" for c in cols))
P(); P("=== paired bootstrap (prompts, 2000 resamples), macro difference in points [95% CI] ===")
for N in (1, 2):
    for a, b, lab in (("ORACLE", "B0", "ORACLE (biased) - B0"), ("SH-cov", "B0", "split-half(cov) - B0"), ("SH-loss", "B0", "split-half(loss) - B0"),
                      ("D1b*", "B0", "D1b* - B0"), ("F16", "B0_r16", f"first-{M}(cov) - B0 (pos >= {M})"), ("ORACLE_r16", "B0_r16", f"ORACLE (biased) - B0 (pos >= {M})"),
                      ("D1b*_r16", "B0_r16", f"D1b* - B0 (pos >= {M})")):
        P(f"@{N} {lab:34s} {fd(ci(N, a, b))}")
P(); P("per-set @2 differences vs B0 [95% CI]:")
for a, b, lab in (("SH-cov", "B0", "split-half(cov)"), ("SH-loss", "B0", "split-half(loss)"), ("F16", "B0_r16", f"first-{M}")):
    row = []
    for s in EVALS:
        p, bt = pt_boot(s, 2, a, b); row.append(f"{s} {100*p:+.2f} [{100*np.percentile(bt,2.5):+.2f},{100*np.percentile(bt,97.5):+.2f}]")
    P(f"{lab}: " + "; ".join(row))
P(); P("=== selection stability (fraction of requests where the half-A choice == half-B choice) ===")
P(f"{'set':10s}{'cov agree':>11s}{'loss agree':>12s}{'cov nonB0':>11s}{'loss nonB0':>12s}")
for s in EVALS:
    st = data[s][3]; P(f"{s:10s}{100*st['cov']:11.1f}{100*st['loss']:12.1f}{100*st['nonB0_cov']:11.1f}{100*st['nonB0_loss']:12.1f}")
w = np.array([data[s][4] for s in EVALS], float)
P(f"{'macro':10s}" + "".join(f"{np.mean([data[s][3][k] for s in EVALS])*100:{wd}.1f}" for k, wd in (("cov", 11), ("loss", 12), ("nonB0_cov", 11), ("nonB0_loss", 12))))
P(f"{'pooled':10s}" + "".join(f"{np.average([data[s][3][k] for s in EVALS], weights=w)*100:{wd}.1f}" for k, wd in (("cov", 11), ("loss", 12), ("nonB0_cov", 11), ("nonB0_loss", 12))))
open(os.path.join(RES, "e5r_splithalf.txt"), "w").write("\n".join(out))
