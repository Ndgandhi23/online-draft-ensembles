"""E6 report: tables, H6.1/H6.2/H6.3 verdicts, figure. python code/e6_report.py"""
import os, json, glob, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]; REF = "sharegpt_val"
DRAFTS = ["B0", "D1b", "SP4", "SP1"]; PAIRS = [("B0", "D1b"), ("B0", "SP4"), ("B0", "SP1"), ("D1b", "SP4")]
PAPER = 3.94; NB = 2000; rng = np.random.default_rng(0)
C_RATIO = 0.24 / 6.7
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def load(d, s):
    p = os.path.join(RES, f"e6_{d}_{s}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None

D = {(d, s): load(d, s) for d in DRAFTS for s in EVAL + [REF]}
def boot_w(pid, nb=NB):
    u, inv = np.unique(pid, return_inverse=True); P_ = len(u)
    idx = rng.integers(0, P_, (nb, P_))
    w = np.zeros((nb, P_)); np.add.at(w, (np.arange(nb)[:, None], idx), 1)
    return w, inv, P_
def per_prompt(pid_inv, P_, x):
    return np.bincount(pid_inv, weights=x.astype(float), minlength=P_)
def ci(a): return np.percentile(a, [2.5, 97.5])

# ---------------- E6a / tau tables
P("=== E6 report ===")
P("Setup: starts = every response position j with j+7<=L-1 (all positions, no sampling); exact sequences only. Chain depth 6, tree = mc_sim_7b_63 (25 nodes + root, depth<=5).")
P("\n--- mean tau (chain / tree) per set ---")
P(f"{'set':11s}" + "".join(f"{d+' chain':>11s}{d+' tree':>10s}" for d in DRAFTS))
tau = {}
for s in EVAL + [REF]:
    row = f"{s:11s}"
    for d in DRAFTS:
        x = D[(d, s)]
        if x is None: row += f"{'-':>11s}{'-':>10s}"; continue
        tau[(d, s, "chain")] = x["tau_chain"].mean(); tau[(d, s, "tree")] = x["tau_tree"].mean()
        row += f"{x['tau_chain'].mean():11.3f}{x['tau_tree'].mean():10.3f}"
    P(row)
row = f"{'MACRO(8)':11s}"
for d in DRAFTS: row += f"{np.mean([tau[(d,s,'chain')] for s in EVAL]):11.3f}{np.mean([tau[(d,s,'tree')] for s in EVAL]):10.3f}"
P(row)
P("(n starts: " + ", ".join(f"{s}={len(D[('B0',s)]['pid'])}" for s in EVAL + [REF]) + ")")
b0 = tau[("B0", "mtbench", "tree")]
P(f"\n--- E6a / H6.1 ---  B0 tau_tree mtbench = {b0:.3f}; paper (arXiv 2401.15077 Table 2, Vicuna-7B T=0, MT-bench) = {PAPER} (confirmed via WebFetch of arxiv HTML); band +-15% = [{PAPER*.85:.2f},{PAPER*1.15:.2f}]; deviation {100*(b0/PAPER-1):+.1f}%  -> {'PASS' if abs(b0/PAPER-1) <= .15 else 'FAIL'}")
P(f"    chain tau mtbench = {tau[('B0','mtbench','chain')]:.3f}; paper Table 5 chain draft tau = 3.20 (via WebFetch summary)")
P("    paper (Table 1, T=0, Vicuna-7B tree tau): HumanEval 4.29, GSM8K 4.00, Alpaca 3.86 ; ours: " + f"{tau[('B0','humaneval','tree')]:.2f}, {tau[('B0','gsm_test','tree')]:.2f}, {tau[('B0','alpaca','tree')]:.2f}")

# paired bootstrap of tau differences vs B0
P("\n--- tau_tree difference vs B0 (paired bootstrap over prompts, 95% CI) ---")
def tau_diff(da, db, key, sets=EVAL):
    per = []
    for s in sets:
        a, b = D[(da, s)] if isinstance(da, str) else da[s], D[(db, s)] if isinstance(db, str) else db[s]
        w, inv, P_ = boot_w(a["pid"]); n = per_prompt(inv, P_, np.ones(len(inv)))
        A = per_prompt(inv, P_, a[key]); B = per_prompt(inv, P_, b[key])
        per.append((w @ A) / (w @ n) - (w @ B) / (w @ n))
    return np.array(per)
for key in ("tau_tree", "tau_chain"):
    for d in DRAFTS[1:]:
        per = tau_diff(d, "B0", key); mac = per.mean(0)
        P(f"{key:9s} {d:4s}-B0: " + " ".join(f"{s}={np.mean(per[i]):+.3f}" for i, s in enumerate(EVAL)) + f" | macro {mac.mean():+.3f} [{ci(mac)[0]:+.3f},{ci(mac)[1]:+.3f}]")

# ---------------- E6b
def hits(x):
    ids, t = x["chain_ids"].astype(np.int64), x["teach"]
    h1 = ids[:, :, 0] == t
    h2 = (ids[:, :, :2] == t[:, :, None]).any(-1)
    return ids, t, h1, h2
def pair_depth(a, b, d):   # d 1-based
    ia, t, h1a, h2a = hits(a); ib, _, h1b, h2b = hits(b)
    m = np.ones(len(t), bool)
    for k in range(d - 1): m &= h1a[:, k] & h1b[:, k]
    a1, a2, b1, b2 = ia[:, d - 1, 0], ia[:, d - 1, 1], ib[:, d - 1, 0], ib[:, d - 1, 1]
    td = t[:, d - 1]
    # filled union@2: alternate ranks A0,B0,A1,B1; first two unique -> {a1,b1} if differ else {a1,a2}
    u_hit = np.where(a1 != b1, (td == a1) | (td == b1), (td == a1) | (td == a2))
    return dict(m=m, u=u_hit & m, A=h2a[:, d - 1] & m, B=h2b[:, d - 1] & m, dis=(a1 != b1) & m,
                resAB=(h1b[:, d - 1] & ~h1a[:, d - 1]) & m, resBA=(h1a[:, d - 1] & ~h1b[:, d - 1]) & m,
                a1=h1a[:, d - 1] & m, b1=h1b[:, d - 1] & m)
res62 = {}
P("\n--- E6b: filled union@2 minus max(top2 A, top2 B), points; conditioned on both chains correct through d-1 ---")
for pa in PAIRS:
    A_, B_ = pa
    P(f"\nPair ({A_}, {B_})")
    for d in range(1, 6):
        gains, row = [], []
        for s in EVAL:
            a, b = D[(A_, s)], D[(B_, s)]
            q = pair_depth(a, b, d)
            w, inv, P_ = boot_w(a["pid"]); pp = lambda x: per_prompt(inv, P_, x)
            n = w @ pp(q["m"]); U, Aa, Bb = w @ pp(q["u"]), w @ pp(q["A"]), w @ pp(q["B"])
            g = 100 * (U / n - np.maximum(Aa / n, Bb / n)); gains.append(g)
            nn = q["m"].sum()
            res62[(A_, B_, d, s)] = dict(gain=float(100 * (q["u"].sum() / nn - max(q["A"].sum(), q["B"].sum()) / nn)), lo=float(ci(g)[0]), hi=float(ci(g)[1]), n=int(nn),
                dis=float(q["dis"].sum() / nn), resAB=float(q["resAB"].sum() / nn), resBA=float(q["resBA"].sum() / nn),
                u=float(q["u"].sum() / nn), top2A=float(q["A"].sum() / nn), top2B=float(q["B"].sum() / nn))
        gains = np.array(gains); mac = gains.mean(0)
        res62[(A_, B_, d, "macro")] = dict(gain=float(np.mean([res62[(A_, B_, d, s)]["gain"] for s in EVAL])), lo=float(ci(mac)[0]), hi=float(ci(mac)[1]),
            n=int(np.sum([res62[(A_, B_, d, s)]["n"] for s in EVAL])),
            dis=float(np.mean([res62[(A_, B_, d, s)]["dis"] for s in EVAL])), resAB=float(np.mean([res62[(A_, B_, d, s)]["resAB"] for s in EVAL])),
            resBA=float(np.mean([res62[(A_, B_, d, s)]["resBA"] for s in EVAL])))
        r = res62[(A_, B_, d, "macro")]
        P(f" d={d} macro gain {r['gain']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]  top1-disagree {100*r['dis']:.1f}%  rescue(B hits,A misses) {100*r['resAB']:.1f}% (A hits,B misses) {100*r['resBA']:.1f}%  n_pos(total over 8 sets)={r['n']}")
        P("      per set: " + "  ".join(f"{s}:{res62[(A_,B_,d,s)]['gain']:+.2f}[{res62[(A_,B_,d,s)]['lo']:+.2f},{res62[(A_,B_,d,s)]['hi']:+.2f}](n={res62[(A_,B_,d,s)]['n']})" for s in EVAL))
# verdict
P("\n--- H6.2 verdict (rule: d=3 gain >=+1pt with CI lower>0 on >=2 eval sets for >=1 pair, AND d=3 gain > d=1 gain for that pair) ---")
passed, best, best_gain = False, None, -1e9
for pa in PAIRS:
    A_, B_ = pa
    q = [s for s in EVAL if res62[(A_, B_, 3, s)]["gain"] >= 1 and res62[(A_, B_, 3, s)]["lo"] > 0]
    inc = res62[(A_, B_, 3, "macro")]["gain"] > res62[(A_, B_, 1, "macro")]["gain"]
    ok = len(q) >= 2 and inc; passed |= ok
    P(f"  ({A_},{B_}): sets meeting d=3 criterion: {q}; macro d3 {res62[(A_,B_,3,'macro')]['gain']:+.2f} vs d1 {res62[(A_,B_,1,'macro')]['gain']:+.2f}; larger-than-d1={inc} -> {'PASS' if ok else 'fail'}")
    if pa[0] == "B0" and res62[(A_, B_, 3, "macro")]["gain"] > best_gain: best, best_gain = pa, res62[(A_, B_, 3, "macro")]["gain"]
P(f"H6.2 overall: {'PASS' if passed else 'FAIL'};  best B0 partner by macro d=3 gain: {best[1]} ({best_gain:+.2f})")
json.dump(dict(passed=bool(passed), best_partner=best[1]), open(os.path.join(RES, "e6_h62.json"), "w"))

# ---------------- E6c
P("\n--- E6c: multi-draft tree (H6.3) ---")
mixname = f"MIX_B0_{best[1]}"
M = {s: load(mixname, s) for s in EVAL}
if not passed:
    P("SKIPPED (H6.2 failed)." + (" (a mixed tree was nevertheless run as an exploratory extra below)" if all(v is not None for v in M.values()) else ""))
if all(v is not None for v in M.values()):
    per = tau_diff(M, "B0", "tau_tree"); mac = per.mean(0)
    P(f"mixed tree (B0 + {best[1]}, children alternate by rank, dedup, same 25-node budget, both drafts run along every node path)" + ("" if passed else "  [EXPLORATORY, not part of verdict]"))
    P("tau_tree: " + " ".join(f"{s}: mix {M[s]['tau_tree'].mean():.3f} vs B0 {tau[('B0',s,'tree')]:.3f} ({np.mean(per[i]):+.3f})" for i, s in enumerate(EVAL)))
    mm = np.mean([M[s]["tau_tree"].mean() for s in EVAL]); mb = np.mean([tau[("B0", s, "tree")] for s in EVAL])
    P(f"macro tau: mixed {mm:.3f} vs B0 {mb:.3f}; diff {mac.mean():+.3f} [{ci(mac)[0]:+.3f},{ci(mac)[1]:+.3f}]  rule (>=+0.10 and CI>0): {'PASS' if mac.mean() >= .10 and ci(mac)[0] > 0 else 'FAIL'}")
    kB, kM = 5, 10
    P(f"cost: c = draft/target per-forward cost ~ 0.24B/6.7B = {C_RATIO:.4f}. Draft forwards per round (tree depth 5 -> 4 expansion levels + root forward): B0 ~5 sequential. Second draft doubles drafting FLOPs/params to run.")
    P(f"speedup estimate tau/(1+c*k): B0 k=5: {mb/(1+C_RATIO*kB):.3f}; mixed k=10 (serial 2 drafts): {mm/(1+C_RATIO*kM):.3f}; mixed k=5 (2nd draft fully batched/parallel): {mm/(1+C_RATIO*kB):.3f}. "
      "Ignores verification cost growth; node count is equal by construction.")

# ---------------- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
cols = {("B0", "D1b"): "#1f77b4", ("B0", "SP4"): "#d62728", ("B0", "SP1"): "#2ca02c", ("D1b", "SP4"): "#9467bd"}
for pa in PAIRS:
    ds = range(1, 6); g = [res62[(pa[0], pa[1], d, "macro")] for d in ds]
    ax[0].errorbar([d + 0.06 * PAIRS.index(pa) for d in ds], [r["gain"] for r in g],
                   yerr=[[r["gain"] - r["lo"] for r in g], [r["hi"] - r["gain"] for r in g]], marker="o", capsize=3, label=f"{pa[0]} + {pa[1]}", color=cols[pa])
ax[0].axhline(1, ls="--", c="gray", lw=1); ax[0].axhline(0, c="k", lw=.6); ax[0].text(5.1, 1.0, "+1pt rule", va="bottom", ha="right", fontsize=8, color="gray")
ax[0].set_xlabel("draft depth d"); ax[0].set_ylabel("union@2 gain over best single top-2 (points)"); ax[0].set_title("(a) complementarity vs depth (macro over 8 sets, 95% CI)")
ax[0].legend(fontsize=8); ax[0].set_xticks(range(1, 6))
for d_, c in zip(DRAFTS, ["k", "#1f77b4", "#d62728", "#2ca02c"]):
    cond = []
    for k in range(6):
        v = []
        for s in EVAL:
            x = D[(d_, s)]; h = (x["chain_ids"][:, :, 0] == x["teach"]); pre = np.cumprod(h, 1)
            m = np.ones(len(h), bool) if k == 0 else pre[:, k - 1].astype(bool)
            v.append(h[m, k].mean())
        cond.append(np.mean(v))
    ax[1].plot(range(1, 7), cond, marker="o", label=d_ if d_ != "D1b" else "D1b*", color=c)
ax[1].set_xlabel("chain step d"); ax[1].set_ylabel("P(step d correct | steps 1..d-1 correct)"); ax[1].set_title("(b) conditional acceptance, chain (macro over 8 sets)")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_e6.png"), dpi=130)
P("\n--- per-depth conditional acceptance (macro over 8 sets) ---")
for d_ in DRAFTS:
    cond = []
    for k in range(6):
        v = []
        for s in EVAL:
            x = D[(d_, s)]; h = (x["chain_ids"][:, :, 0] == x["teach"]); pre = np.cumprod(h, 1)
            m = np.ones(len(h), bool) if k == 0 else pre[:, k - 1].astype(bool)
            v.append(h[m, k].mean())
        cond.append(np.mean(v))
    P(f"{d_:4s}: " + " ".join(f"d{k+1}={c:.3f}" for k, c in enumerate(cond)))
open(os.path.join(RES, "e6_report.txt"), "w").write("\n".join(out) + "\n")
