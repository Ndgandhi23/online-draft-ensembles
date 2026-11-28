"""E0: complementarity between existing drafts (eval only; B1 retrained+saved if no checkpoint)."""
import importlib, json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe
from moe import MoEFFN, quartile_ids
run = importlib.import_module("02_run")
rep = importlib.import_module("03_report")
CK = os.path.join(run.CACHE, "ckpt")
lm_head = torch.load(os.path.join(run.CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)
tr, va = run.split_val(run.load_split("train"))
sets = {"val": va, "gsm_test": run.load_split("gsm_test"), "spider": run.load_split("spider")}
nw, gate, up, down = run.head_ffn_weights()


@torch.no_grad()
def top8(model, d, mode, K=1, bs=1024):
    model.eval(); out = []
    for s in range(0, d["label"].shape[0], bs):
        x = d["ffn_in"][s:s + bs].cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o, _ = model(x, mode, K)
            lg = F.linear(o, lm_head).float()
        out.append(lg[:, 0].topk(8, -1).indices.cpu())
    return torch.cat(out).numpy()


def single_cov(t, y, N): return (t[:, :N] == y[:, None]).any(1).mean()


def main():
    models = {}
    models["B0"] = (MoEFFN(nw, gate, up, down).cuda(), "all")
    p = os.path.join(CK, "B1_s0.pt")
    if not os.path.exists(p):
        print("B1 checkpoint missing: retraining exactly as 02_run --run B1 --epochs 6", flush=True)
        torch.manual_seed(0); np.random.seed(0)
        m = MoEFFN(nw, gate, up, down).cuda()
        for q in m.router.parameters(): q.requires_grad_(False)
        for q in m.lam.parameters(): q.requires_grad_(False)
        log = []
        run.train(m, tr, va, lm_head, "all", 1, 6, 5e-5, 512, seed=0, log=log)
        torch.save(m.state_dict(), p)
        for dn in ("gsm_test", "spider"):
            r, _ = moe.evaluate(m, sets[dn], lm_head, "all", 1)
            ref = json.load(open(os.path.join(run.RES, "B1_s0.json")))["results"][f"final/dense/{dn}"]["single"]["1"]
            print(f"B1 retrain {dn} cov@1 {r['single'][1]:.4f} vs saved {ref:.4f} diff {abs(r['single'][1]-ref):.5f}", flush=True)
    m = MoEFFN(nw, gate, up, down).cuda(); m.load_state_dict(torch.load(p)); models["B1"] = (m, "all")
    m = MoEFFN(nw, gate, up, down).cuda(); m.load_state_dict(torch.load(os.path.join(CK, "S1b_s0.pt"))); models["S1b_R0"] = (m, "R0")
    print("Ab_s0 checkpoint not saved (02_run never saves A/G); A skipped", flush=True)

    T, Y, ENT, PID, Q4 = {}, {}, {}, {}, {}
    for dn, d in sets.items():
        Y[dn] = d["label"].numpy().astype(np.int64); PID[dn] = d["pid"].numpy()
        Q4[dn] = (quartile_ids(d["ent"].cuda().float()) == 3).cpu().numpy()
        for mn, (m, mode) in models.items():
            T[mn, dn] = top8(m, d, mode)
        print(dn, {mn: round(float(single_cov(T[mn, dn], Y[dn], 1)), 4) for mn in models}, flush=True)

    def interleave(a, b, ranks):  # a,b [n,8]
        return np.stack([x for r in range(ranks) for x in (a[:, r], b[:, r])], 1)

    def first_unique(seq, N):  # seq [n,L] -> [n,N], -1 pad
        n, L = seq.shape; out = -np.ones((n, N), np.int64); cnt = np.zeros(n, int)
        for j in range(L):
            c = seq[:, j]
            new = (cnt < N) & ~(out == c[:, None]).any(1)
            out[np.where(new)[0], cnt[new]] = c[new]; cnt += new
        return out

    def hit(sel, y): return (sel == y[:, None]).any(1)

    res = {}; hv = {}  # hv for bootstrap
    names = list(models)
    for dn in sets:
        y = Y[dn]
        for m1 in names:
            for m2 in names:
                if m1 == m2: continue
                a, b = T[m1, dn], T[m2, dn]
                H = {
                    "top2_M1": hit(a[:, :2], y), "top2_M2": hit(b[:, :2], y),
                    "top4_M1": hit(a[:, :4], y), "top4_M2": hit(b[:, :4], y),
                    "union2": hit(np.stack([a[:, 0], b[:, 0]], 1), y),
                    "union2_filled": hit(first_unique(interleave(a, b, 8), 2), y),
                    "union4": hit(first_unique(interleave(a, b, 8), 4), y),
                }
                for N in (1, 2, 4):
                    H[f"oracle{N}"] = hit(a[:, :N], y) | hit(b[:, :N], y)
                notin = ~H["top2_M1"]
                resc = (b[:, 0] == y)
                for tag, mask in (("all", np.ones(len(y), bool)), ("Q4", Q4[dn])):
                    r = {k: float(v[mask].mean()) for k, v in H.items()}
                    mm = notin & mask
                    r["rescue"] = float(resc[mm].mean()) if mm.any() else None
                    r["n_not_in_top2_M1"] = int(mm.sum())
                    r["union2_minus_best_top2"] = r["union2"] - max(r["top2_M1"], r["top2_M2"])
                    r["union2f_minus_best_top2"] = r["union2_filled"] - max(r["top2_M1"], r["top2_M2"])
                    r["union4_minus_best_top4"] = r["union4"] - max(r["top4_M1"], r["top4_M2"])
                    res.setdefault(f"{m1}|{m2}", {}).setdefault(dn, {})[tag] = r
                hv[m1, m2, dn] = H
    boot = {}
    for m1, m2 in (("B0", "B1"), ("B1", "S1b_R0")):
        for dn in ("spider", "gsm_test"):
            H = hv[m1, m2, dn]
            best = np.where(H["top2_M1"].mean() >= H["top2_M2"].mean(), H["top2_M1"], H["top2_M2"]).astype(float)
            for key in ("union2", "union2_filled"):
                d, lo, hi = rep.boot_diff(H[key].astype(float), best, PID[dn])
                boot[f"{m1}+{m2}|{dn}|{key}-best_top2"] = [d, lo, hi]
    # rule
    best = max((r[dn]["all"]["union2_minus_best_top2"], k, dn) for k, r in res.items() for dn in ("gsm_test", "spider"))
    bestf = max((r[dn]["all"]["union2f_minus_best_top2"], k, dn) for k, r in res.items() for dn in ("gsm_test", "spider"))
    out = dict(models=names, A_skipped=True, results=res, bootstrap=boot,
               rule=dict(max_union2_gain=best, max_union2_filled_gain=bestf, present=bool(best[0] >= 0.01),
                         present_filled=bool(bestf[0] >= 0.01)))
    json.dump(out, open(os.path.join(run.RES, "e0_complement.json"), "w"), indent=1)
    # printing
    for dn in sets:
        for tag in ("all", "Q4"):
            print(f"\n== {dn} {tag} ==")
            print("pair(M1|M2)           t2M1  t2M2  t4M1  t4M2  u2    u2f   u4    or1   or2   or4   resc   u2-b2  u4-b4")
            for k, r in res.items():
                x = r[dn][tag]
                print(f"{k:20s} " + " ".join(f"{x[q]*100:5.1f}" for q in ("top2_M1","top2_M2","top4_M1","top4_M2","union2","union2_filled","union4","oracle1","oracle2","oracle4")) + f" {(x['rescue'] or 0)*100:5.1f}  {x['union2_minus_best_top2']*100:+5.2f} {x['union4_minus_best_top4']*100:+5.2f}")
    print("\nbootstrap (pt, 95% CI)")
    for k, v in boot.items(): print(k, f"{v[0]*100:+.2f} [{v[1]*100:+.2f},{v[2]*100:+.2f}]")
    print("rule", out["rule"])


main()
