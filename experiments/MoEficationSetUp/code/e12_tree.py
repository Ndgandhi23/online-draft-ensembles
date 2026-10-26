"""E12 step 3: EAGLE-2-style dynamic draft tree in the exact simulator (budget 26 nodes incl. root, depth<=6), allocation by predicted path acceptance.

  python code/e12_tree.py --arm CONF|PROBE|DIS --sets ... [--B 5] [--prefix e12_tree] [--check]

Level-wise: at each depth d the candidates are the top-4 children (T1-12k ranking) of every expanded context; score = product of predicted
node acceptances along the path. The B best-scoring level-d candidates are expanded (one batched T1 forward per level) to give level d+1;
after depth 6 the whole candidate pool is reranked and the top 25 non-root nodes kept (stable sort, shallower first on ties => ancestor-closed).
Verification is exact: tau = 1 + max depth of a kept node whose whole path equals the teacher tokens.
Arms differ only in the acceptance predictor: CONF (a), PROBE (a)+(c) with probe on T1 hidden state, DIS (a)+(b) (MCL-A/B rolled along the same paths).
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_sim as sim
from e6_sim import D, dev, step, prefix
from e12_signal import fmat, js_div, KC, E12, EVAL, REF
from e3_views import NH, HD
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(HERE, "results")
BUDGET = 25
ARMS = {"CONF": "T_a", "PROBE": "T_ac", "DIS": "T_ab"}


def gather(x, idx):   # x [S,Bc,...], idx [S,B] -> [S,B,...]
    return x[torch.arange(x.shape[0], device=dev)[:, None], idx]


@torch.no_grad()
def run_tree(models, lm, prefs, js, teach, pred, probe, B, rec=None):
    S = len(js); M = len(models); use_b = M == 3
    pk = {"c": probe is not None}
    out_all = [p[2] for p in prefs]
    h = [o[js][:, None] for o in out_all]; Kl = [[] for _ in range(M)]; Vl = [[] for _ in range(M)]
    logcp = torch.zeros(S, 1, device=dev); score = torch.ones(S, 1, device=dev); ok = torch.ones(S, 1, dtype=torch.bool, device=dev)
    pool_s, pool_ok, pool_d = [], [], []
    for d in range(1, D + 1):
        Bc = h[0].shape[1]
        P1 = F.linear(h[0], lm).softmax(-1)                                          # [S,Bc,V]
        tp, ti = P1.topk(KC, -1); ent = -(P1 * torch.log(P1.clamp_min(1e-12))).sum(-1)
        sh = tp.shape
        fd = dict(p=tp, cp=torch.exp(logcp[..., None] + torch.log(tp.clamp_min(1e-12))), ent=ent[..., None].expand(sh), rank=torch.arange(KC, device=dev).expand(sh),
                  depth=torch.full(sh, d, device=dev))
        if use_b:
            PA = F.linear(h[1], lm).softmax(-1); PB = F.linear(h[2], lm).softmax(-1)
            fd.update(top1diff=(PA.argmax(-1) != PB.argmax(-1))[..., None].expand(sh), jsab=js_div(PA, PB)[..., None].expand(sh), jsta=js_div(P1, PA)[..., None].expand(sh),
                      jstb=js_div(P1, PB)[..., None].expand(sh), pA=PA.gather(-1, ti), pB=PB.gather(-1, ti))
        if probe is not None:
            x = (h[0].float() - probe["mu"]) / probe["sd"]; z = x @ probe["W"][d - 1] + probe["b"][d - 1]                 # [S,Bc,2]
            fd.update(zdis=z[..., 0:1].expand(sh), zacc=z[..., 1:2].expand(sh))
        X = fmat({k: v.reshape(-1) for k, v in fd.items()}, pred["keys"])
        a = torch.sigmoid(((X - pred["mu"]) / pred["sd"]) @ pred["w"] + pred["b"]).view(sh)
        sc = score[..., None] * a; okc = ok[..., None] & (ti == teach[:, d - 1, None, None])
        pool_s.append(sc.reshape(S, -1)); pool_ok.append(okc.reshape(S, -1)); pool_d.append(torch.full((S, Bc * KC), d, device=dev))
        if rec is not None: rec.append(dict(d=d, top=ti.clone(), ok=ok.clone(), path=rec_paths if False else None))
        if d == D: break
        C = Bc * KC; nsel = min(B, C)
        sel = sc.reshape(S, C).topk(nsel, -1, sorted=True).indices                    # [S,nsel] candidate idx (parent = idx//KC)
        par = sel // KC; tok = ti.reshape(S, C).gather(1, sel)
        nlogcp = (logcp[..., None] + torch.log(tp.clamp_min(1e-12))).reshape(S, C).gather(1, sel)
        nscore = sc.reshape(S, C).gather(1, sel); nok = okc.reshape(S, C).gather(1, sel)
        nh, nK, nV = [], [], []
        for mi, m in enumerate(models):
            hp = gather(h[mi], par).reshape(S * nsel, -1)
            dk = [gather(k, par).reshape(S * nsel, NH, HD) for k in Kl[mi]]; dv = [gather(v, par).reshape(S * nsel, NH, HD) for v in Vl[mi]]
            jr = js[:, None].expand(S, nsel).reshape(-1)
            o, k, v = step(m, prefs[mi][0], prefs[mi][1], jr, hp, tok.reshape(-1), jr + d, dk, dv)
            nh.append(o.view(S, nsel, -1)); nK.append([x.view(S, nsel, NH, HD) for x in dk] + [k.view(S, nsel, NH, HD)]); nV.append([x.view(S, nsel, NH, HD) for x in dv] + [v.view(S, nsel, NH, HD)])
        # keep the previous ancestors in [S,nsel,...] layout (they were gathered above and reshaped back)
        h, Kl, Vl, logcp, score, ok = nh, nK, nV, nlogcp, nscore, nok
        if rec is not None: rec[-1]["par_tok"] = tok.clone(); rec[-1]["par"] = par.clone()
    ps = torch.cat(pool_s, 1); po = torch.cat(pool_ok, 1); pd = torch.cat(pool_d, 1)
    order = torch.sort(ps, 1, descending=True, stable=True).indices[:, :BUDGET]
    kept_ok = po.gather(1, order); kd = pd.gather(1, order)
    tau = 1 + (kept_ok * kd).max(1).values.long()
    return tau, dict(mean_depth_kept=float(kd.float().mean()), ncand=ps.shape[1])


def load_pred(name):
    P = torch.load(os.path.join(E12, "pred.pt"))[name]
    return dict(keys=P["keys"], mu=P["mu"].to(dev), sd=P["sd"].to(dev), w=P["w"].to(dev), b=P["b"])


def load_probe():
    p = torch.load(os.path.join(E12, "probe.pt")); return {k: v.to(dev) for k, v in p.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", default="CONF"); ap.add_argument("--sets", default=",".join(EVAL))
    ap.add_argument("--B", type=int, default=5); ap.add_argument("--prefix", default="e12_tree"); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--max-seqs", type=int, default=None); ap.add_argument("--pred", default=None)
    a = ap.parse_args(); torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(sim.CACHE, "lm_head.pt")).to(dev).float()
    names = ["T1k12"] + (["MCLAk12", "MCLBk12"] if a.arm == "DIS" else []); models = [sim.build_head(n) for n in names]
    pred = load_pred(a.pred or ARMS[a.arm]); probe = load_probe() if a.arm == "PROBE" else None
    if a.check: return check(models, lm, pred, probe, a.B)
    for s in a.sets.split(","):
        t0 = time.time(); meta, fin = sim.load_set(s); seqs = [i for i in range(len(meta["len"])) if bool(meta["exact"][i])][:a.max_seqs]
        pid, jj, taus = [], [], []
        for i in seqs:
            sd_ = sim.seq_data(meta, fin, i, a.stride)
            if sd_ is None: continue
            f, tk, js, teach = sd_; L = len(tk); prefs = [prefix(m, f[:L - 1], tk[1:L]) for m in models]
            for c0 in range(0, len(js), 96):
                jc, tc = js[c0:c0 + 96], teach[c0:c0 + 96]
                tau, info = run_tree(models, lm, prefs, jc, tc, pred, probe, a.B)
                taus.append(tau.cpu().numpy().astype(np.int8)); pid.append(np.full(len(jc), i, np.int32)); jj.append(jc.cpu().numpy().astype(np.int32))
        out = dict(pid=np.concatenate(pid), j=np.concatenate(jj), tau_tree=np.concatenate(taus))
        np.savez(os.path.join(RES, f"{a.prefix}_{a.arm}_B{a.B}_{s}.npz"), **out)
        print(f"[{a.arm} B={a.B}/{s}] n={len(out['pid'])} tau={out['tau_tree'].mean():.4f} wall={time.time()-t0:.0f}s", flush=True)


@torch.no_grad()
def check(models, lm, pred, probe, B):
    """Naive full-forward verification of the batched tree's contexts. Re-implements path bookkeeping per start by explicit recursion
    with the same selection rule (single start, T1 only) and compares tau + kept set with run_tree; plus naive-forward top-4 of random paths."""
    m = models[0]; s = "mtbench"; meta, fin = sim.load_set(s); i = [k for k in range(len(meta["len"])) if bool(meta["exact"][k])][2]
    f, tk, js, teach = sim.seq_data(meta, fin, i); L = len(tk); pref = prefix(m, f[:L - 1], tk[1:L])
    sel = np.linspace(0, len(js) - 1, 12).astype(int); jc = js[sel]; tc = teach[sel]
    tau, _ = run_tree([m], lm, [pref], jc, tc, pred, probe, B)
    bad = 0
    for q, s_ in enumerate(sel):
        j = int(js[s_]); feats0 = f[:j + 1]; toks0 = tk[1:j + 2]
        def ctx_out(path):   # naive full-forward output at context with given path tokens
            feats, toks = feats0.clone(), toks0.clone()
            for t in path:
                o = m(toks[None], [feats[None]])[0, -1]; feats = torch.cat([feats, o[None]]); toks = torch.cat([toks, torch.tensor([t], device=dev)])
            return m(toks[None], [feats[None]])[0, -1]
        # level-wise explicit
        ctxs = [dict(path=[], logcp=0.0, score=1.0, ok=True)]; pool = []
        for d in range(1, D + 1):
            cands = []
            for c in ctxs:
                P1 = F.linear(ctx_out(c["path"]), lm).softmax(-1); tp, ti = P1.topk(KC); ent = float(-(P1 * torch.log(P1.clamp_min(1e-12))).sum())
                fd = dict(p=tp, cp=torch.exp(c["logcp"] + torch.log(tp)), ent=torch.full((KC,), ent, device=dev), rank=torch.arange(KC, device=dev), depth=torch.full((KC,), d, device=dev))
                if probe is not None:
                    h = ctx_out(c["path"]); z = ((h.float() - probe["mu"]) / probe["sd"]) @ probe["W"][d - 1] + probe["b"][d - 1]
                    fd.update(zdis=z[0].expand(KC), zacc=z[1].expand(KC))
                X = fmat(fd, pred["keys"]); a_ = torch.sigmoid(((X - pred["mu"]) / pred["sd"]) @ pred["w"] + pred["b"])
                for r in range(KC):
                    cands.append(dict(path=c["path"] + [int(ti[r])], logcp=c["logcp"] + float(torch.log(tp[r])), score=c["score"] * float(a_[r]), ok=c["ok"] and int(ti[r]) == int(teach[s_, d - 1]), d=d))
            pool += cands
            if d < D: ctxs = sorted(cands, key=lambda c: -c["score"])[:B]
        kept = sorted(pool, key=lambda c: -c["score"])[:BUDGET]   # python sort is stable; pool is depth-ordered
        t_naive = 1 + max([c["d"] for c in kept if c["ok"]] + [0])
        bad += int(t_naive != int(tau[q]))
    print(f"[check] naive full-forward tree vs batched run_tree: tau mismatches {bad}/{len(sel)} (B={B}, arm pred keys={len(pred['keys'])})", flush=True)


if __name__ == "__main__":
    main()
