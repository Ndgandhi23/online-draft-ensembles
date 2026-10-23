"""E8: depth-gated mixing (E8a, no training) and one-trunk K-expert LoRA MCL head (E8c). See experiment8.md.

    python code/e8_train.py --a-select                       # E8a: choose g in {2,3} per pair on the 100-prompt sharegpt_val subset
    python code/e8_train.py --K 2 --eps 0.1                   # E8c main arm (trunk from e7_T1.pt, 2 LoRA experts, MCL)
    python code/e8_train.py --K 1                             # K1 control (one LoRA, plain TTT)
    python code/e8_train.py --K 2 --eps 0.1 --frozen          # ablation: trunk frozen
    python code/e8_train.py --winshare K2                     # win shares of the two experts on the 8 eval sets
Expert k = trunk + LoRA_k (rank 32, alpha 32) on FFN gate/up/down. Tree nodes: each expert carries its own feature chain (own
predictions, as in training); depth-gated tree: depths < g from expert 0, depths >= g alternate expert 0/1 children (e6_sim.run_seq g=).
"""
import argparse, json, os, sys, time, types
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3
import e6_sim as sim
import e7_train as e7
from moe import P_W, V_W

CACHE, RES = e3.CACHE, e3.RES
U, EPOCHS, R_, ALPHA = 3, 2, 32, 32
dev = "cuda"
SC = {"final": 1.0}
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
CK = {"K2": ("e8_K2.pt", 2), "K2F": ("e8_K2F.pt", 2), "K1": ("e8_K1.pt", 1)}


class LoraLin(nn.Module):
    """base linear + K LoRA deltas; self.k selects the active expert (None = trunk only)."""
    def __init__(self, base, K, bstd):
        super().__init__()
        self.base, self.k, self.scale = base, None, ALPHA / R_
        i, o = base.in_features, base.out_features
        self.A = nn.ParameterList([nn.Parameter(torch.randn(R_, i) / i ** 0.5) for _ in range(K)])
        self.B = nn.ParameterList([nn.Parameter(torch.randn(o, R_) * bstd[k]) for k in range(K)])

    def fwd_k(self, x, k):
        return self.base(x) + F.linear(F.linear(x, self.A[k]), self.B[k]) * self.scale

    def forward(self, x):
        return self.base(x) if self.k is None else self.fwd_k(x, self.k)


class MoEHead(nn.Module):
    def __init__(self, K, bstd=None, from_ckpt=True):
        super().__init__()
        self.h = e3.Head(e3.load_sd(), 1)
        if from_ckpt:
            r = self.h.load_state_dict(torch.load(os.path.join(CACHE, "ckpt", "e7_T1.pt")), strict=False)
            assert r.unexpected_keys == [] and r.missing_keys == ["embed"], r
        bstd = bstd or [0.0] + [1e-4] * (K - 1)
        for n in ("gate", "up", "down"): setattr(self.h, n, LoraLin(getattr(self.h, n), K, bstd))
        self.K = K

    def expert(self, k):
        def f(nxt, feats, noise=False):
            for n in ("gate", "up", "down"): getattr(self.h, n).k = k
            return self.h(nxt, feats, noise=noise)
        return f

    def view(self, k):
        """Duck-typed head for e6_sim (fc, q,k,v,o, norm_w, embed, gate/up/down with expert k's LoRA)."""
        h = self.h; b = lambda m: (lambda x: m.fwd_k(x, k))
        return types.SimpleNamespace(fc=h.fc, q=h.q, k=h.k, v=h.v, o=h.o, norm_w=h.norm_w, embed=h.embed, gate=b(h.gate), up=b(h.up), down=b(h.down))

    def sd(self): return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k != "h.embed"}


def build_expert(name):
    tag, k = name.split("."); f, K = CK[tag]
    m = MoEHead(K, from_ckpt=False).to(dev).eval()
    r = m.load_state_dict(torch.load(os.path.join(CACHE, "ckpt", f)), strict=False)
    assert r.unexpected_keys == [] and r.missing_keys == ["h.embed"], r
    for p in m.parameters(): p.requires_grad_(False)
    _keep.append(m)
    return m.view(int(k))
_keep = []


class Val(e7.Val):
    @torch.no_grad()
    def tau_g(self, views, g, mode="tree"):
        tot, n = 0.0, 0
        for i, (f, tk, js, teach) in self.data.items():
            L = len(tk); pref = [sim.prefix(m, f[:L - 1], tk[1:L]) for m in views]
            for c0 in range(0, len(js), 256):
                jc, tc = js[c0:c0 + 256], teach[c0:c0 + 256]
                if mode == "chain":
                    ids = sim.run_chain(views[0], self.lm, pref[0], jc, tc); t = 1 + torch.cumprod((ids[:, :, 0] == tc).long(), 1).sum(1)
                else: t = sim.run_seq(views, self.lm, pref, jc, tc, g=g)
                tot += float(t.sum()); n += len(jc)
        return tot / n


def a_select():
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev).float(); val = Val(lm); res = {}
    HD_ = {n: sim.build_head(n) for n in ("T1", "T1s", "MCLA", "MCLB")}
    own = {n: val.tau_g([HD_[n]], 1) for n in HD_}
    print("own-tree val tau:", own, flush=True); res["own"] = own
    for a, b in [("T1", "MCLA"), ("T1", "MCLB"), ("T1", "T1s"), ("MCLA", "MCLB")]:
        ha, hb = HD_[a], HD_[b]; r = {}
        for g in (1, 2, 3):
            r[g] = val.tau_g([ha, hb], g); print(f"{a}+{b} g={g}: val tree tau {r[g]:.4f}", flush=True)
        r["best_g"] = max((2, 3), key=lambda g: r[g]); res[f"{a}+{b}"] = r
    json.dump(res, open(os.path.join(RES, "e8a_select.json"), "w"), indent=1)


@torch.no_grad()
def winshare(tag):
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    f, K = CK[tag]; m = MoEHead(K, from_ckpt=False).to(dev).eval(); m.load_state_dict(torch.load(os.path.join(CACHE, "ckpt", f)), strict=False)
    res = {}
    for s in EVAL + ["sharegpt_val"]:
        meta = e3.split(s).meta; items = [(s, i) for i in range(len(meta["len"])) if bool(meta["exact"][i])]
        wa = np.zeros(U); n = np.zeros(U); lA = np.zeros(U); lB = np.zeros(U)
        for mb in e7.micro_split(items, 8192):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            oa, ob = e7.unroll(m.expert(0), bt, U, noise=False), e7.unroll(m.expert(1), bt, U, noise=False)
            for k in range(U):
                fa, sa = e7.pos_losses(oa[k][mk], tgt, lm); fb, sb = e7.pos_losses(ob[k][mk], tgt, lm)
                la, lb = V_W * fa + P_W * sa, V_W * fb + P_W * sb
                wa[k] += (la <= lb).sum().item(); n[k] += len(la); lA[k] += la.sum().item(); lB[k] += lb.sum().item()
        res[s] = dict(winA=(wa / n).tolist(), lossA=(lA / n).tolist(), lossB=(lB / n).tolist(), n=n.tolist())
        print(s, {k: np.round(v, 4).tolist() for k, v in res[s].items()}, flush=True)
    json.dump(res, open(os.path.join(RES, f"e8_winshare_{tag}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=2); ap.add_argument("--eps", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-lr", type=float, default=None); ap.add_argument("--frozen", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--tag", default=None); ap.add_argument("--micro", type=int, default=e7.MICRO)
    ap.add_argument("--a-select", action="store_true"); ap.add_argument("--winshare", default=None)
    a = ap.parse_args()
    if a.a_select: return a_select()
    if a.winshare: return winshare(a.winshare)
    torch.backends.cuda.matmul.allow_tf32 = False
    K = a.K; mcl = K == 2; EPS = a.eps
    tag = a.tag or (f"e8_K2_eps{a.eps:g}" + ("_frozen" if a.frozen else "") if mcl else "e8_K1")
    torch.manual_seed(a.seed); t0 = time.time()
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    model = MoEHead(K).to(dev)
    for n, p in model.named_parameters(): p.requires_grad_(("A." in n or "B." in n) or not a.frozen)
    model.h.embed.requires_grad_(False)
    gates = (2, 3) if mcl else (1,)
    meta = e3.split("sharegpt_train").meta
    items = [("sharegpt_train", i) for i in range(len(meta["len"])) if bool(meta["exact"][i])]
    plans = [b for p in e3.epoch_plans(items, a.seed, EPOCHS) for b in p]
    spe = len(plans) // EPOCHS; total = len(plans)
    if a.max_steps: total = min(total, a.max_steps)
    ev_every = max(1, round(spe / 4)); warm = max(1, int(0.03 * total))
    lora = [p for n, p in model.named_parameters() if ("A." in n or "B." in n)]; trunk = [p for n, p in model.named_parameters() if not ("A." in n or "B." in n) and p.requires_grad]
    groups = [dict(params=lora, lr=a.lora_lr or a.lr)] + ([dict(params=trunk, lr=a.lr)] if trunk else [])
    params = lora + trunk
    print(f"[{tag}] train seqs={len(items)} K={K} eps={EPS} lr={a.lr} lora_lr={a.lora_lr or a.lr} frozen_trunk={a.frozen} trainable: lora={sum(p.numel() for p in lora)/1e6:.2f}M trunk={sum(p.numel() for p in trunk)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1.0))
    val = Val(lm)
    def evaluate():
        model.eval(); views = [model.view(k) for k in range(K)]; r = {}
        for g in gates: r[f"g{g}"] = val.tau_g(views, g)
        if mcl: r["e0_tree"] = val.tau_g(views[:1], 1); r["e1_tree"] = val.tau_g(views[1:], 1)
        r["sel"] = max(r[f"g{g}"] for g in gates); r["g"] = max(gates, key=lambda g: r[f"g{g}"]); return r
    curve = [dict(step=0, epoch=0.0, **evaluate())]
    print(f"[{tag}] steps/epoch={spe} total={total} eval_every={ev_every}; step0 val {curve[0]}", flush=True)
    best = (-1.0, 0, curve[0]["g"]); best_sd = None   # step 0 (= T1) is NOT a candidate: E8 compares trained models
    wins = np.zeros((2, U)); wcnt = np.zeros(U); log = []
    for step in range(total):
        model.train(); batch = plans[step]; N = e7.nresp(batch)
        for micro in (a.micro, a.micro // 2, a.micro // 4, a.micro // 8):          # OOM-retry: same math, smaller micro-batches
            opt.zero_grad(set_to_none=True); parts = np.zeros((K, U)); w_bak = (wins.copy(), wcnt.copy())
            try:
                for mb in e7.micro_split(batch, micro):
                    bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        L = []
                        for k in range(K):
                            outs = e7.unroll(model.expert(k), bt, U, noise=True)
                            L.append([V_W * (lambda ft_sf: ft_sf[0] + (P_W / V_W) * ft_sf[1])(e7.pos_losses(o[mk], tgt, lm)) for o in outs])
                        if not mcl: loss = sum(l.sum() for l in L[0]) / N
                        else:
                            tot = 0.0
                            for k in range(U):
                                la, lb = L[0][k], L[1][k]; aw = (la.detach() <= lb.detach()).float()
                                wA, wB = aw * (1 - EPS) + (1 - aw) * EPS, (1 - aw) * (1 - EPS) + aw * EPS
                                tot = tot + ((wA * la).sum() + (wB * lb).sum()) / N
                                wins[0, k] += aw.sum().item(); wins[1, k] += (1 - aw).sum().item(); wcnt[k] += len(aw)
                            loss = tot
                    if not torch.isfinite(loss): raise SystemExit(f"non-finite loss at step {step}")
                    loss.backward()
                    for hi_, ls in enumerate(L):
                        for k in range(U): parts[hi_, k] += ls[k].detach().sum().item() / N
                break
            except torch.OutOfMemoryError:
                print(f"  OOM at step {step} micro={micro}; retrying smaller", flush=True)
                wins[:], wcnt[:] = w_bak; L = loss = None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        else: raise SystemExit("OOM even at smallest micro")
        gn = torch.nn.utils.clip_grad_norm_(params, 0.5)
        if not torch.isfinite(gn): raise SystemExit(f"non-finite grad at step {step}")
        opt.step(); sched.step()
        if (step + 1) % 10 == 0 or step + 1 == total:
            r = dict(step=step + 1, gn=round(float(gn), 3), per_head_step_loss=parts.round(4).tolist(), n=N, t=round(time.time() - t0))
            if mcl:
                r["winA_by_step"] = (wins[0] / np.maximum(wcnt, 1)).round(3).tolist(); r["winA_overall"] = round(float(wins[0].sum() / max(wcnt.sum(), 1)), 3)
                r["B_norm"] = [round(float(sum(p.float().pow(2).sum() for n_, p in model.named_parameters() if f"B.{k}" in n_).sqrt()), 4) for k in range(K)]
            log.append(r); print(r, flush=True)
            if mcl and (r["winA_overall"] > .95 or r["winA_overall"] < .05): print("  !! COLLAPSE: one expert wins >95%", flush=True)
        if (step + 1) % ev_every == 0 or step + 1 == total:
            r = dict(step=step + 1, epoch=round((step + 1) / spe, 3), **evaluate())
            if mcl: r["winA_cum"] = (wins[0] / np.maximum(wcnt, 1)).round(3).tolist()
            curve.append(r); print("[val]", r, flush=True)
            if r["sel"] > best[0]:
                best = (r["sel"], step + 1, r["g"]); best_sd = model.sd(); torch.save(best_sd, os.path.join(CACHE, "ckpt", f"{tag}.pt"))   # saved immediately
            torch.cuda.empty_cache()
    pth = os.path.join(CACHE, "ckpt", f"{tag}.pt"); torch.save(best_sd, pth)
    out = dict(tag=tag, K=K, eps=EPS, lr=a.lr, frozen=a.frozen, steps=total, steps_per_epoch=spe, best_step=best[1], best_val=best[0], best_g=best[2],
               curve=curve, log=log, ckpt=pth, wall=time.time() - t0, step0_val=curve[0]["sel"])
    if mcl: out["win_overall"] = float(wins[0].sum() / wcnt.sum()); out["win_final"] = (wins[0] / np.maximum(wcnt, 1)).tolist()
    json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    print(f"[{tag}] done. best step {best[1]} g={best[2]} val {best[0]:.4f} (step0 {curve[0]['sel']:.4f}) wall={out['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
