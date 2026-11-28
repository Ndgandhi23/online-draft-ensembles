"""E2: multi-domain upcycled MoE vs dense / wide / ensemble baselines, on cached FFN features.

    python code/e2_run.py --arm D1        (one arm per call; see ARMS)
    Dependencies: DE needs D1; BTX and BTXo need SP_gsm, SP_spider; BTXo needs BTX.

Exact definitions chosen here (see also experiment2.md):
  T1        = mean over passes/positions of 1.0*SmoothL1(feat) + 0.1*softCE(teacher dist)   (same as 02_run)
  top2CE    = for each position: logsumexp over vocab with the single highest-scoring NON-target logit removed
              from the denominator, minus the target logit.  I.e. -z_y + log sum_{v != j*} exp z_v,
              j* = argmax_{v != y} z_v (j* detached by construction: it is an argmax index). Target ranked
              2nd (behind one distractor) therefore costs the same as ranking it 1st.
  D1set     = T1 + 0.1 * top2CE
  BTX       = experts [B0 FFN, SP_gsm, SP_spider] + linear router on rms(x, norm_w). Stage a (router only,
              experts frozen, 1 epoch of the mix): CE to argmin_e per-position T1 of expert e (computed on the fly).
              Stage b (1 epoch, experts+router): top-1 hard assignment by router argmax, T1 on the chosen expert's
              output + router argmin-CE + 0.01 * switch load balance.
  UP        = 4 copies of the public FFN (+1e-3*row-std noise on gate/up), linear router (N(0,1e-3) init), top-1
              Switch routing: out = E_e(x) * (g_e / g_e.detach()), g = softmax(router); T1 + 0.01*switch LB.
  UPset     = UP, but the top-3 experts are run (each scaled by g/g.detach()); T1 averaged over the 3 passes
              plus 1.0 * P_W * wta(hard CE of 3 passes) (moe.wta, eps=0.1) + 0.01 LB (on the top-1 assignment).
  Readouts  single = pass 0 top-N (for routed models: the top-1 expert), pooled = round-robin dedupe over passes
              (pooled_cover), b3 = top-N of the mean of the passes' softmax distributions.
"""
import argparse, importlib, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moe
from moe import rms, pooled_cover, quartile_ids, wta, eagle_terms, P_W, V_W
run = importlib.import_module("02_run")

H, I = 4096, 11008
CK, RES, CACHE = os.path.join(run.CACHE, "ckpt"), run.RES, run.CACHE
EPOCHS, BS, LR = 6, 512, 5e-5
NS = (1, 2, 3, 4, 5, 6, 7, 8)
lm_head = torch.load(os.path.join(CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)


def ac():
    return torch.autocast("cuda", dtype=torch.bfloat16)


# ------------------------------------------------------------------ data
def load_mix():
    g, s = run.load_split("train"), run.load_split("spider_train")
    gtr, gva = run.split_val(g)
    str_, sva = run.split_val(s)
    for d in (str_, sva):
        d["pid"] = d["pid"] + 10000
    for d, k in ((gtr, 0), (gva, 0), (str_, 1), (sva, 1)):
        d["dom"] = torch.full_like(d["label"], k)
    cat = lambda a, b: {k: torch.cat([a[k], b[k]]) for k in a}
    return cat(gtr, str_), cat(gva, sva), gva, sva


# ------------------------------------------------------------------ models (interface: model(x, mode, K) -> [B,K,H], info)
class Dense(nn.Module):
    def __init__(self, norm_w, gate, up, down, mult=1):
        super().__init__()
        self.register_buffer("norm_w", norm_w.float().clone())
        self.gate = nn.Parameter(gate.float().repeat(mult, 1))
        self.up = nn.Parameter(up.float().repeat(mult, 1))
        self.down = nn.Parameter(down.float().repeat(1, mult) / mult)   # function-preserving widening

    def noise(self, seed, start_block=1, scale=1e-3):
        g = torch.Generator(device=self.gate.device).manual_seed(seed)
        with torch.no_grad():
            for P in (self.gate, self.up):
                std = P[:I].std(1, keepdim=True).clone()
                for b in range(start_block, P.shape[0] // I):
                    P[b * I:(b + 1) * I] += scale * std * torch.randn(I, H, device=P.device, generator=g)

    def res(self, x):
        n = rms(x, self.norm_w)
        a = F.silu(F.linear(n, self.gate)) * F.linear(n, self.up)
        return x + F.linear(a, self.down)

    def forward(self, x, mode="eval", K=1):
        return self.res(x)[:, None], {}


class Multi(nn.Module):
    def __init__(self, experts, norm_w, router_std=1e-3):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.register_buffer("norm_w", norm_w.float().clone())
        self.router = nn.Linear(H, len(experts))
        nn.init.normal_(self.router.weight, std=router_std); nn.init.zeros_(self.router.bias)

    def logits(self, x):
        return self.router(rms(x, self.norm_w)).float()

    def apply(self, x, idx):                                         # idx [B,k] expert ids; runs only selected experts
        B, k = idx.shape
        out = x.new_zeros(B, k, H)
        for j in range(k):
            for e, ex in enumerate(self.experts):
                sel = (idx[:, j] == e).nonzero().squeeze(1)
                if len(sel):
                    out[sel, j] = ex.res(x[sel]).to(out.dtype)
        return out

    def apply_all(self, x):
        return torch.stack([ex.res(x) for ex in self.experts], 1)

    def forward(self, x, mode="eval", K=1):
        idx = self.logits(x).topk(K, -1).indices
        return self.apply(x, idx), {"route": idx}


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x, mode="eval", K=1):
        return torch.stack([m.res(x) for m in self.members], 1), {}


def public_dense(mult=1):
    return Dense(*run.head_ffn_weights(), mult=mult)


def load_dense(path, mult=1):
    m = public_dense(mult)
    sd = torch.load(path)
    m.load_state_dict({k: v for k, v in sd.items() if k in ("norm_w", "gate", "up", "down")})
    return m


# ------------------------------------------------------------------ losses
def terms(out, tgt, tprob, y, want_t2=False):
    """out [B,K,H]. Returns per-position feat [B,K], soft [B,K], hard CE [B,K], top2CE [B,K] (or None)."""
    K = out.shape[1]
    feat = F.smooth_l1_loss(out.float(), tgt[:, None].float().expand_as(out), reduction="none").mean(-1)
    logits = F.linear(out, lm_head).float()
    logp = logits.log_softmax(-1)
    soft = -(tprob[:, None] * logp).sum(-1)
    yi = y[:, None, None].expand(-1, K, 1)
    hard = -logp.gather(-1, yi).squeeze(-1)
    t2 = None
    if want_t2:
        zt = logits.gather(-1, yi)
        j = logits.scatter(-1, yi, -float("inf")).argmax(-1, keepdim=True)   # best non-target
        t2 = (logits.scatter(-1, j, -float("inf")).logsumexp(-1, keepdim=True) - zt).squeeze(-1)
    return feat, soft, hard, t2


def t1_of(feat, soft):
    return V_W * feat + P_W * soft


def switch_lb(idx1, probs, E):
    f = torch.bincount(idx1, minlength=E).float() / idx1.shape[0]
    return E * (f * probs.mean(0)).sum()


# ------------------------------------------------------------------ training loop
def fit(groups, step_fn, mix, pool, total, seed, log, name, val_cb=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    params = [p for gr in groups for p in gr["params"]]
    opt = torch.optim.AdamW(groups, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1.0) * max(0.1, 1 - s / total))
    X, T, Y = mix["ffn_in"], mix["tgt"], mix["label"]
    spe = len(pool) // BS
    perm, pos, t0 = None, 0, time.time()
    for step in range(1, total + 1):
        if perm is None or pos + BS > len(perm):
            perm, pos = pool[torch.randperm(len(pool), device="cuda", generator=g)], 0
        idx = perm[pos:pos + BS]; pos += BS
        x, tgt, y = X[idx].float(), T[idx], Y[idx]
        with ac():
            with torch.no_grad():
                tprob = F.linear(tgt, lm_head).float().softmax(-1)
        loss, st = step_fn(x, tgt, y, tprob)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step} in {name}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        opt.step(); sched.step()
        if step % 100 == 0 or step == total:
            rec = dict(step=step, loss=loss.item(), t=round(time.time() - t0),
                       **{k: (v.item() if torch.is_tensor(v) else v) for k, v in st.items()})
            log.append(rec); print(name, rec, flush=True)
        if val_cb and (step % spe == 0 or step == total):
            val_cb(step)


def mean_t1(out, tgt, tprob, y, gamma=0.0):
    feat, soft, hard, t2 = terms(out, tgt, tprob, y, want_t2=gamma > 0)
    t1 = t1_of(feat, soft).mean()
    return t1, feat, soft, hard, t2


def dense_step(model, gamma=0.0):
    def f(x, tgt, y, tprob):
        with ac():
            out, _ = model(x)
            t1, feat, soft, hard, t2 = mean_t1(out, tgt, tprob, y, gamma)
        loss = t1 + (gamma * t2.mean() if gamma > 0 else 0.0)
        st = dict(t1=t1.detach(), hard=hard.mean().detach())
        if gamma > 0:
            st["top2"] = t2.mean().detach()
        return loss, st
    return f


def argmin_label(model, x, tgt, y, tprob):
    with torch.no_grad(), ac():
        feat, soft, _, _ = terms(model.apply_all(x), tgt, tprob, y)
    t1 = t1_of(feat, soft)
    return t1.argmin(-1), t1


def btx_a_step(model, dom_ref):
    def f(x, tgt, y, tprob):
        lab, _ = argmin_label(model, x, tgt, y, tprob)
        with ac():
            lg = model.logits(x)
        ce = F.cross_entropy(lg, lab)
        return ce, dict(ce=ce.detach(), acc=(lg.argmax(-1) == lab).float().mean(),
                        lab_frac=torch.bincount(lab, minlength=3).float().div(len(lab)).tolist())
    return f


def btx_b_step(model, lb_w=0.01):
    def f(x, tgt, y, tprob):
        lab, _ = argmin_label(model, x, tgt, y, tprob)
        with ac():
            lg = model.logits(x)
            top = lg.detach().argmax(-1, keepdim=True)
            out = model.apply(x, top)
            t1, feat, soft, hard, _ = mean_t1(out, tgt, tprob, y)
        ce = F.cross_entropy(lg, lab)
        lb = switch_lb(top[:, 0], lg.softmax(-1), lg.shape[1])
        loss = t1 + ce + lb_w * lb
        return loss, dict(t1=t1.detach(), ce=ce.detach(), lb=lb.detach(), acc=(top[:, 0] == lab).float().mean(),
                          use=torch.bincount(top[:, 0], minlength=3).float().div(len(lab)).tolist())
    return f


def up_step(model, k, beta=0.0, lb_w=0.01):
    E = len(model.experts)
    def f(x, tgt, y, tprob):
        with ac():
            lg = model.logits(x)
        g = lg.softmax(-1)
        idx = lg.detach().topk(k, -1).indices
        gs = g.gather(1, idx)
        scale = gs / gs.detach()                                     # forward value exactly 1, gradient reaches router
        with ac():
            out = model.apply(x, idx) * scale[..., None]
            t1, feat, soft, hard, _ = mean_t1(out, tgt, tprob, y)
        lb = switch_lb(idx[:, 0], g, E)
        loss = t1 + lb_w * lb
        st = dict(t1=t1.detach(), hard=hard.mean().detach(), lb=lb.detach(),
                  use=torch.bincount(idx[:, 0], minlength=E).float().div(len(y)).tolist())
        if beta > 0:
            w = wta(hard)
            loss = loss + beta * P_W * w
            st["wta"] = w.detach()
        return loss, st
    return f


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate2(model, d, K, bs=1024):
    model.eval()
    tops, avgs, routes = [], [], []
    for s in range(0, d["label"].shape[0], bs):
        x = d["ffn_in"][s:s + bs].cuda().float()
        with ac():
            out, info = model(x, "eval", K)
            lg = F.linear(out, lm_head).float()
        tops.append(lg.topk(8, -1).indices)
        if K > 1:
            avgs.append(lg.softmax(-1).mean(1).topk(8, -1).indices)
        if "route" in info:
            routes.append(info["route"])
    top = torch.cat(tops)
    label = d["label"].cuda().long()
    ent = d["ent"].cuda().float()
    q = quartile_ids(ent)
    hit = {"single": {N: (top[:, 0, :N] == label[:, None]).any(1) for N in NS}}
    if K > 1:
        hit["pooled"] = pooled_cover(top, label, NS)
        avg = torch.cat(avgs)
        hit["b3"] = {N: (avg[:, :N] == label[:, None]).any(1) for N in NS}
    res = {}
    for r, h in hit.items():
        res[r] = dict(cover={str(N): h[N].float().mean().item() for N in NS},
                      cover_entq={str(N): [h[N][q == i].float().mean().item() for i in range(4)] for N in NS})
    if K > 1:
        res["pooled"]["per_pass_top1"] = (top[:, :, 0] == label[:, None]).float().mean(0).tolist()
        for N in (2, 4):
            first = (top[:, 0, :N] == label[:, None]).any(1)
            rest = (top[:, 1:, :N] == label[:, None, None]).any(-1).any(-1)
            hit["pooled"][f"rescue_{N}"] = rest & ~first
            res["pooled"][f"rescue_{N}"] = (rest & ~first).float().mean().item()
    aux = dict(pid=d["pid"].cpu().numpy(), ent=ent.cpu().numpy(), entq=q.cpu().numpy())
    if routes:
        aux["route"] = torch.cat(routes).cpu().numpy()
    hits = {r: {(f"hit_{k}" if isinstance(k, int) else k): v.cpu().numpy() for k, v in h.items()} for r, h in hit.items()}
    return res, hits, aux


def get_sets(val, gva, sva):
    s = {"val": val, "val_gsm": gva, "val_spider": sva}
    for n in ("gsm_test", "spider", "mbpp"):
        s[n] = run.load_split(n)
    return s


def eval_and_save(arm, pre, model, K, sets, results, readout_map=None, only=None):
    for sn, d in sets.items():
        if only and sn not in only:
            continue
        res, hits, aux = evaluate2(model, d, K)
        for r in res:
            rn = (readout_map or {}).get(r, r)
            if rn is None:
                continue
            results.setdefault(sn, {})[rn] = res[r]
            np.savez(os.path.join(RES, f"e2_{pre}{arm}_{rn}_{sn}.npz"), **hits[r], **aux)
        if "route" in aux:
            np.savez(os.path.join(RES, f"e2_{pre}{arm}_route_{sn}.npz"), route=aux["route"], pid=aux["pid"])
        print(arm, sn, {rn: {N: round(v["cover"][N], 4) for N in ("1", "2", "4")} for rn, v in results[sn].items()}, flush=True)


def save_json(arm, pre, args, steps, wall, compute, params, log, results, notes):
    json.dump(dict(arm=arm, args=vars(args), steps=steps, wall_s=round(wall), compute=compute, params=params,
                   notes=notes, log=log, results=results), open(os.path.join(RES, f"e2_{pre}{arm}.json"), "w"), indent=1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["B0", "B1", "D1", "D1set", "D1w", "DE", "SP_gsm", "SP_spider",
                                                      "BTX", "BTXo", "UP", "UPset"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="60 steps, outputs prefixed smoke_")
    args = ap.parse_args()
    arm, pre = args.arm, ("smoke_" if args.smoke else "")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    t0 = time.time()
    mix, val, gva, sva = load_mix()
    TOTAL_FULL = EPOCHS * (len(mix["label"]) // BS)
    TOTAL = 60 if args.smoke else TOTAL_FULL
    SPE = len(mix["label"]) // BS
    notes = dict(total_steps_D1=TOTAL_FULL, n_train_mix=len(mix["label"]), steps_per_epoch=SPE)
    sets = get_sets(val, gva, sva)
    dev = {k: v.cuda() for k, v in mix.items() if k != "pid"}
    dev["label"] = dev["label"].long()
    vgpu = {k: v.cuda() for k, v in val.items()}
    pool_all = torch.arange(len(mix["label"]), device="cuda")
    pool_g, pool_s = (dev["dom"] == 0).nonzero().squeeze(1), (dev["dom"] == 1).nonzero().squeeze(1)
    log, results = [], {}
    nw, gate, up, down = run.head_ffn_weights()
    ck = lambda n: os.path.join(CK, f"e2_{pre}{n}.pt")

    def vcb(model, K, name):
        def cb(step):
            r, _, _ = evaluate2(model, vgpu, K)
            s = {k: round(v["cover"]["1"], 4) for k, v in r.items()}
            s2 = {k: round(v["cover"]["2"], 4) for k, v in r.items()}
            log.append(dict(step=step, val_cov1=s, val_cov2=s2)); print(name, "step", step, "val cov@1", s, "cov@2", s2, flush=True)
            model.train()
        return cb

    def dense_arm(name, mult=1, gamma=0.0, pool=pool_all, seed=0):
        torch.manual_seed(seed)
        m = public_dense(mult).cuda()
        if mult > 1:
            m.noise(123)
        fit([dict(params=list(m.parameters()))], dense_step(m, gamma), dev, pool, TOTAL, seed, log, name, vcb(m, 1, name))
        torch.save(m.state_dict(), ck(name))
        return m

    if arm in ("B0", "B1"):
        m = public_dense().cuda() if arm == "B0" else load_dense(os.path.join(CK, "B1_s0.pt")).cuda()
        eval_and_save(arm, "", m, 1, sets, results)
        if arm == "B0":                                              # parity with the existing pipeline
            old = json.load(open(os.path.join(RES, "B0_s0.json")))["results"]["final/dense/gsm_test"]["single"]
            diff = max(abs(old[str(N)] - results["gsm_test"]["single"]["cover"][str(N)]) for N in NS)
            print("parity vs B0_s0.json gsm_test max|diff|", diff); notes["parity_B0_gsm_test"] = diff
        save_json(arm, "", args, 0, time.time() - t0, {"single": 1}, {"single": 1}, log, results, notes)
        return

    if arm == "D1":
        # check that terms() matches upstream eagle_terms
        x, tgt, y = dev["ffn_in"][:256].float(), dev["tgt"][:256], dev["label"][:256]
        m0 = public_dense().cuda()
        with ac():
            with torch.no_grad():
                tprob = F.linear(tgt, lm_head).float().softmax(-1)
                out, _ = m0(x)
                f1, s1, h1, t2 = terms(out, tgt, tprob, y, want_t2=True)
                f0, s0, h0 = eagle_terms(out, tgt, tprob, lm_head, y)
                lg = F.linear(out, lm_head).float()[:, 0]
        ref_t2 = []
        for i in range(lg.shape[0]):
            z = lg[i].clone(); zt = z[y[i]].item(); z[y[i]] = -1e30; j = z.argmax(); z[j] = -1e30
            ref_t2.append(torch.logsumexp(torch.cat([z[z > -1e29], torch.tensor([zt], device=z.device)]), 0).item() - zt)
        chk = dict(feat=(f1.mean(0) - f0).abs().max().item(), soft=(s1.mean(0) - s0).abs().max().item(),
                   hard=(h1.mean(0) - h0.mean(0)).abs().max().item(),
                   top2=(t2[:, 0].cpu() - torch.tensor(ref_t2)).abs().max().item())
        print("terms parity vs eagle_terms / direct top2CE:", chk, flush=True); notes["terms_parity"] = chk
        assert max(chk.values()) < 1e-3, chk
        del m0
    if arm in ("D1", "D1set", "D1w"):
        m = dense_arm(arm, mult=3 if arm == "D1w" else 1, gamma=0.1 if arm == "D1set" else 0.0)
        eval_and_save(arm, pre, m, 1, sets, results)
        c = 3 if arm == "D1w" else 1
        save_json(arm, pre, args, TOTAL, time.time() - t0, {"single": c}, {"single": c}, log, results, notes)
    elif arm == "DE":
        members = [load_dense(ck("D1")).cuda()]
        walls = {}
        for sd in (1, 2):
            walls[sd] = time.time()
            members.append(dense_arm(f"DE{sd}", seed=sd)); walls[sd] = round(time.time() - walls[sd])
        notes["member_train_wall_s"] = walls
        ens = Ensemble(members)
        for p in ens.parameters(): p.requires_grad_(False)
        eval_and_save(arm, pre, ens, 3, sets, results)
        save_json(arm, pre, args, TOTAL, time.time() - t0, {"pooled": 3, "b3": 3}, {"pooled": 3, "b3": 3}, log, results, notes)
    elif arm in ("SP_gsm", "SP_spider"):
        m = dense_arm(arm, pool=pool_g if arm == "SP_gsm" else pool_s)
        eval_and_save(arm, pre, m, 1, sets, results)
        save_json(arm, pre, args, TOTAL, time.time() - t0, {"single": 1}, {"single": 1}, log, results, notes)
    elif arm == "BTX":
        ex = [public_dense().cuda(), load_dense(ck("SP_gsm")).cuda(), load_dense(ck("SP_spider")).cuda()]
        model = Multi(ex, nw).cuda()
        for p in model.experts.parameters(): p.requires_grad_(False)
        fit([dict(params=list(model.router.parameters()))], btx_a_step(model, None), dev, pool_all, SPE, args.seed, log, "BTX-a", None)
        torch.save(model.state_dict(), ck("BTX_stagea"))
        res_a = {}
        eval_and_save("BTX_stagea", pre, model, 3, sets, res_a)
        notes["stage_a_results"] = res_a
        for p in model.experts.parameters(): p.requires_grad_(True)
        fit([dict(params=list(model.parameters()))], btx_b_step(model), dev, pool_all, SPE, args.seed + 1, log, "BTX-b", vcb(model, 3, "BTX-b"))
        torch.save(model.state_dict(), ck("BTX"))
        eval_and_save(arm, pre, model, 3, sets, results)
        save_json(arm, pre, args, 2 * SPE, time.time() - t0, {"single": 1, "pooled": 3, "b3": 3}, {"single": 3, "pooled": 3, "b3": 3}, log, results, notes)
    elif arm == "BTXo":
        pre_e = {0: public_dense().cuda(), 1: load_dense(ck("SP_gsm")).cuda(), 2: load_dense(ck("SP_spider")).cuda()}
        btx = Multi([public_dense().cuda() for _ in range(3)], nw).cuda()
        btx.load_state_dict(torch.load(ck("BTX")))
        post_e = {i: btx.experts[i] for i in range(3)}
        which = {"gsm_test": 1, "spider": 2, "mbpp": 0, "val_gsm": 1, "val_spider": 2}
        for sn, e in which.items():
            for tag, ex in (("oracle_post", post_e), ("oracle_pre", pre_e)):
                res, hits, aux = evaluate2(ex[e], sets[sn], 1)
                results.setdefault(sn, {})[tag] = res["single"]
                np.savez(os.path.join(RES, f"e2_{pre}{arm}_{tag}_{sn}.npz"), **hits["single"], **aux)
            print(arm, sn, {t: round(v["cover"]["2"], 4) for t, v in results[sn].items()}, flush=True)
        save_json(arm, pre, args, 0, time.time() - t0, {"single": 1}, {"single": 3}, log, results, notes)
    elif arm in ("UP", "UPset"):
        ex = []
        for e in range(4):
            d = public_dense().cuda(); d.noise(1000 + e, start_block=0); ex.append(d)
        model = Multi(ex, nw).cuda()
        step = up_step(model, 3, beta=1.0) if arm == "UPset" else up_step(model, 1)
        fit([dict(params=list(model.parameters()))], step, dev, pool_all, TOTAL, args.seed, log, arm, vcb(model, 3, arm))
        torch.save(model.state_dict(), ck(arm))
        eval_and_save(arm, pre, model, 3, sets, results)
        save_json(arm, pre, args, TOTAL, time.time() - t0, {"single": 1, "pooled": 3, "b3": 3}, {"single": 4, "pooled": 4, "b3": 4}, log, results, notes)
    print("done", arm, "wall", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
