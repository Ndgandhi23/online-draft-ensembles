"""E4: online, prequential adapters on cached FFN-only features.

  python code/e4_online.py --arm OSD-1 --split dev            # grid on dev stream, writes results/e4_dev_<arm>.json
  python code/e4_online.py --arm OSD-1 --split test --stream A  # frozen best config from the dev json
Arms: B0, OSD-1, OSD-1+R, OSD-full, MIX-K, ORACLE-D.
Prequential rule: every position's top-8 is computed before any update that uses it
(scoring of a prompt happens, then update on that prompt; in MIX the first m positions are scored
under the previous adapter before the routing decision, and the update happens after the rest is scored).
"""
import argparse, itertools, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
from moe import rms, eagle_terms, P_W, V_W
run = importlib.import_module("02_run")
CACHE, RES = run.CACHE, run.RES
DOMS = ["gsm", "spider", "mbpp"]
RANK, ALPHA, M_ROUTE, MAXK = 16, 16, 8, 4
SEEDS = 0

# ---------------------------------------------------------------- streams
def seg_specs(split, stream):
    if split == "dev":
        blocks = [("gsm", "train", 1100, 1150), ("spider", "spider_train", 1100, 1150), ("mbpp", "mbpp", 300, 350),
                  ("gsm", "train", 1150, 1200), ("spider", "spider_train", 1150, 1200), ("mbpp", "mbpp", 350, 400)]
        return blocks
    g = lambda lo, hi: ("gsm", "gsm_test", lo, hi); s = lambda lo, hi: ("spider", "spider", lo, hi); m = lambda lo, hi: ("mbpp", "mbpp", lo, hi)
    if stream == "A":
        return [g(0, 150), s(0, 150), m(0, 150), g(150, 300), s(150, 300), m(150, 300)]
    return [s(0, 150), m(0, 150), g(0, 150), s(150, 300), m(150, 300), g(150, 300)]


def build_stream(split, stream):
    specs = seg_specs(split, stream)
    cache, X, T, Y, prompts = {}, [], [], [], []
    pos = 0
    for si, (dom, ds, lo, hi) in enumerate(specs):
        if ds not in cache:
            cache[ds] = run.load_split(ds)
        d = cache[ds]
        keep = (d["pid"] >= lo) & (d["pid"] < hi)
        pid = d["pid"][keep]
        X.append(d["ffn_in"][keep]); T.append(d["tgt"][keep]); Y.append(d["label"][keep].long())
        u, cnt = np.unique(pid.numpy(), return_counts=True)
        assert len(u) == hi - lo, (ds, lo, hi, len(u))
        for c in cnt:
            prompts.append((pos, pos + int(c), DOMS.index(dom), si)); pos += int(c)
    del cache
    return (torch.cat(X).cuda(), torch.cat(T).cuda(), torch.cat(Y).cuda()), prompts


# ---------------------------------------------------------------- model
class Env:
    def __init__(self, lm_head):
        nw, g, u, d = run.head_ffn_weights()
        self.nw = nw.float().cuda(); self.base = dict(gate=g.float().cuda(), up=u.float().cuda(), down=d.float().cuda())
        self.lm = lm_head
        self.H, self.I = g.shape[1], g.shape[0]

    def forward(self, x, ad):
        """x [B,H] float. ad: None (base) or Adapter. returns [B,1,H]."""
        W = self.base if (ad is None or ad.full is None) else ad.full
        L = None if ad is None else ad.lora
        n = rms(x, self.nw)
        g, u = F.linear(n, W["gate"]), F.linear(n, W["up"])
        if L is not None:
            sc = ALPHA / RANK
            g = g + sc * F.linear(F.linear(n, L["gA"]), L["gB"])
            u = u + sc * F.linear(F.linear(n, L["uA"]), L["uB"])
        a = F.silu(g) * u
        d = F.linear(a, W["down"])
        if L is not None:
            d = d + sc * F.linear(F.linear(a, L["dA"]), L["dB"])
        return (x + d)[:, None]


class Adapter:
    def __init__(self, env, kind, lr, gen, init_from=None):
        self.kind = kind
        self.lora = self.full = None
        if kind == "lora":
            if init_from is not None:
                self.lora = {k: v.detach().clone().requires_grad_(True) for k, v in init_from.lora.items()}
            else:
                H, I = env.H, env.I
                mk = lambda o, i: (torch.randn(o, i, device="cuda", generator=gen) / i ** 0.5).requires_grad_(True)
                zr = lambda o: torch.zeros(o, RANK, device="cuda", requires_grad=True)
                self.lora = dict(gA=mk(RANK, H), gB=zr(I), uA=mk(RANK, H), uB=zr(I), dA=mk(RANK, I), dB=zr(H))
            params = list(self.lora.values())
        else:
            self.full = {k: v.clone().requires_grad_(True) for k, v in env.base.items()}
            params = list(self.full.values())
        self.params = params
        self.opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.95))


def t1_loss(env, ad, x, tgt, y, grad):
    with torch.set_grad_enabled(grad):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                tprob = F.linear(tgt, env.lm).float().softmax(-1)
            out = env.forward(x.float(), ad)
            feat, soft, _ = eagle_terms(out, tgt, tprob, env.lm, y)
        return (V_W * feat + P_W * soft).mean()


@torch.no_grad()
def score(env, ad, X, Y, s, e):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = env.forward(X[s:e].float(), ad)
        top = F.linear(out[:, 0], env.lm).float().topk(8, -1).indices
    hit = top == Y[s:e, None]
    return torch.stack([hit[:, :1].any(1), hit[:, :2].any(1), hit[:, :4].any(1)], 1)  # [n,3] bool


def update(env, ad, data, idx, steps):
    X, T, Y = data
    for _ in range(steps):
        loss = t1_loss(env, ad, X[idx], T[idx], Y[idx], True)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        ad.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ad.params, 0.5)
        ad.opt.step()


class Reservoir:
    def __init__(self, cap, seed=0):
        self.cap, self.buf, self.seen = cap, [], 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, e):
        for i in range(s, e):
            if len(self.buf) < self.cap:
                self.buf.append(i)
            else:
                j = self.rng.integers(0, self.seen + 1)
                if j < self.cap:
                    self.buf[j] = i
            self.seen += 1

    def sample(self, n):
        if not self.buf:
            return np.empty(0, dtype=np.int64)
        return self.rng.choice(np.array(self.buf), size=n, replace=len(self.buf) < n)


# ---------------------------------------------------------------- arms
def run_arm(arm, env, data, prompts, lr, steps, margin):
    X, T, Y = data
    gen = torch.Generator(device="cuda").manual_seed(SEEDS)
    N = len(prompts)
    hits = torch.zeros(X.shape[0], 3, dtype=torch.bool, device="cuda")
    ad_id = np.zeros(N, dtype=int)
    info = dict(spawned=0)
    res = Reservoir(2000) if arm == "OSD-1+R" else None
    single = Adapter(env, "full" if arm == "OSD-full" else "lora", lr, gen) if arm in ("OSD-1", "OSD-1+R", "OSD-full") else None
    bank, orc = [], {}
    prev = None
    ar = lambda s, e: torch.arange(s, e, device="cuda")
    for i, (s, e, dom, seg) in enumerate(prompts):
        if arm == "B0":
            hits[s:e] = score(env, None, X, Y, s, e)
        elif single is not None:
            hits[s:e] = score(env, single, X, Y, s, e)
            idx = ar(s, e)
            if res is not None:
                rs = res.sample(e - s)
                if len(rs):
                    idx = torch.cat([idx, torch.from_numpy(rs).cuda()])
            update(env, single, data, idx, steps)
            if res is not None:
                res.add(s, e)
            ad_id[i] = 1
        elif arm == "ORACLE-D":
            if dom not in orc:
                orc[dom] = Adapter(env, "lora", lr, gen)
            hits[s:e] = score(env, orc[dom], X, Y, s, e)
            update(env, orc[dom], data, ar(s, e), steps)
            ad_id[i] = dom + 1
        elif arm == "MIX-K":
            m = min(M_ROUTE, e - s)
            hits[s:s + m] = score(env, prev, X, Y, s, s + m)       # counted under the previous adapter
            idm = ar(s, s + m)
            lb = t1_loss(env, None, X[idm], T[idm], Y[idm], False).item()
            ls = [t1_loss(env, a, X[idm], T[idm], Y[idm], False).item() for a in bank]
            bi = int(np.argmin(ls)) if ls else None
            cur = None
            if bi is None or ls[bi] >= lb or ls[bi] > lb - margin:
                if len(bank) < MAXK:
                    cur = Adapter(env, "lora", lr, gen, init_from=bank[bi] if bi is not None else None)
                    bank.append(cur); info["spawned"] += 1
            if cur is None:
                cur = bank[bi]        # slots full: route to the best adapter even if base is lower
            if e - s > m:
                hits[s + m:e] = score(env, cur, X, Y, s + m, e)
            update(env, cur, data, ar(s, e), steps)
            prev = cur
            ad_id[i] = 1 + next(j for j, a in enumerate(bank) if a is cur)
    info["n_adapters"] = len(bank)
    return hits.cpu().numpy(), ad_id, info


def cov(hits, prompts):
    return hits.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["B0", "OSD-1", "OSD-1+R", "OSD-full", "MIX-K", "ORACLE-D"])
    ap.add_argument("--stream", default="A", choices=["A", "B"])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--lr", type=float); ap.add_argument("--steps", type=int); ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    lm_head = torch.load(os.path.join(CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)
    env = Env(lm_head)
    t0 = time.time()
    data, prompts = build_stream(a.split, a.stream)
    if a.smoke:
        prompts = prompts[:20] + prompts[150:170]
    print(f"stream {a.split}/{a.stream}: {len(prompts)} prompts, {data[0].shape[0]} positions, load {time.time()-t0:.0f}s", flush=True)
    arm = a.arm
    lrs = [1e-5, 3e-5, 1e-4] if arm == "OSD-full" else [3e-5, 1e-4, 3e-4]
    if a.split == "dev":
        grid = [(None, None, 0.0)] if arm == "B0" else [(lr, st, mg) for lr in lrs for st in (1, 2)
                for mg in ((0.0, 0.02, 0.05) if arm == "MIX-K" else (0.0,))]
        out = []
        for lr, st, mg in grid:
            t1 = time.time()
            h, ids, info = run_arm(arm, env, data, prompts, lr, st, mg)
            c = h.mean(0).tolist()
            out.append(dict(lr=lr, steps=st, margin=mg, cov1=c[0], cov2=c[1], cov4=c[2], info=info, wall=time.time() - t1))
            print(out[-1], flush=True)
        best = max(out, key=lambda r: r["cov1"])
        print("BEST", best, flush=True)
        if not a.smoke:
            json.dump(dict(arm=arm, grid=out, best=best), open(os.path.join(RES, f"e4_dev_{arm}.json"), "w"), indent=1)
        return
    if arm == "B0":
        cfg = dict(lr=None, steps=None, margin=0.0)
    elif a.lr is not None:
        cfg = dict(lr=a.lr, steps=a.steps, margin=a.margin)
    else:
        b = json.load(open(os.path.join(RES, f"e4_dev_{arm}.json")))["best"]
        cfg = dict(lr=b["lr"], steps=b["steps"], margin=b["margin"])
    t1 = time.time()
    h, ids, info = run_arm(arm, env, data, prompts, cfg["lr"], cfg["steps"], cfg["margin"])
    wall = time.time() - t1
    pidx = np.concatenate([np.full(e - s, i) for i, (s, e, _, _) in enumerate(prompts)])
    print(f"{arm} stream {a.stream}: cov@1/2/4 = {h.mean(0)} wall {wall:.0f}s cfg {cfg} info {info}", flush=True)
    if a.smoke:
        return
    np.savez(os.path.join(RES, f"e4_test_{arm}_{a.stream}.npz"), hits=h, pidx=pidx, ad_id=ids,
             dom=np.array([p[2] for p in prompts]), seg=np.array([p[3] for p in prompts]),
             length=np.array([p[1] - p[0] for p in prompts]))
    json.dump(dict(arm=arm, stream=a.stream, cfg=cfg, info=info, wall=wall, cov=h.mean(0).tolist()),
              open(os.path.join(RES, f"e4_test_{arm}_{a.stream}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
