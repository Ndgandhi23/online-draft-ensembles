"""E3: EAGLE-1 head trained on different teacher-layer views. See experiment3.md.

    python code/e3_views.py --arm V_final --seed 0
    python code/e3_views.py --verify
Arms: B0 (public head, no training), V_final, V24, V16, V8, V_fused.
Noise: upstream EAGLE-1 AddUniformNoise(std=0.2): (U(0,1)-0.5)*std*512/dim = U(-0.0125, 0.0125) on the input feature
(upstream source not available offline; rule recalled from memory), applied to every feature slot after scaling.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from moe import eagle_terms, P_W, V_W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, RES = os.path.join(HERE, "cache"), os.path.join(HERE, "results")
VIEWS = os.path.join(CACHE, "views")
H, NH, HD, I = 4096, 32, 128, 11008
NOISE = 0.2 * 512 / H / 2          # half-width of the uniform noise = 0.0125
TOK_PER_STEP, EPOCHS, LR = 8192, 2, 5e-5
ARM_LAYERS = {"B0": ["final"], "V_final": ["final"], "V24": ["24"], "V16": ["16"], "V8": ["8"],
              "V_fused": ["8", "16", "24", "final"]}
dev = "cuda"


# ------------------------------------------------------------------ data
class Split:
    def __init__(self, name):
        self.name = name
        self.meta = torch.load(os.path.join(VIEWS, f"{name}_meta.pt"))
        self.h = {}

    def layer(self, L):
        if L not in self.h:
            self.h[L] = torch.load(os.path.join(VIEWS, f"{self.name}_L{L}.pt"), mmap=True)
        return self.h[L]


_splits = {}
def split(name):
    if name not in _splits: _splits[name] = Split(name)
    return _splits[name]


def compute_rms(tr_items):
    p = os.path.join(RES, "e3_rms.json")
    if os.path.exists(p): return json.load(open(p))
    out = {}
    for L in ["8", "16", "24"]:
        s, n = 0.0, 0
        for name in ("train", "spider_train"):
            sp = split(name); m = sp.meta
            for i in [i for (nm, i) in tr_items if nm == name]:
                x = sp.layer(L)[int(m["off"][i]) + 1:int(m["off"][i]) + int(m["len"][i])].float()
                s += x.pow(2).sum().item(); n += x.numel()
        out[L] = (s / n) ** 0.5
    json.dump(out, open(p, "w")); return out


def make_batch(items, layers, scale):
    """items: list of (split name, seq idx). Returns dict with feats [B,T,H] per layer, nxt ids [B,T], tgt [B,T,H],
    mask [B,T] (response positions), valid [B,T]. T = max(len-1)."""
    T = max(int(split(n).meta["len"][i]) - 1 for n, i in items); B = len(items)
    feats = {L: torch.zeros(B, T, H, dtype=torch.float16) for L in layers}
    tgt = torch.zeros(B, T, H, dtype=torch.float16); nxt = torch.zeros(B, T, dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, (n, i) in enumerate(items):
        sp = split(n); m = sp.meta; o, l = int(m["off"][i]), int(m["len"][i])
        for L in layers: feats[L][b, :l - 1] = sp.layer(L)[o:o + l - 1]
        tgt[b, :l - 1] = sp.layer("final")[o + 1:o + l]
        nxt[b, :l - 1] = m["tok"][o + 1:o + l].long()
        mask[b, int(m["lo"][i]):int(m["hi"][i])] = True
    f = {L: feats[L].to(dev, non_blocking=True).float() / scale[L] for L in layers}
    return dict(feats=f, tgt=tgt.to(dev), nxt=nxt.to(dev), mask=mask.to(dev))


def plan_batches(items, seed, steps=None):
    g = np.random.default_rng(seed); out = []
    while True:
        perm = g.permutation(len(items)); cur, mx = [], 0
        for k in perm:
            n, i = items[k]; l = int(split(n).meta["len"][i]) - 1
            if cur and (len(cur) + 1) * max(mx, l) > TOK_PER_STEP:
                out.append(cur); cur, mx = [], 0
            cur.append(items[k]); mx = max(mx, l)
        if cur: out.append(cur)
        if steps is None and len(out) and (len(out) % 1 == 0): pass
        if steps is not None or True: break
    return out


def epoch_plans(items, seed, epochs):
    return [plan_batches(items, seed * 1000 + e) for e in range(epochs)]


# ------------------------------------------------------------------ model
def rope(x, pos):
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
    f = torch.outer(pos.float(), inv); emb = torch.cat([f, f], -1)
    cos, sin = emb.cos()[None, None].to(x.dtype), emb.sin()[None, None].to(x.dtype)
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Head(nn.Module):
    def __init__(self, sd, nslots=1):
        super().__init__()
        self.register_buffer("embed", sd["embed_tokens.weight"].float().clone())
        fw = sd["fc.weight"].float()                                  # [H, 2H] = (emb | feat)
        if nslots == 1: W = fw.clone()
        else:                                                         # emb | f8 f16 f24 final ; zeros on new slots
            W = torch.zeros(H, H * (1 + nslots)); W[:, :H] = fw[:, :H]; W[:, -H:] = fw[:, H:]
        self.fc = nn.Linear(W.shape[1], H); self.fc.weight.data.copy_(W); self.fc.bias.data.copy_(sd["fc.bias"].float())
        self.q, self.k, self.v, self.o = (nn.Linear(H, H, bias=False) for _ in range(4))
        for l, n in zip((self.q, self.k, self.v, self.o), "qkvo"): l.weight.data.copy_(sd[f"layers.0.self_attn.{n}_proj.weight"].float())
        self.gate, self.up, self.down = nn.Linear(H, I, bias=False), nn.Linear(H, I, bias=False), nn.Linear(I, H, bias=False)
        for l, n in zip((self.gate, self.up, self.down), ("gate", "up", "down")): l.weight.data.copy_(sd[f"layers.0.mlp.{n}_proj.weight"].float())
        self.norm_w = nn.Parameter(sd["layers.0.post_attention_layernorm.weight"].float().clone())

    def forward(self, nxt, feats, noise=False, return_mid=False):
        """feats: list of [B,T,H] in slot order. Returns predicted h_{j+1} [B,T,H]."""
        if noise: feats = [f + (torch.rand_like(f) - 0.5) * 2 * NOISE for f in feats]
        x = self.fc(torch.cat([F.embedding(nxt, self.embed)] + feats, -1))
        B, T, _ = x.shape
        sp = lambda t: t.view(B, T, NH, HD).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        q, k, v = rope(sp(self.q(x)), pos), rope(sp(self.k(x)), pos), sp(self.v(x))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, H))
        if return_mid: return x
        xf = x.float(); n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm_w
        n = n.to(x.dtype)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))


def build(arm, sd):
    m = Head(sd, nslots=len(ARM_LAYERS[arm])).to(dev)
    for p in m.parameters(): p.requires_grad_(True)
    return m


# ------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(model, items, layers, scale, lm_head, R=8, tokbudget=16384):
    """Top-R ids per response position, in meta order of the items. Returns dict(ids,label,ent,pid)."""
    model.eval(); ids, lab, ent, pid = [], [], [], []
    order = sorted(range(len(items)), key=lambda k: int(split(items[k][0]).meta["len"][items[k][1]]))
    res, resp = {}, {}
    k0 = 0
    while k0 < len(order):
        k1 = k0; mx = 0
        while k1 < len(order) and (k1 - k0 + 1) * max(mx, int(split(items[order[k1]][0]).meta["len"][items[order[k1]][1]])) <= tokbudget:
            mx = max(mx, int(split(items[order[k1]][0]).meta["len"][items[order[k1]][1]])); k1 += 1
        grp = order[k0:max(k1, k0 + 1)]; k0 = max(k1, k0 + 1)
        bt = make_batch([items[k] for k in grp], layers, scale)
        pred = model(bt["nxt"], [bt["feats"][L] for L in layers])
        for b, k in enumerate(grp):
            n, i = items[k]; m = split(n).meta; lo, hi = int(m["lo"][i]), int(m["hi"][i])
            if hi <= lo: res[k] = torch.zeros(0, 64, dtype=torch.int32); resp[k] = torch.zeros(0, 64, dtype=torch.half); continue
            pr = F.linear(pred[b, lo:hi], lm_head.float()).softmax(-1).topk(64, -1)
            res[k] = pr.indices.int().cpu(); resp[k] = pr.values.half().cpu()
    out_ids, label, en, pd = [], [], [], []
    for k, (n, i) in enumerate(items):
        m = split(n).meta; a, b = int(m["poff"][i]), int(m["poff"][i + 1])
        out_ids.append(res[k]); label.append(m["label"][a:b]); en.append(m["ent"][a:b]); pd.append(torch.full((b - a,), k, dtype=torch.int32))
    t64 = torch.cat(out_ids).numpy().astype(np.int32)
    return dict(ids=t64[:, :R], ids64=t64, p64=torch.cat([resp[k] for k in range(len(items))]).numpy(), label=torch.cat(label).numpy(),
                ent=torch.cat(en).numpy().astype(np.float32), pid=torch.cat(pd).numpy())


def cov(d):
    hit = d["ids"] == d["label"][:, None]
    return [float(hit[:, :N].any(1).mean()) for N in range(1, 9)]


def eval_sets():
    n = 1100
    return {"val_gsm": [("train", i) for i in range(n, 1200)], "val_spider": [("spider_train", i) for i in range(n, 1200)],
            "gsm_test": [("gsm_test", i) for i in range(300)], "spider": [("spider", i) for i in range(len(split("spider").meta["len"]))],
            "mbpp": [("mbpp", i) for i in range(len(split("mbpp").meta["len"]))]}


def load_sd():
    return torch.load(os.path.join(CACHE, "eagle_head", "pytorch_model.bin"), map_location="cpu")


# ------------------------------------------------------------------ verify
@torch.no_grad()
def verify():
    torch.backends.cuda.matmul.allow_tf32 = False
    sd = load_sd(); lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    model = build("V_final", sd).eval(); sc = {"final": 1.0}
    old = torch.load(os.path.join(CACHE, "gsm_test.pt")); sp = split("gsm_test")
    print("[verify] ffn_in reproduction on gsm_test (fp32 head vs fp16-front-end cache):")
    for i in [0, 7, 150]:
        bt = make_batch([("gsm_test", i)], ["final"], sc)
        mid = model(bt["nxt"], [bt["feats"]["final"]], return_mid=True)[0]
        lo, hi = int(sp.meta["lo"][i]), int(sp.meta["hi"][i])
        ref = old["ffn_in"][old["pid"] == i].float().to(dev)
        d = (mid[lo:hi] - ref).abs()
        print(f"  prompt {i}: n={hi - lo} max|diff|={d.max().item():.4f} mean|diff|={d.mean().item():.2e} ref mean|.|={ref.abs().mean().item():.3f} rel={d.mean().item() / ref.abs().mean().item():.2e}")
    d = evaluate(model, eval_sets()["gsm_test"], ["final"], sc, lm)
    print(f"[verify] B0 pipeline gsm_test coverage@1..8 = {[round(x, 4) for x in cov(d)]}  (old-cache B0@1 ~0.793)")
    # fused init function-preserving
    fm = build("V_fused", sd).eval(); scf = {"8": 1.0, "16": 1.0, "24": 1.0, "final": 1.0}
    bt = make_batch([("gsm_test", 3), ("gsm_test", 4)], ARM_LAYERS["V_fused"], scf)
    a = model(bt["nxt"], [bt["feats"]["final"]]); b = fm(bt["nxt"], [bt["feats"][L] for L in ARM_LAYERS["V_fused"]])
    print(f"[verify] V_fused init vs V_final: max|diff|={(a - b).abs().max().item():.3e} (output scale {a.abs().mean().item():.3f})")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="V_final"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true"); ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    if a.verify: return verify()
    torch.backends.cuda.matmul.allow_tf32 = False
    arm, seed = a.arm, a.seed; layers = ARM_LAYERS[arm]; tag = f"e3_{arm}_s{seed}"
    torch.manual_seed(seed)
    sd = load_sd(); lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    tr = [("train", i) for i in range(1100)] + [("spider_train", i) for i in range(1100)]
    rms = compute_rms(tr); scale = {"final": 1.0, **rms}; print("rms", rms, flush=True)
    model = build(arm, sd); t0 = time.time(); log = []
    ref_steps = sum(len(p) for p in epoch_plans(tr, 0, EPOCHS))
    if arm != "B0":
        plans = [b for p in epoch_plans(tr, seed, EPOCHS) for b in p]
        plans = (plans + plans)[:ref_steps]; total = len(plans)
        if a.max_steps: total = min(total, a.max_steps)
        print(f"steps={total} (seed-0 reference {ref_steps})", flush=True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
        warm = max(1, int(0.03 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1.0) * max(0.1, 1 - s / total))
        for step in range(total):
            model.train(); bt = make_batch(plans[step], layers, scale); mk = bt["mask"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(bt["nxt"], [bt["feats"][L] for L in layers], noise=True)[mk]
                tgt = bt["tgt"][mk]
                with torch.no_grad(): tprob = F.linear(tgt, lm).float().softmax(-1)
                feat, soft, _ = eagle_terms(pred[:, None], tgt, tprob, lm, torch.zeros(len(tgt), dtype=torch.long, device=dev))
            loss = (V_W * feat + P_W * soft).mean()
            if not torch.isfinite(loss): raise SystemExit(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 0.5)
            if not torch.isfinite(gn): raise SystemExit(f"non-finite grad at step {step}")
            opt.step(); sched.step()
            if (step + 1) % 10 == 0 or step + 1 == total:
                r = dict(step=step + 1, loss=loss.item(), feat=feat.item(), soft=soft.item(), n=int(mk.sum()), t=round(time.time() - t0)); log.append(r); print(r, flush=True)
    train_time = time.time() - t0
    out = dict(arm=arm, seed=seed, steps=0 if arm == "B0" else total, train_time=train_time, rms=rms,
               params=sum(p.numel() for p in model.parameters()), log=log, cov={})
    for name, items in eval_sets().items():
        d = evaluate(model, items, layers, scale, lm); out["cov"][name] = cov(d)
        np.savez_compressed(os.path.join(RES, f"{tag}_{name}.npz"), **d)
        print(name, [round(x, 4) for x in out["cov"][name]], flush=True)
    out["wall"] = time.time() - t0
    json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"))
    print(f"done wall={out['wall']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
