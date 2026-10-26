"""E11: LoRA bank on the full EAGLE-1 head (fc, q/k/v/o, gate/up/down). See experiment11.md.

    python code/e11_lora.py --unit-check

API
    head = load_trunk("T1k12")                  # frozen e3.Head, T1-12k trunk (sim.build_head)
    lh = LoraHead(head, r=64, K=0, seed=0)      # wraps the 8 linears in-place with LoraLinear; K experts created up front
    k = lh.add_expert(src=None)                 # new expert (A~N(0,1/in), B=0 -> equals trunk); src=j copies expert j's A,B
    lh.set_active(k)                            # -1 = base trunk, no LoRA.  Training/eval forwards use head(...) as usual
    with lh.use(k): out = head(nxt, [feats])    # scoped active expert
    lh.merge(k); ...simulator...; lh.unmerge()  # merged weight = W0 + scale*B@A held beside the (untouched) base weight
    lh.params(k) / lh.get_state(k) / lh.load_state(k, sd) / lh.n_lora_params()
    grouped_forward(lh, fn, bt, ids)            # per-sequence expert ids: groups rows by expert, runs fn(head, sub_bt), restores order

Merge never mutates the base weight (the merged tensor is a separate buffer used by LoraLinear.forward), so unmerge is bit-exact.
LoRA scale is alpha/r with alpha = r by default (scale 1), so rank-widening does not change the output scale.
"""
import contextlib, math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3
import e6_sim as sim

dev = "cuda"
NAMES = ["fc", "q", "k", "v", "o", "gate", "up", "down"]


class _Ctl:
    active = -1


class LoraLinear(nn.Module):
    def __init__(self, base, ctl, r, alpha=None):
        super().__init__()
        self.base, self.ctl, self.r = base, ctl, r
        self.scale = (alpha if alpha is not None else r) / r
        self.A, self.B = nn.ParameterList(), nn.ParameterList()
        self.merged = None

    def add(self, src=None, gen=None):
        i_, o_ = self.base.in_features, self.base.out_features; d = self.base.weight.device
        if src is None:
            A = torch.randn(self.r, i_, generator=gen) / math.sqrt(i_); B = torch.zeros(o_, self.r)
        else:
            A, B = self.A[src].detach().cpu().clone(), self.B[src].detach().cpu().clone()
        self.A.append(nn.Parameter(A.to(d))); self.B.append(nn.Parameter(B.to(d)))

    def forward(self, x):
        if self.merged is not None: return F.linear(x, self.merged, self.base.bias)
        y = self.base(x); k = self.ctl.active
        if k >= 0: y = y + self.scale * F.linear(F.linear(x, self.A[k]), self.B[k])
        return y


class LoraHead:
    def __init__(self, head, r=64, K=0, seed=0, alpha=None):
        self.head, self.r, self.ctl = head, r, _Ctl()
        self.gen = torch.Generator().manual_seed(seed)
        self.lins = {}
        for n in NAMES:
            l = LoraLinear(getattr(head, n), self.ctl, r, alpha); setattr(head, n, l); self.lins[n] = l
        for p in head.parameters():
            p.requires_grad_(False)
        self.n = 0
        for _ in range(K): self.add_expert()
        self.merged_k = None

    def add_expert(self, src=None):
        for l in self.lins.values(): l.add(src, self.gen)
        for p in self.params(self.n): p.requires_grad_(True)
        self.n += 1; return self.n - 1

    def params(self, k): return [p for n in NAMES for p in (self.lins[n].A[k], self.lins[n].B[k])]
    def n_lora_params(self): return sum(p.numel() for p in self.params(0)) if self.n else sum(
        self.r * (l.base.in_features + l.base.out_features) for l in self.lins.values())
    def n_base_params(self): return sum(l.base.weight.numel() for l in self.lins.values())

    def set_active(self, k): self.ctl.active = int(k)

    @contextlib.contextmanager
    def use(self, k):
        old = self.ctl.active; self.ctl.active = int(k)
        try: yield
        finally: self.ctl.active = old

    @torch.no_grad()
    def merge(self, k):
        """Merge expert k (k=-1 -> just the plain trunk). Replaces any previously merged expert."""
        self.unmerge()
        if k < 0: return
        for l in self.lins.values(): l.merged = l.base.weight + l.scale * (l.B[k] @ l.A[k])
        self.merged_k = k

    def unmerge(self):
        for l in self.lins.values(): l.merged = None
        self.merged_k = None

    def get_state(self, k):
        return {f"{n}.{ab}": getattr(self.lins[n], ab)[k].detach().cpu().clone() for n in NAMES for ab in "AB"}

    @torch.no_grad()
    def load_state(self, k, sd):
        for n in NAMES:
            for ab in "AB": getattr(self.lins[n], ab)[k].copy_(sd[f"{n}.{ab}"])


def load_trunk(name="T1k12"):
    return sim.build_head(name)


def grouped_forward(lh, fn, bt, ids):
    """bt: batch dict (feats {L:[B,T,H]}, nxt [B,T], tgt, mask); ids: per-sequence expert ids (len B).
    fn(head, sub_bt) -> Tensor [b,T,...] or list of such. Rows are independent in the head, so grouping is exact."""
    ids = torch.as_tensor(ids); res = None
    for k in ids.unique().tolist():
        rows = (ids == k).nonzero().flatten().to(bt["nxt"].device)
        sub = dict(feats={L: v[rows] for L, v in bt["feats"].items()}, nxt=bt["nxt"][rows], tgt=bt["tgt"][rows], mask=bt["mask"][rows])
        with lh.use(k): out = fn(lh.head, sub)
        outs = out if isinstance(out, (list, tuple)) else [out]
        if res is None: res = [torch.zeros(len(ids), *o.shape[1:], dtype=o.dtype, device=o.device) for o in outs]
        for r_, o in zip(res, outs): r_[rows] = o
    return res if isinstance(out, (list, tuple)) else res[0]


@torch.no_grad()
def unit_check():
    torch.backends.cuda.matmul.allow_tf32 = False
    import e7_train as e7
    ok = True
    head = load_trunk(); ref = {k: v.clone() for k, v in head.state_dict().items()}
    meta = e3.split("gsm_test").meta; ex = [i for i in range(len(meta["len"])) if bool(meta["exact"][i])][:6]
    items = [("gsm_test", i) for i in ex]; bt = e3.make_batch(items, ["final"], e7.SC)
    base = [o.clone() for o in e7.unroll(head, bt, 3, noise=False)]
    lh = LoraHead(head, r=16, K=3, seed=0)
    # (1) B = 0 -> every expert equals trunk exactly (unrolled U=3 outputs, fp32)
    for k in range(3):
        with lh.use(k): o = e7.unroll(head, bt, 3, noise=False)
        d = max((a - b).abs().max().item() for a, b in zip(o, base)); print(f"[unit] B=0 expert {k}: max|out - trunk| = {d:.3e}"); ok &= d == 0.0
    with lh.use(-1): o = e7.unroll(head, bt, 3, noise=False)
    d = max((a - b).abs().max().item() for a, b in zip(o, base)); print(f"[unit] expert -1 (no LoRA): max|d|={d:.3e}"); ok &= d == 0.0
    # distinct random B for each expert -> experts differ, merged == unmerged, unmerge restores base bit-exactly
    g = torch.Generator().manual_seed(1)
    for k in range(3):
        for l in lh.lins.values(): l.B[k].copy_(torch.randn(l.B[k].shape, generator=g).to(dev) * 0.02)
    outs = []
    for k in range(3):
        with lh.use(k): outs.append([o.clone() for o in e7.unroll(head, bt, 3, noise=False)])
    dd = (outs[0][0] - outs[1][0]).abs().max().item(); print(f"[unit] random B: expert0 vs expert1 output differ by {dd:.3e} (should be > 0)"); ok &= dd > 1e-4
    rel = 0.0
    for k in range(3):
        lh.merge(k); lh.set_active(-1)                                # merged path ignores 'active'
        o = e7.unroll(head, bt, 3, noise=False); lh.unmerge()
        r_ = max(((a - b).abs().max() / b.abs().max()).item() for a, b in zip(o, outs[k])); rel = max(rel, r_)
    print(f"[unit] merged vs unmerged-LoRA forward: max rel diff = {rel:.3e}"); ok &= rel < 1e-4
    same = all(torch.equal(head.state_dict()[k], v) for k, v in ref.items() if not (".A." in k or ".B." in k) and k in head.state_dict())
    base_keys = {k: v for k, v in head.state_dict().items() if ".base." in k}
    same = all(torch.equal(v, ref[k.replace(".base", "")]) for k, v in base_keys.items())
    after = [o.clone() for o in e7.unroll(head, bt, 3, noise=False)] if False else None
    with lh.use(-1): o = e7.unroll(head, bt, 3, noise=False)
    d = max((a - b).abs().max().item() for a, b in zip(o, base))
    print(f"[unit] after merge/unmerge cycles: base weights bit-identical={same}; trunk output max|d|={d:.3e}"); ok &= same and d == 0.0 and all(l.merged is None for l in lh.lins.values())
    # grouped per-sequence expert ids
    ids = [0, 1, 2, -1, 1, 0]
    got = grouped_forward(lh, lambda h, b: e7.unroll(h, b, 1, noise=False)[0], bt, ids)
    exp = torch.stack([(base[0] if k < 0 else outs[k][0])[r] for r, k in enumerate(ids)])
    d = ((got - exp).abs().max() / exp.abs().max()).item(); print(f"[unit] grouped_forward vs per-expert forward: max rel diff={d:.3e} (fp32 reduction order under different batch shapes)"); ok &= d < 1e-5
    # spawn-copy
    k3 = lh.add_expert(src=1)
    with lh.use(k3): o = e7.unroll(head, bt, 3, noise=False)
    d = max((a - b).abs().max().item() for a, b in zip(o, outs[1])); print(f"[unit] add_expert(src=1) copies expert 1: max|d|={d:.3e}"); ok &= d == 0.0
    print(f"[unit] LoRA r=16 params/expert = {lh.n_lora_params()/1e6:.2f}M; base params = {lh.n_base_params()/1e6:.1f}M")
    print("[unit-check]", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--unit-check", action="store_true"); a = ap.parse_args()
    if a.unit_check: sys.exit(0 if unit_check() else 1)
