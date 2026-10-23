"""MoE-fied EAGLE FFN: experts, routing modes (R1 / R4), losses (T1 / T3), coverage metrics.

All of this works on cached FFN inputs (see 01_cache.py), so no attention or teacher is needed.

Efficiency note: neurons are permuted so expert e is the contiguous block [e*S, (e+1)*S). The
neuron activation a = SiLU(W_gate n) * (W_up n) is computed once and each pass just masks
groups before W_down. That equals running only the selected experts; it is not the deployment
cost (a real implementation would skip the unselected experts).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

E, I, H = 16, 11008, 4096
S = I // E  # 688
P_W, V_W = 0.1, 1.0  # upstream EAGLE-1 loss weights


def rms(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w


# ---------------------------------------------------------------- MoEfication

def balanced_kmeans(feat, k, iters=20, seed=0):
    """feat: [N, D] row-normalized. Returns assignment [N] with exactly N/k per cluster."""
    N = feat.shape[0]
    cap = N // k
    g = torch.Generator(device=feat.device).manual_seed(seed)
    cent = feat[torch.randperm(N, generator=g, device=feat.device)[:k]].clone()
    for _ in range(iters):
        sim = feat @ cent.T
        assign = torch.full((N,), -1, device=feat.device, dtype=torch.long)
        cnt = torch.zeros(k, device=feat.device, dtype=torch.long)
        while (assign < 0).any():
            un = (assign < 0).nonzero().squeeze(1)
            s = sim[un].clone()
            s[:, cnt >= cap] = -float("inf")
            bs, best = s.max(1)
            for e in range(k):
                room = cap - cnt[e].item()
                if room <= 0:
                    continue
                c = (best == e).nonzero().squeeze(1)
                if len(c) == 0:
                    continue
                take = c[bs[c].argsort(descending=True)[:room]]
                assign[un[take]] = e
                cnt[e] += len(take)
        cent = torch.stack([feat[assign == e].mean(0) for e in range(k)])
        cent = F.normalize(cent, dim=-1)
    return assign


def moefy(gate, up, norm_w, xs):
    """Cluster neurons by co-activation over positions xs [N, H]. Returns perm [I] (neuron order
    grouped by cluster) and a stats dict."""
    n = rms(xs.float(), norm_w)
    a = F.silu(n @ gate.float().T) * (n @ up.float().T)               # [N, I]
    A = a.abs()
    A = A / A.mean(1, keepdim=True)                                   # equalize positions
    feat = F.normalize(A.T, dim=-1)                                   # [I, N]
    assign = balanced_kmeans(feat, E)
    perm = torch.cat([(assign == e).nonzero().squeeze(1) for e in range(E)])
    g = a[:, perm].pow(2).view(-1, E, S).sum(-1)                      # [N, E] energy per expert
    share = g.topk(4, -1).values.sum(-1) / g.sum(-1)
    return perm, dict(oracle_top4_energy_share=share.mean().item(), random_share=4 / E)


# ---------------------------------------------------------------- model

class MoEFFN(nn.Module):
    """Post-attention-norm SwiGLU FFN with residual, split into E experts."""

    def __init__(self, norm_w, gate, up, down, perm=None, topk=4):
        super().__init__()
        if perm is not None:
            gate, up, down = gate[perm], up[perm], down[:, perm]
        self.register_buffer("norm_w", norm_w.float().clone())
        self.gate = nn.Parameter(gate.float().clone())
        self.up = nn.Parameter(up.float().clone())
        self.down = nn.Parameter(down.float().clone())
        self.topk = topk
        self.router = nn.Linear(H, E)
        self.lam = nn.Linear(H, 1)
        nn.init.normal_(self.router.weight, std=0.02); nn.init.zeros_(self.router.bias)
        nn.init.normal_(self.lam.weight, std=0.001); nn.init.constant_(self.lam.bias, 2.0)

    def acts(self, x):
        n = rms(x, self.norm_w)
        return n, F.silu(F.linear(n, self.gate)) * F.linear(n, self.up)

    def route(self, n, mode, K, a=None):
        r = self.router(n).float()
        lam = F.softplus(self.lam(n).float())                         # [B, 1]
        used = torch.zeros_like(r, dtype=torch.bool)
        u = torch.zeros_like(r)
        masks, hards = [], []
        for _ in range(K):
            if mode == "R1":      # hard exclusion of experts used by earlier passes
                z = r.masked_fill(used, -1e9)
            elif mode == "R4":    # learned, input-dependent soft penalty on earlier passes' mass
                z = r - lam * u
            elif mode == "rand":  # random disjoint routes: noise floor, carries no router information
                z = torch.rand_like(r).masked_fill(used, -1e9)
            elif mode == "oracle":  # diagnostic: top-k by true activation energy (K=1)
                z = a.float().pow(2).view(-1, E, S).sum(-1)
            else:                 # R0: plain top-k
                z = r
            idx = z.topk(self.topk, -1).indices
            hard = torch.zeros_like(z).scatter_(1, idx, 1.0)
            p = self.topk * F.softmax(z, -1)
            m = hard + p - p.detach()                                 # straight-through top-k
            masks.append(m); hards.append(hard)
            used = used | hard.bool()
            u = u + m
        return masks, dict(hard=hards, lam=lam, probs=F.softmax(r, -1))

    def forward(self, x, mode="R0", K=1):
        """x: [B, H] residual entering the FFN. Returns pass outputs [B, K, H] and routing info."""
        n, a = self.acts(x)
        if mode == "all":
            masks, info = [torch.ones(x.shape[0], E, device=x.device)], {}
        else:
            masks, info = self.route(n, mode, K, a)
        outs = [x + F.linear(a * m.repeat_interleave(S, 1).to(a.dtype), self.down) for m in masks]
        return torch.stack(outs, 1), info


# ---------------------------------------------------------------- losses

def eagle_terms(pred, tgt, tprob, lm_head, label):
    """pred [B,K,H]; tgt [B,H]; tprob [B,V] teacher distribution at tgt. Returns per-pass feature
    loss [K], soft CE [K], and hard CE to the teacher's greedy token [B,K]."""
    feat = F.smooth_l1_loss(pred.float(), tgt[:, None].float().expand_as(pred), reduction="none").mean((0, 2))
    logp = F.linear(pred, lm_head).float().log_softmax(-1)            # [B,K,V]
    soft = -(tprob[:, None] * logp).sum(-1).mean(0)
    hard = -logp.gather(-1, label[:, None, None].expand(-1, pred.shape[1], 1)).squeeze(-1)
    return feat, soft, hard


def wta(hard, eps=0.1):
    """Winner-take-all over passes: best pass gets 1-eps of the CE, the rest share eps."""
    K = hard.shape[1]
    best = hard.argmin(1)
    onehot = F.one_hot(best, K).bool()
    return ((1 - eps) * hard[onehot] + eps / (K - 1) * hard.masked_fill(onehot, 0).sum(1)).mean()


def load_balance(info):
    f = info["hard"][0].mean(0) / 4.0
    return E * (f * info["probs"].mean(0)).sum()


# ---------------------------------------------------------------- evaluation

def pooled_cover(topk_ids, label, Ns=(1, 2, 3, 4, 5, 6, 7, 8)):
    """topk_ids [n, K, R] (rank order). Round-robin over passes by rank, dedupe, first N unique.
    Returns {N: bool [n]} hit vectors."""
    n, K, R = topk_ids.shape
    cand = topk_ids.permute(0, 2, 1).reshape(n, R * K)                # rank-major, pass-minor
    eq = cand[:, :, None] == cand[:, None, :]
    dup = (eq & torch.tril(torch.ones(R * K, R * K, device=cand.device, dtype=torch.bool), -1)).any(-1)
    order = (~dup).cumsum(1)
    out = {}
    for N in Ns:
        keep = (~dup) & (order <= N)
        out[N] = ((cand == label[:, None]) & keep).any(1)
    return out


@torch.no_grad()
def evaluate(model, data, lm_head, mode, K, bs=1024, R=8):
    """data: dict from 01_cache. Returns (summary dict, per-position hit arrays for every method and N=1..8, plus ent and entq)."""
    model.eval()
    Nn = data["label"].shape[0]
    tops, avg_tops, lam_all, ranks = [], [], [], []
    hards_all = []
    for s in range(0, Nn, bs):
        x = data["ffn_in"][s:s + bs].cuda().float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, info = model(x, mode, K)
            logits = F.linear(out, lm_head).float()                   # [B,K,V]
        tops.append(logits.topk(R, -1).indices)
        lab = data["label"][s:s + bs].cuda().long()
        ranks.append((logits[:, 0] > logits[:, 0].gather(-1, lab[:, None])).sum(-1))
        avg_tops.append(logits.softmax(-1).mean(1).topk(R, -1).indices)
        if info:
            lam_all.append(info["lam"].squeeze(-1))
            hards_all.append(torch.stack(info["hard"], 1).bool())     # [B,K,E]
    top = torch.cat(tops)                                             # [n,K,R]
    avg = torch.cat(avg_tops)                                         # [n,R]
    label = data["label"].cuda().long()
    ent = data["ent"].cuda().float()
    Ns = (1, 2, 3, 4, 5, 6, 7, 8)
    res, hits = {}, {}
    single = {N: (top[:, 0, :N] == label[:, None]).any(1) for N in Ns}
    res["single"] = {N: single[N].float().mean().item() for N in Ns}
    hits.update({f"single_{N}": single[N] for N in Ns})
    if K > 1:
        pooled = pooled_cover(top[:, :, :R], label, Ns)
        res["pooled"] = {N: pooled[N].float().mean().item() for N in Ns}
        hits.update({f"pooled_{N}": pooled[N] for N in Ns})
        avgc = {N: (avg[:, :N] == label[:, None]).any(1) for N in Ns}
        res["avg_b3"] = {N: avgc[N].float().mean().item() for N in Ns}
        hits.update({f"avg_{N}": avgc[N] for N in Ns})
        t1 = top[:, :, 0]
        res["per_pass_top1"] = (t1 == label[:, None]).float().mean(0).tolist()
        t4 = (top[:, :, :4] == label[:, None, None]).any(-1)          # [n,K]
        res["unique_hits"] = (t4[:, 1:].any(1) & ~t4[:, 0]).float().mean().item()
        wrong = (t1 != label[:, None]).any(1)
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        dis = torch.stack([(t1[:, i] != t1[:, j]) for i, j in pairs], 1).float().mean(1)
        res["disagree_somewrong"] = dis[wrong].mean().item() if wrong.any() else 0.0
        res["top1_disagree_all"] = dis.mean().item()
        if hards_all:
            h = torch.cat(hards_all).float()
            res["expert_overlap_12"] = (h[:, 0] * h[:, 1]).sum(-1).mean().item()
        res["lam_mean"] = torch.cat(lam_all).mean().item() if lam_all else None
        if lam_all:
            lam = torch.cat(lam_all)
            res["lam_by_ent_quartile"] = quartile_means(lam, ent)
    q = quartile_ids(ent)
    res["cover_by_ent_quartile"] = {
        m: {N: [hits[f"{k}_{N}"][q == i].float().mean().item() for i in range(4)] for N in Ns}
        for m, k in (("single", "single"), ("pooled", "pooled"), ("avg_b3", "avg")) if f"{k}_1" in hits}
    hits["ent"], hits["entq"] = ent, q
    # where the single (pass-1) top-4 misses: how far down is the teacher token?
    rank = torch.cat(ranks)
    miss = ~single[4]
    res["miss_frac_top4"] = miss.float().mean().item()
    res["miss_rank_gt50_frac"] = (rank[miss] > 50).float().mean().item() if miss.any() else 0.0
    return res, {k: v.cpu().numpy() for k, v in hits.items()}


def quartile_ids(ent):
    cuts = torch.quantile(ent, torch.tensor([0.25, 0.5, 0.75], device=ent.device))
    return torch.bucketize(ent, cuts)


def quartile_means(v, ent):
    q = quartile_ids(ent)
    return [v[q == i].mean().item() for i in range(4)]
