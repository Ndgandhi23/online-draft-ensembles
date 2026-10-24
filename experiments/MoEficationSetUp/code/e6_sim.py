"""E6 simulator: exact greedy chain / EAGLE-1 static-tree drafting on cached teacher sequences. See experiment6.md.

  python code/e6_sim.py --draft B0 --sets mtbench,humaneval ...        -> results/e6_<draft>_<set>.npz
  python code/e6_sim.py --draft MIX_B0_SP4 --sets ...                   -> mixed tree (two drafts), results/e6_MIX_B0_SP4_<set>.npz
  python code/e6_sim.py --exact-check                                   -> naive vs batched equivalence
Teacher token at depth d from start j: tok[off+j+1+d]. Starts: lo<=j<=L-8 (so depth 6 is always verifiable).
Tree = Medusa/EAGLE-1 mc_sim_7b_63 (25 non-root nodes, depth<=5), fetched from SafeAILab/EAGLE choices.py.
"""
import argparse, os, sys, time, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3
from e3_views import H, NH, HD

CACHE, RES, VIEWS = e3.CACHE, e3.RES, e3.VIEWS
D = 6; TK = 8
CHOICES = [[0],[1],[2],[3],[0,0],[0,1],[0,2],[1,0],[1,1],[2,0],[2,1],[3,0],[0,0,0],[0,0,1],[0,0,2],[0,1,0],[0,1,1],[0,2,0],
           [0,2,1],[1,0,0],[0,0,0,0],[0,0,0,1],[0,0,0,2],[0,0,0,0,0],[0,0,0,0,1]]
CKPT = {"B0": None, "D1b": "e5r_D1b_lr1e-05.pt", "SP4": "e5r_K4_SP4.pt", "SP1": "e5r_K4_SP1.pt"}
dev = "cuda"


E7_NAMES = {"T1": "e7_T1.pt", "T1s": "e7_T1s.pt", "MCLA": "e7_MCLA.pt", "MCLB": "e7_MCLB.pt",
            "T1k12": "e9_T1_12k.pt", "T1sk12": "e9_T1s_12k.pt", "MCLAk12": "e9_MCLA_12k.pt", "MCLBk12": "e9_MCLB_12k.pt",
            "T1long": "e10_T1long.pt", "missA1": "e10_missA1.pt", "missA3": "e10_missA3.pt", "focalG1": "e10_focalG1.pt", "focalG2": "e10_focalG2.pt"}   # E10   # E9   # E7: full-head checkpoints (all params except embed)


def build_head(name):
    if "." in name:                                   # E8: expert view of a one-trunk LoRA head, e.g. "K2.1"
        import e8_train; return e8_train.build_expert(name)
    m = e3.Head(e3.load_sd(), 1).to(dev).eval()
    if name in E7_NAMES:
        r = m.load_state_dict(torch.load(os.path.join(CACHE, "ckpt", E7_NAMES[name])), strict=False)
        assert r.unexpected_keys == [] and r.missing_keys == ["embed"], r
    elif CKPT[name]:
        sd = torch.load(os.path.join(CACHE, "ckpt", CKPT[name]))
        for k, mod in (("gate", m.gate), ("up", m.up), ("down", m.down)): mod.weight.data.copy_(sd[k].float())
        m.norm_w.data.copy_(sd["norm_w"].float())
    for p in m.parameters(): p.requires_grad_(False)
    return m


def rope_p(x, pos):
    """x [S,nh,hd], pos [S] -> rope per row (same math as e3.rope)."""
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
    f = torch.outer(pos.float(), inv); emb = torch.cat([f, f], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def ffn(m, x):
    xf = x.float(); n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * m.norm_w
    return x + m.down(F.silu(m.gate(n)) * m.up(n))


@torch.no_grad()
def prefix(m, fin, nxt):
    """Teacher-forced pass. fin [T,H] (final[0:T]), nxt [T] (tok[1:T+1]). Returns roped K,V [nh,T,hd] and out [T,H]."""
    x = m.fc(torch.cat([F.embedding(nxt, m.embed), fin], -1))
    T = x.shape[0]; sp = lambda t: t.view(T, NH, HD).transpose(0, 1)
    pos = torch.arange(T, device=dev)
    q, k, v = m.q(x), m.k(x), m.v(x)
    q = rope_p(q.view(T, NH, HD), pos).transpose(0, 1); k = rope_p(k.view(T, NH, HD), pos).transpose(0, 1); v = sp(v)
    a = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
    x = x + m.o(a.transpose(0, 1).reshape(T, H))
    return k, v, ffn(m, x)


@torch.no_grad()
def step(m, Kp, Vp, js, hh, tok, pos, dk, dv):
    """One drafting step for S starts. hh [S,H] input feature, tok [S] input token, pos [S] abs position.
    dk/dv: lists of ancestor draft keys/values [S,nh,hd]. Returns out [S,H], k, v [S,nh,hd]."""
    S = hh.shape[0]
    x = m.fc(torch.cat([F.embedding(tok, m.embed), hh], -1))
    q = rope_p(m.q(x).view(S, NH, HD), pos); k = rope_p(m.k(x).view(S, NH, HD), pos); v = m.v(x).view(S, NH, HD)
    Lp = Kp.shape[1]
    sc_pre = torch.einsum("snd,nld->snl", q, Kp)
    sc_pre = sc_pre.masked_fill(torch.arange(Lp, device=dev)[None, None] > js[:, None, None], float("-inf"))
    ks = torch.stack(dk + [k], 2); vs = torch.stack(dv + [v], 2)               # [S,nh,m,hd]
    sc_d = torch.einsum("snd,snmd->snm", q, ks)
    p = (torch.cat([sc_pre, sc_d], -1) / HD ** 0.5).softmax(-1)
    o = torch.einsum("snl,nld->snd", p[..., :Lp], Vp) + torch.einsum("snm,snmd->snd", p[..., Lp:], vs)
    x = x + m.o(o.reshape(S, H))
    return ffn(m, x), k, v


def topk_ids(lm, hh):
    return F.linear(hh, lm).topk(TK, -1).indices


def merge(lists, nc):
    """lists: per-draft [S,TK] ranked ids. Alternate across drafts, dedup, take nc unique. Returns [S,nc]."""
    if len(lists) == 1: return lists[0][:, :nc]
    cand = torch.stack(lists, 2).reshape(lists[0].shape[0], -1)                 # A0 B0 A1 B1 ...
    S, C = cand.shape
    eq = cand[:, :, None] == cand[:, None, :]
    dup = (eq & torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev), -1)[None]).any(-1)
    key = dup.long() * C + torch.arange(C, device=dev)[None]
    sel = key.argsort(-1)[:, :nc]
    return cand.gather(1, sel)


class Tree:
    def __init__(self, choices):
        self.paths = [tuple(c) for c in choices]
        self.idx = {p: i for i, p in enumerate(self.paths)}
        self.children = {(): [p for p in self.paths if len(p) == 1]}
        for p in self.paths: self.children[p] = [c for c in self.paths if len(c) == len(p) + 1 and c[:-1] == p]
        for p, cs in self.children.items(): assert sorted(c[-1] for c in cs) == list(range(len(cs)))


TREE = Tree(CHOICES)


@torch.no_grad()
def run_seq(models, lm, pref, js, teach, tree=TREE, want_chain=None, g=1):
    """models: list of heads (1 = plain tree, 2 = mixed). pref: per-model (Kp,Vp,out_all). js [S] start positions.
    teach [S,D] teacher tokens at depths 1..D. Returns tau_tree [S] (and chain info for models[0] if want_chain)."""
    S = len(js); n = len(models)
    root_h = [p[2][js] for p in pref]
    root_top = [topk_ids(lm, h) for h in root_h]
    tau = torch.ones(S, dtype=torch.long, device=dev)
    # node state: path -> dict(toks [S], h[list per model], k[list], v[list], top[list], ok [S] bool path matched)
    st = {(): dict(h=root_h, top=root_top, k=[], v=[], ok=torch.ones(S, dtype=torch.bool, device=dev))}
    def expand(path):
        node = st[path]; cs = tree.children[path]
        if not cs: return
        # E8 depth gate: children at depth < g come from models[0] only (g=1: E7 naive MIX, unchanged)
        merged = merge(node["top"] if len(path) + 1 >= g else node["top"][:1], len(cs))
        for c in cs:
            tok = merged[:, c[-1]]; d = len(c)
            ok = node["ok"] & (tok == teach[:, d - 1])
            tau.copy_(torch.where(ok, torch.maximum(tau, torch.full_like(tau, d + 1)), tau))
            if tree.children[c]:
                hs, ks, vs, tops = [], [], [], []
                for mi, m in enumerate(models):
                    dk = [x for x in node["k"][mi]]; dv = [x for x in node["v"][mi]]
                    out, k, v = step(m, pref[mi][0], pref[mi][1], js, node["h"][mi], tok, js + d, dk, dv)
                    hs.append(out); ks.append(dk + [k]); vs.append(dv + [v]); tops.append(topk_ids(lm, out))
                st[c] = dict(h=hs, k=ks, v=vs, top=tops, ok=ok)
                expand(c)
    # note: children of root use root_h (position j output); node k/v lists are per-model lists of ancestor keys
    st[()]["k"] = [[] for _ in range(n)]; st[()]["v"] = [[] for _ in range(n)]
    expand(())
    return tau - 0


def partner_levels(g, tree=TREE):
    """E8: exact count of sequential forward levels the partner (models[1]) needs in a depth-gated tree.
    Partner forward at internal node c is needed iff its children's partner tops are used (len(c)+1 >= g) or some child
    needs a partner state (its own feature chain). Root forward (prefix pass on the new tokens) counts as one level.
    Returns (levels, node_forwards_per_cycle, {depth: n_nodes})."""
    need = {}
    def f(p):
        r = False
        for c in tree.children[p]:
            if f(c): r = True
        need[p] = bool(tree.children[p]) and (len(p) + 1 >= g or r)
        return need[p]
    f(())
    depths = sorted({len(p) for p, v in need.items() if v and len(p) >= 1})
    root = need[()]
    return int(root) + len(depths), sum(1 for p, v in need.items() if v and len(p) >= 1) + int(root), {d: sum(1 for p, v in need.items() if v and len(p) == d) for d in depths}


@torch.no_grad()
def run_chain(m, lm, pref, js, teach):
    """Chain drafting depth D. Returns top-TK ids per depth [S,D,TK], acceptance [S,D] (cumulative leading)."""
    S = len(js); Kp, Vp, out_all = pref
    hh = out_all[js]; tops = []; dk, dv = [], []
    ids = topk_ids(lm, hh); tops.append(ids)
    for k in range(2, D + 1):
        out, kk, vv = step(m, Kp, Vp, js, hh, ids[:, 0], js + k - 1, dk, dv)
        dk.append(kk); dv.append(vv); hh = out; ids = topk_ids(lm, hh); tops.append(ids)
    return torch.stack(tops, 1)


def load_set(name):
    meta = torch.load(os.path.join(VIEWS, f"{name}_meta.pt"))
    fin = torch.load(os.path.join(VIEWS, f"{name}_Lfinal.pt"), mmap=True)
    return meta, fin


def seq_data(meta, fin, i, stride=1):
    o, L = int(meta["off"][i]), int(meta["len"][i]); lo = int(meta["lo"][i])
    f = fin[o:o + L].to(dev).float(); tk = meta["tok"][o:o + L].long().to(dev)
    if L - 7 <= lo: return None
    js = torch.arange(lo, L - 7, stride, device=dev)
    if len(js) == 0: return None
    teach = tk[js[:, None] + 1 + torch.arange(1, D + 1, device=dev)[None]]     # [S,D]
    return f, tk, js, teach


def check_pairing(meta, fin, lm, m, nseq=5):
    """Head input at j = (final[j], tok[j+1]); teacher-forced output at j should predict final[j+1] and its argmax == label."""
    agree = tot = tok_agree = 0
    for i in [k for k in range(len(meta["len"])) if bool(meta["exact"][k])][:nseq]:
        f, tk, js, teach = seq_data(meta, fin, i)
        L = len(tk); Kp, Vp, out = prefix(m, f[:L - 1], tk[1:L])
        a, b = int(meta["poff"][i]), int(meta["poff"][i + 1]); lo = int(meta["lo"][i]); hi = int(meta["hi"][i])
        pred = F.linear(out[lo:hi], lm).argmax(-1)
        lab = meta["label"][a:b].long().to(dev)
        # label = teacher greedy at j+2 = tok[j+2] for exact seqs
        tt = tk[torch.arange(lo, hi, device=dev) + 2]
        agree += (pred == lab).sum().item(); tok_agree += (lab == tt).sum().item(); tot += hi - lo
        cos = F.cosine_similarity(out[lo:hi], f[lo + 1:hi + 1], -1).mean().item()
    print(f"[pairing] label-agreement(head argmax)={agree/tot:.4f}  label==tok[j+2]: {tok_agree/tot:.4f}  cos(out_j, final[j+1])={cos:.3f}", flush=True)
    return agree / tot, tok_agree / tot


@torch.no_grad()
def exact_check(name="mtbench", draft="B0", n=24):
    """Naive per-start chain: full causal Head.forward over [teacher prefix inputs | drafted inputs] (independent code path)."""
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev).float(); m = build_head(draft)
    meta, fin = load_set(name); res = []
    i = [k for k in range(len(meta["len"])) if bool(meta["exact"][k])][3]
    f, tk, js, teach = seq_data(meta, fin, i); L = len(tk)
    pref = prefix(m, f[:L - 1], tk[1:L]); ids = run_chain(m, lm, pref, js, teach)
    # tree check on the same sequence vs naive: compare chain only for naive, tree via single path ranks 0 (chain nodes in tree)
    mism = 0; mx = 0
    for s in np.linspace(0, len(js) - 1, n).astype(int):
        j = int(js[s]); feats = f[:j + 1].clone(); toks = tk[1:j + 2].clone()   # inputs at positions 0..j
        naive = []
        for k in range(1, D + 1):
            out = m(toks[None], [feats[None]])[0, -1]
            t = F.linear(out, lm).topk(TK).indices; naive.append(t)
            feats = torch.cat([feats, out[None]]); toks = torch.cat([toks, t[:1]])
        naive = torch.stack(naive)
        mism += int((naive != ids[s]).sum()); res.append(int((naive != ids[s]).sum()))
    print(f"[exact-check chain] {n} starts x {D} depths x top{TK}: id mismatches = {mism} (per start {res})", flush=True)
    # tree check: naive tree path nodes via explicit sequences, compare tau on this sequence for a few starts
    tau = run_seq([m], lm, [pref], js, teach)
    bad = 0
    for s in np.linspace(0, len(js) - 1, n).astype(int):
        j = int(js[s]); best = 1
        # simple explicit recursion: state is (feature list, token list)
        def go(path, feats, toks, out_prev):
            nonlocal best
            top = F.linear(out_prev, lm).topk(TK).indices
            for c in TREE.children[path]:
                t = top[c[-1]]; dd = len(c)
                if int(t) != int(teach[s, dd - 1]): continue
                best = max(best, dd + 1)
                if TREE.children[c]:
                    f2 = torch.cat([feats, out_prev[None]]); t2 = torch.cat([toks, t[None]])
                    out = m(t2[None], [f2[None]])[0, -1]
                    go(c, f2, t2, out)
        feats0 = f[:j + 1]; toks0 = tk[1:j + 2]
        out0 = m(toks0[None], [feats0[None]])[0, -1]
        go((), feats0, toks0, out0)
        bad += int(best != int(tau[s]))
    print(f"[exact-check tree] tau mismatches on {n} starts: {bad}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft"); ap.add_argument("--sets", default="mtbench,humaneval,alpaca,cnndm,nq,gsm_test,spider,mbpp,sharegpt_val")
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--exact-check", action="store_true")
    ap.add_argument("--max-seqs", type=int, default=None); ap.add_argument("--prefix", default="e6")
    ap.add_argument("--gate", type=int, default=1, help="E8: depth gate g for MIX trees (children at depth<g from first model only)")
    a = ap.parse_args(); torch.backends.cuda.matmul.allow_tf32 = False
    if a.exact_check: return exact_check()
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev).float()
    mixed = a.draft.startswith("MIX_"); stem = a.draft + (f"_g{a.gate}" if a.gate > 1 else "")
    names = a.draft[4:].split("_") if mixed else [a.draft]
    models = [build_head(n) for n in names]
    for s in a.sets.split(","):
        t0 = time.time(); meta, fin = load_set(s)
        seqs = [i for i in range(len(meta["len"])) if bool(meta["exact"][i])][:a.max_seqs]
        out = dict(pid=[], j=[], tau_tree=[], chain_ids=[], teach=[])
        if s == a.sets.split(",")[0]: check_pairing(meta, fin, lm, models[0])
        for i in seqs:
            sd_ = seq_data(meta, fin, i, a.stride)
            if sd_ is None: continue
            f, tk, js, teach = sd_; L = len(tk)
            for c0 in range(0, len(js), 256):
                jc, tc = js[c0:c0 + 256], teach[c0:c0 + 256]
                pref = [prefix(m, f[:L - 1], tk[1:L]) for m in models]
                tau = run_seq(models, lm, pref, jc, tc, g=a.gate)
                out["tau_tree"].append(tau.cpu().numpy().astype(np.int8)); out["pid"].append(np.full(len(jc), i, np.int32)); out["j"].append(jc.cpu().numpy().astype(np.int32))
                out["teach"].append(tc.cpu().numpy().astype(np.int32))
                if not mixed: out["chain_ids"].append(run_chain(models[0], lm, pref[0], jc, tc).cpu().numpy().astype(np.int16))
        out = {k: np.concatenate(v) for k, v in out.items() if v}
        if not mixed:
            hit = out["chain_ids"][:, :, 0] == out["teach"]                         # [S,D]
            out["tau_chain"] = (1 + np.cumprod(hit, 1).sum(1)).astype(np.int8)
        np.savez(os.path.join(RES, f"{a.prefix}_{stem}_{s}.npz"), **out)
        msg = f"[{stem}/{s}] n={len(out['pid'])} seqs={len(seqs)} tau_tree={out['tau_tree'].mean():.3f}"
        if not mixed: msg += f" tau_chain={out['tau_chain'].mean():.3f}"
        print(msg + f" wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
