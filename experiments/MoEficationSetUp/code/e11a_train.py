"""E11a (offline interference gate) + shared E11 utilities (scoring, TTT steps, prompt-embedding router, Normal posteriors).

    python code/e11a_train.py --tag smoke --regimes '{"math":["gsm_test"],"sql":["spider"],"code":["mbpp"]}' \
        --dev-map '{"math":"gsm_test","sql":"spider","code":"mbpp"}' --test-map '{"math":["gsm_test"],...}' --steps 12
    (all split names are CLI args; defaults use the E11 names: {regime}_train11 / {regime}_dev11, test = --test-map)

Arms (all start from the T1-12k trunk, LoRA only, TTT U=3 e7 loss, bf16 autocast, AdamW (0.9,0.95), wd 0, clip 0.5, 3% warmup):
  MT        one LoRA rank r on the union of the train splits. Each optimizer step uses one regime (stratified round-robin over a
            shuffled regime cycle = uniform; --mt-mode mixed instead puts an equal token share of every regime in each step).
  MTwide    same, rank r*R.
  EXP       one LoRA rank r per regime, trained only on that regime; each gets steps/R optimizer steps (= MT's per-regime share).
  EXP-oracle routed by true regime; EXP-router nearest-centroid on the prompt embedding + Bayesian fallback to MT (see Router).
Early stopping: dev macro chain tau (mean over starts per regime, then over regimes) on a fixed subset of `--dev-n` dev prompts per regime
(MT/MTwide: all regimes; expert: its own regime), evaluated every --ev-every optimizer steps (experts: ev_every // R); best state kept
(step 0 = the trunk is a candidate).

Router. Prompt embedding = mean of the teacher's final-layer states over prompt tokens [0,P) (free at prefill). z = (e - mu)/sd with mu, sd
the per-dimension mean/std over the train prompts. Distance d(z, c) = ||z - c|| / sqrt(dim) (so typical scale ~1). Centroids = per-regime
mean of z over train prompts. Route = nearest centroid.
Bayesian fallback: for expert e, collect dev requests whose nearest centroid is e, with d_r = distance to c_e and advantage
a_r = tau_chain(expert e) - tau_chain(MT) on that request. d_r is cut into `--fb-bins` quantile bins (edges from the dev distances; test d beyond
the last edge uses the last bin). Per bin a Normal posterior over the mean advantage: prior N(0, s0^2), observation variance sigma^2 plug-in
(sample variance, floored), posterior mean = sum(a)/(n + sigma^2/s0^2), var = sigma^2/(n + sigma^2/s0^2); P(adv>0) = Phi(mean/sd).
If P < --fb-thr (0.8) for the bin of the request's distance, use MT instead of the expert (bins with n<2 have P=0.5 -> MT).
"""
import argparse, json, math, os, sys, time, gc
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3
import e6_sim as sim
import e7_train as e7
from e7_train import unroll, pos_losses, SC, U
from moe import P_W, V_W
from e11_lora import LoraHead, load_trunk

dev = "cuda"
CACHE, RES = e3.CACHE, e3.RES
LM_PARAMS = 32000 * 4096
_lm = None


def get_lm():
    global _lm
    if _lm is None: _lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    return _lm


def get_set(name):
    s = e3.split(name); return s.meta, s.layer("final")


def exact_items(name, n=None, seed=None):
    meta = e3.split(name).meta
    its = [(name, i) for i in range(len(meta["len"])) if bool(meta["exact"][i]) and int(meta["hi"][i]) > int(meta["lo"][i])]
    if n is not None and n < len(its):
        sel = sorted(np.random.default_rng(0 if seed is None else seed).choice(len(its), n, replace=False).tolist()); its = [its[i] for i in sel]
    return its


NSTREAM = 400


def stream_pids(name, n=NSTREAM):
    """E11 leakage rule: the first n exact prompts (by pid order) of a train pool are STREAM prompts (E11b only)."""
    return [it[1] for it in exact_items(name)][:n]


def offline_items(name, n=NSTREAM):
    """Exact prompts of a train pool that are NOT stream prompts (E11a training / router centroids / embedding normalisation)."""
    ss = set(stream_pids(name, n)); return [it for it in exact_items(name) if it[1] not in ss]


def ntok(it): return int(e3.split(it[0]).meta["len"][it[1]])


def nresp1(it): m = e3.split(it[0]).meta; return int(m["hi"][it[1]]) - int(m["lo"][it[1]])


# ------------------------------------------------------------------ FLOPs (estimates)
class Flops:
    """head fwd = 2*Pbase*tokens per unroll step; LoRA training (frozen base) bwd = activation grads through base (1x fwd) + LoRA (small);
    lm head: teacher logits fwd + draft logits fwd + draft logits bwd = 3 matmuls over response positions."""
    def __init__(s, pbase, plora): s.pb, s.pl, s.train, s.fullinfo = pbase, plora, 0.0, 0.0
    def add_train(s, items):
        t = sum(ntok(i) - 1 for i in items); r = sum(nresp1(i) for i in items)
        s.train += U * (t * (2 * s.pb * 2 + 2 * s.pl * 3) + r * 2 * LM_PARAMS * 3)
    def add_fullinfo(s, items, n_models):
        t = sum(ntok(i) - 1 for i in items); r = sum(nresp1(i) for i in items)
        s.fullinfo += n_models * U * (t * 2 * s.pb + r * 2 * LM_PARAMS * 2)


# ------------------------------------------------------------------ TTT loss / training
def micro_idx(items, budget):
    order = sorted(range(len(items)), key=lambda i: ntok(items[i])); out, cur = [], []
    for i in order:
        l = ntok(items[i]) - 1
        if cur and (len(cur) + 1) * l > budget: out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    return out


def ttt_backward(lh, k, items, micro, noise=True):
    """Accumulates grads of the e7 TTT loss (sum over U steps, mean over response positions of the batch) for expert k. Returns (loss, N)."""
    lm = get_lm(); N = sum(nresp1(i) for i in items); tot = 0.0; lh.set_active(k)
    for ix in micro_idx(items, micro):
        bt = e3.make_batch([items[i] for i in ix], ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = unroll(lh.head, bt, U, noise=noise)
            loss = sum((V_W * (lambda t: t[0] + (P_W / V_W) * t[1])(pos_losses(o[mk], tgt, lm))).sum() for o in outs) / N
        if not torch.isfinite(loss): raise SystemExit("non-finite loss")
        loss.backward(); tot += float(loss.detach())
    return tot, N


def make_opt(lh, k, lr):
    return torch.optim.AdamW(lh.params(k), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)


def ttt_step(lh, k, items, opt, micro, lr=None, flops=None):
    if lr is not None:
        for g in opt.param_groups: g["lr"] = lr
    while True:   # (robustness) on CUDA OOM free the cache and retry the same step with half the micro-batch token budget (same gradient up to summation order)
        opt.zero_grad(set_to_none=True)
        try: loss, N = ttt_backward(lh, k, items, micro); break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); micro = max(256, micro // 2); print(f"[OOM-retry] micro={micro}", flush=True)
            if micro <= 256: raise
    gn = torch.nn.utils.clip_grad_norm_(lh.params(k), 0.5)
    if not torch.isfinite(gn): raise SystemExit("non-finite grad")
    opt.step()
    if flops is not None: flops.add_train(items)
    return loss


@torch.no_grad()
def seq_losses(lh, k, items, micro):
    """No-grad mean-per-response-position TTT loss (summed over U unroll steps, noise off) for each request, under expert k (-1 = trunk)."""
    lm = get_lm(); out = np.zeros(len(items)); lh.set_active(k)
    for ix in micro_idx(items, micro):
        bt = e3.make_batch([items[i] for i in ix], ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
        rows = mk.nonzero()[:, 0]; B = len(ix)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = unroll(lh.head, bt, U, noise=False)
            l = sum(V_W * (lambda t: t[0] + (P_W / V_W) * t[1])(pos_losses(o[mk], tgt, lm)) for o in outs)
        s = torch.zeros(B, device=dev).index_add_(0, rows, l.float()); c = mk.sum(1).clamp_min(1).float()
        out[ix] = (s / c).cpu().numpy()
    return out


class ChunkIter:
    """Endless iterator over <=8192-token optimizer-step batches of `items` (reshuffled every pass)."""
    def __init__(self, items, seed): self.items, self.seed, self.q, self.ep = items, seed, [], 0
    def next(self):
        if not self.q: self.q = e3.plan_batches(self.items, self.seed * 1000 + self.ep); self.ep += 1
        return self.q.pop(0)


# ------------------------------------------------------------------ simulator scoring (E6 exact)
@torch.no_grad()
def score_item(head, lm32, item, stride=1, tree=True):
    """Per-request tau (mean over all start positions). Head must already be set up (merged/active). Returns (tau_tree|nan, tau_chain, n_starts)."""
    meta, fin = get_set(item[0]); d = sim.seq_data(meta, fin, item[1], stride)
    if d is None: return float("nan"), float("nan"), 0
    f, tk, js, teach = d; L = len(tk); pref = sim.prefix(head, f[:L - 1], tk[1:L]); tt = tc_ = 0.0
    for c0 in range(0, len(js), 256):
        jc, tc = js[c0:c0 + 256], teach[c0:c0 + 256]
        ids = sim.run_chain(head, lm32, pref, jc, tc)
        tc_ += float((1 + torch.cumprod((ids[:, :, 0] == tc).long(), 1).sum(1)).sum())
        if tree: tt += float(sim.run_seq([head], lm32, [pref], jc, tc).sum())
    n = len(js); return (tt / n if tree else float("nan")), tc_ / n, n


@torch.no_grad()
def score_items(lh, ks, items, stride=1, tree=True):
    """ks: per-item expert id (-1 trunk). Groups by expert, merges once per group. Returns arrays tree, chain, nstarts."""
    lm32 = get_lm().float(); ks = np.asarray(ks); tr = np.full(len(items), np.nan); ch = tr.copy(); ns = np.zeros(len(items), int)
    lh.set_active(-1)   # (fix) merged weights ignore ctl.active, but k=-1 (plain trunk) does not merge anything: a stale active expert id from training would be applied unmerged
    for k in np.unique(ks):
        lh.merge(int(k))
        for i in np.where(ks == k)[0]: tr[i], ch[i], ns[i] = score_item(lh.head, lm32, items[i], stride, tree)
    lh.unmerge(); return tr, ch, ns


def macro_chain(lh, k, dev_sets, stride):
    """dev_sets {regime: items}: macro (over regimes) of per-regime start-pooled chain tau, with expert k merged."""
    taus = {}
    for r, its in dev_sets.items():
        _, ch, ns = score_items(lh, [k] * len(its), its, stride, tree=False); m = ns > 0
        taus[r] = float((ch[m] * ns[m]).sum() / ns[m].sum())
    return float(np.mean(list(taus.values()))), taus


# ------------------------------------------------------------------ prompt-embedding router
def prompt_emb(item):
    meta, fin = get_set(item[0]); o, P = int(meta["off"][item[1]]), int(meta["P"][item[1]])
    return fin[o:o + P].float().mean(0).numpy()


def embed_items(items): return np.stack([prompt_emb(i) for i in items])


class NormalPost:
    """Normal posterior for the mean advantage with prior N(0, s0^2) and plug-in observation variance (floor `vfloor`).
    Sufficient stats (n, sum, sumsq) with optional multiplicative decay (nonstationary arms)."""
    def __init__(self, s0=0.5, vfloor=1e-2): self.s0, self.vfloor, self.n, self.s, self.ss = s0, vfloor, 0.0, 0.0, 0.0
    def add(self, x, decay=1.0):
        x = np.atleast_1d(np.asarray(x, float)); self.n = self.n * decay + len(x); self.s = self.s * decay + x.sum(); self.ss = self.ss * decay + (x ** 2).sum()
    def decay(self, g): self.n *= g; self.s *= g; self.ss *= g
    def copy(self): c = NormalPost(self.s0, self.vfloor); c.n, c.s, c.ss = self.n, self.s, self.ss; return c
    def p_pos(self):
        if self.n < 2: return 0.5
        xb = self.s / self.n; sig2 = max(self.ss / self.n - xb * xb, self.vfloor); prec = self.n + sig2 / self.s0 ** 2
        m, v = self.s / prec, sig2 / prec; return 0.5 * (1 + math.erf(m / math.sqrt(2 * v)))


class Router:
    def __init__(self, train_embs_by_regime):
        allz = np.concatenate(list(train_embs_by_regime.values())); self.mu, self.sd = allz.mean(0), allz.std(0) + 1e-6; self.D = allz.shape[1]
        self.regimes = list(train_embs_by_regime); self.C = np.stack([self.z(e).mean(0) for e in train_embs_by_regime.values()])
    def z(self, e): return (e - self.mu) / self.sd
    def dists(self, e): return np.linalg.norm(self.z(e)[:, None] - self.C[None], axis=-1) / math.sqrt(self.D)    # [n, R]


# ------------------------------------------------------------------ train loop
def train_loop(lh, k, sources, steps, lr, micro, dev_fn, ev_every, seed, mode="regime", log=print, name=""):
    """sources: list of item lists (one per regime). Returns (best LoRA state, curve). dev_fn(lh, k) -> (macro tau, per-regime dict)."""
    opt = make_opt(lh, k, lr); warm = max(1, int(0.03 * steps)); its = [ChunkIter(s, seed + 17 * j) for j, s in enumerate(sources)]
    rng = np.random.default_rng(seed); cyc = []
    t0 = time.time(); base, per = dev_fn(lh, k); curve = [dict(step=0, dev=base, per=per)]; best = (base, 0, lh.get_state(k))
    log(f"[{name}] step0 dev macro chain tau = {base:.4f}")
    for step in range(steps):
        if mode == "mixed":
            batch = []
            for ci in its:
                c = ci.next(); batch += c[:max(1, len(c) // len(its))]
        else:
            if not cyc: cyc = rng.permutation(len(its)).tolist()
            batch = its[cyc.pop()].next()
        loss = ttt_step(lh, k, batch, opt, micro, lr=lr * min((step + 1) / warm, 1.0))
        if (step + 1) % ev_every == 0 or step + 1 == steps:
            m, per = dev_fn(lh, k); curve.append(dict(step=step + 1, dev=m, per=per, loss=loss, t=time.time() - t0))
            log(f"[{name}] step {step+1}/{steps} loss {loss:.4f} dev {m:.4f} (best {best[0]:.4f}@{best[1]}) t={time.time()-t0:.0f}s")
            if m > best[0]: best = (m, step + 1, lh.get_state(k))
    return best[2], curve, best[:2]


# ------------------------------------------------------------------ bootstrap
def boot_macro_diff(a, b, reg, nb=2000, seed=0):
    """Paired bootstrap of macro (over regimes) mean difference a-b over requests, resampling requests within regime."""
    rng = np.random.default_rng(seed); d = a - b; rs = np.unique(reg); idx = {r: np.where(reg == r)[0] for r in rs}; out = np.zeros(nb)
    for t in range(nb): out[t] = np.mean([d[rng.choice(idx[r], len(idx[r]))].mean() for r in rs])
    est = np.mean([d[idx[r]].mean() for r in rs]); return float(est), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


# ------------------------------------------------------------------ main (E11a)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--init", default="T1k12")
    ap.add_argument("--regimes", required=True, help='JSON {regime: [train splits]}')
    ap.add_argument("--dev-map", default=None, help='JSON {regime: dev split}; default "{regime}_dev11"')
    ap.add_argument("--test-map", required=True, help='JSON {regime: [test splits]}')
    ap.add_argument("--rank", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=300, help="MT steps; expert = steps//R")
    ap.add_argument("--ev-every", type=int, default=50); ap.add_argument("--dev-n", type=int, default=24); ap.add_argument("--dev-stride", type=int, default=2)
    ap.add_argument("--test-n", type=int, default=None); ap.add_argument("--test-stride", type=int, default=1)
    ap.add_argument("--micro", type=int, default=4096); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mt-mode", default="regime", choices=["regime", "mixed"])
    ap.add_argument("--arms", default="MT,MTwide,EXP"); ap.add_argument("--resume", action="store_true", help="reuse saved LoRA states for this tag")
    ap.add_argument("--router-n", type=int, default=300); ap.add_argument("--fb-thr", type=float, default=0.8); ap.add_argument("--fb-bins", type=int, default=3)
    ap.add_argument("--offline-skip", type=int, default=0, help="E11 leakage rule: skip the first N exact prompts of each train pool (they are E11b stream prompts)")
    ap.add_argument("--fb-prior-sd", type=float, default=0.5); ap.add_argument("--fb-dev-n", type=int, default=None)
    a = ap.parse_args(); torch.backends.cuda.matmul.allow_tf32 = False; torch.manual_seed(a.seed)
    regimes = json.loads(a.regimes); R = len(regimes); names = list(regimes)
    dev_map = json.loads(a.dev_map) if a.dev_map else {r: f"{r}_dev11" for r in names}
    test_map = json.loads(a.test_map); arms = a.arms.split(",")
    logf = lambda s: print(s, flush=True)
    train = {r: [it for sn in regimes[r] for it in (offline_items(sn, a.offline_skip) if a.offline_skip else exact_items(sn))] for r in names}
    dev_sets = {r: exact_items(dev_map[r], a.dev_n, 0) for r in names}
    logf(f"[E11a {a.tag}] regimes={names} train seqs={ {r: len(v) for r, v in train.items()} } dev subset={ {r: len(v) for r, v in dev_sets.items()} } steps={a.steps}")
    ck = lambda n: os.path.join(CACHE, "ckpt", f"e11a_{a.tag}_{n}.pt"); t_all = time.time(); timing = {}
    states = {}

    def fresh(K, rank):
        return LoraHead(load_trunk(a.init), r=rank, K=K, seed=a.seed, alpha=a.rank)   # alpha fixed at the base rank: wide LoRA has scale rank/r_wide

    # --- MT / MT-wide
    for arm, rank in (("MT", a.rank), ("MTwide", a.rank * R)):
        if arm not in arms and not (arm == "MT" and "EXP" in arms): continue
        if a.resume and os.path.exists(ck(arm)): states[arm] = torch.load(ck(arm)); logf(f"[{arm}] resumed"); continue
        if arm not in arms: continue
        t0 = time.time(); lh = fresh(1, rank); lh.head.eval()
        dfn = lambda lh_, k_: macro_chain(lh_, k_, dev_sets, a.dev_stride)
        st, curve, bst = train_loop(lh, 0, [train[r] for r in names], a.steps, a.lr, a.micro, dfn, a.ev_every, a.seed, a.mt_mode, logf, arm)
        torch.save(st, ck(arm)); states[arm] = st; timing[arm] = time.time() - t0
        json.dump(dict(curve=curve, best=bst), open(os.path.join(RES, f"e11a_{a.tag}_{arm}_curve.json"), "w"), indent=1)
        del lh; gc.collect(); torch.cuda.empty_cache()
    # --- experts
    if "EXP" in arms:
        lh = fresh(R, a.rank); lh.head.eval(); t0 = time.time(); ste = max(1, a.steps // R); eve = max(1, a.ev_every // R)
        for ki, r in enumerate(names):
            if a.resume and os.path.exists(ck(f"EXP_{r}")): lh.load_state(ki, torch.load(ck(f"EXP_{r}"))); logf(f"[EXP {r}] resumed"); continue
            dfn = lambda lh_, k_, r=r: macro_chain(lh_, k_, {r: dev_sets[r]}, a.dev_stride)
            st, curve, bst = train_loop(lh, ki, [train[r]], ste, a.lr, a.micro, dfn, eve, a.seed + ki, "regime", logf, f"EXP-{r}")
            lh.load_state(ki, st); torch.save(st, ck(f"EXP_{r}"))
            json.dump(dict(curve=curve, best=bst), open(os.path.join(RES, f"e11a_{a.tag}_EXP_{r}_curve.json"), "w"), indent=1)
        timing["EXP"] = time.time() - t0
        if "MT" in states or os.path.exists(ck("MT")):
            mt = states.get("MT") or torch.load(ck("MT")); iMT = lh.add_expert(); lh.load_state(iMT, mt)
        else: iMT = -1
        # --- router fit
        t0 = time.time()
        rng = np.random.default_rng(a.seed)
        tr_embs = {}
        for r in names:
            skipset = {sn: (set(stream_pids(sn, a.offline_skip)) if a.offline_skip else set()) for sn in regimes[r]}
            allit = [(sn, i) for sn in regimes[r] for i in range(len(e3.split(sn).meta["len"])) if i not in skipset[sn]]
            sel = rng.choice(len(allit), min(a.router_n, len(allit)), replace=False); tr_embs[r] = embed_items([allit[i] for i in sel])
        router = Router(tr_embs)
        fb_items = [(r, it) for r in names for it in exact_items(dev_map[r], a.fb_dev_n or a.dev_n, 0)]
        its = [it for _, it in fb_items]; reg_idx = np.array([names.index(r) for r, _ in fb_items])
        D = router.dists(embed_items(its)); near = D.argmin(1); dmin = D.min(1)
        logf(f"[router] dev nearest-centroid regime accuracy = {(near == reg_idx).mean():.3f} (n={len(its)}); mean dist own-centroid={D[np.arange(len(its)), reg_idx].mean():.3f} other={np.mean([D[i, j] for i in range(len(its)) for j in range(R) if j != reg_idx[i]]):.3f}")
        _, ch_mt, _ = score_items(lh, [iMT] * len(its), its, a.dev_stride, tree=False)
        _, ch_ex, _ = score_items(lh, near, its, a.dev_stride, tree=False); adv = ch_ex - ch_mt
        fb = {}
        for ki in range(R):
            m = (near == ki) & ~np.isnan(adv); dd = dmin[m]   # (fix) drop requests whose tau is NaN (no scoring starts): a NaN poisoned a whole bin's posterior -> permanent fallback
            edges = np.quantile(dd, np.linspace(0, 1, a.fb_bins + 1)[1:-1]) if m.sum() >= 2 * a.fb_bins else np.array([])
            bins = [NormalPost(a.fb_prior_sd, 1e-2) for _ in range(len(edges) + 1)]
            for d_, x_ in zip(dd, adv[m]): bins[int(np.searchsorted(edges, d_))].add(x_)
            fb[ki] = (edges, bins)
            logf(f"[fallback] expert {names[ki]}: n={int(m.sum())} edges={np.round(edges,3).tolist()} per-bin n/mean-adv/P(adv>0)={[(int(b.n), round(b.s / max(b.n, 1), 3), round(b.p_pos(), 3)) for b in bins]}")
        timing["router_fit"] = time.time() - t0
        def route(emb):
            D_ = router.dists(emb); k_ = D_.argmin(1); out = []
            for i, k in enumerate(k_):
                edges, bins = fb[int(k)]; p = bins[int(np.searchsorted(edges, D_[i, k]))].p_pos()
                out.append((int(k), p, int(k) if p >= a.fb_thr else iMT))
            return out
    # --- test evaluation
    t0 = time.time(); titems, treg = [], []
    for ri, r in enumerate(names):
        its = [it for sn in test_map[r] for it in exact_items(sn)]
        if a.test_n and len(its) > a.test_n: its = [its[i] for i in sorted(np.random.default_rng(1).choice(len(its), a.test_n, replace=False))]
        titems += its; treg += [ri] * len(its)
    treg = np.array(treg); res = {}; n = len(titems); logf(f"[test] {n} requests: { {r: int((treg == i).sum()) for i, r in enumerate(names)} }")
    def ev(name, lh, ks):
        tr_, ch_, ns_ = score_items(lh, ks, titems, a.test_stride, True); res[name] = dict(tree=tr_, chain=ch_, ks=np.asarray(ks), n=ns_)
        logf(f"[test] {name}: macro tau_tree={np.mean([np.nanmean(tr_[treg == i]) for i in range(R)]):.4f} tau_chain={np.mean([np.nanmean(ch_[treg == i]) for i in range(R)]):.4f}")
    lh0 = fresh(1, a.rank) if "EXP" not in arms else lh
    ev("TRUNK", lh0, [-1] * n)
    if "MT" in arms or "EXP" in arms:
        if "EXP" in arms: ev("MT", lh, [iMT] * n)
        else: lh0.load_state(0, states["MT"]); ev("MT", lh0, [0] * n)
    if "EXP" in arms:
        ev("EXP-oracle", lh, treg.tolist())
        rt = route(embed_items(titems)); ks = [x[2] for x in rt]; ev("EXP-router", lh, ks)
        res["EXP-router"]["p_expert"] = np.array([x[1] for x in rt]); res["EXP-router"]["nearest"] = np.array([x[0] for x in rt])
        logf(f"[router] test nearest-centroid accuracy={(res['EXP-router']['nearest'] == treg).mean():.3f}; fallback-to-MT rate={np.mean([x[0] != x[2] for x in rt]):.3f}")
        del lh
    del lh0; gc.collect(); torch.cuda.empty_cache()
    if "MTwide" in arms:
        lw = fresh(1, a.rank * R); lw.load_state(0, states["MTwide"] if "MTwide" in states else torch.load(ck("MTwide"))); ev("MT-wide", lw, [0] * n); del lw
    timing["test_eval"] = time.time() - t0; timing["total"] = time.time() - t_all
    # --- summary
    summ = dict(tag=a.tag, regimes=names, args=vars(a), timing=timing, arms={})
    for nm, v in res.items():
        summ["arms"][nm] = dict(macro_tree=float(np.mean([np.nanmean(v["tree"][treg == i]) for i in range(R)])), macro_chain=float(np.mean([np.nanmean(v["chain"][treg == i]) for i in range(R)])),
                                per_regime_tree={r: float(np.nanmean(v["tree"][treg == i])) for i, r in enumerate(names)}, per_regime_chain={r: float(np.nanmean(v["chain"][treg == i])) for i, r in enumerate(names)})
    cmp = {}
    for x, y in [("EXP-oracle", "MT"), ("EXP-oracle", "MT-wide"), ("EXP-router", "EXP-oracle"), ("MT", "TRUNK"), ("EXP-oracle", "TRUNK")]:
        if x in res and y in res:
            for m in ("tree", "chain"):
                m_ = ~np.isnan(res[x][m]) & ~np.isnan(res[y][m]); cmp[f"{x}-{y}/{m}"] = boot_macro_diff(res[x][m][m_], res[y][m][m_], treg[m_])
    summ["paired_bootstrap_macro_diff (est, lo95, hi95)"] = cmp
    for k_, v in cmp.items(): logf(f"[cmp] {k_}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
    json.dump(summ, open(os.path.join(RES, f"e11a_{a.tag}.json"), "w"), indent=1)
    flat = {f"{nm}__{k}": v[k] for nm, v in res.items() for k in v}; flat["regime_idx"] = treg
    np.savez(os.path.join(RES, f"e11a_{a.tag}.npz"), **flat); logf(f"[E11a {a.tag}] done wall={time.time()-t_all:.0f}s timing={ {k: round(v) for k, v in timing.items()} }")


if __name__ == "__main__":
    main()
