"""E11b: semi-online stream harness (prequential). See experiment11.md and the module docstring of e11a_train.py (router, posteriors).

    python code/e11b_stream.py --tag smoke --stream segments:gsm_test:100,spider:100,mbpp:100 --batch 50 --arms FROZEN,SINGLE,SINGLE+R,MoE-oracle,MoE-FL,MoE-FL-BS
    python code/e11b_stream.py --tag A --stream A --regimes-map '{"code":"code_stream11",...}' --order code,summ,multi,math,qa,sql,chat --seg 200 --passes 2 --norm-splits ...
    python code/e11b_stream.py --unit-check

Stream spec: ordered segments {"split","regime","count"|"pids":[a,b)|[list]} (JSON file via --stream json:<file>), or the helpers
build_stream_A (pass 1 in `order`, then pass 2 in a seeded shuffled order, disjoint prompts, `seg` per segment) / build_stream_B (gradual
mixture: regime proportions follow Gaussian bumps moving through the stream) / "segments:split:count,..." (regime = split name).
Only exact sequences are streamed. Stream pools are shuffled with --seed.

Per batch of B requests: (1) ROUTE each request using only its prompt embedding + current state (spawn / centroid updates happen here);
(2) SCORE tau_tree and tau_chain with the E6 simulator, routed expert merged (weights from before this batch's update: prequential);
(3) UPDATE per the arm's rule: `--steps-per-batch` TTT optimizer steps, each on one <=8192-token chunk of the update set (cycling through a
shuffled plan; a batch of ~50 requests is ~2 chunks). Constant LR, AdamW(0.9,0.95), clip 0.5, separate Adam state per LoRA expert/member.

Arms
  FROZEN          T1-12k, no update.
  SINGLE          one LoRA (rank r), updated every batch.   SINGLE+R: + reservoir replay (token budget --replay-tokens; each update = batch
                  + equally many replay sequences drawn from memory (before inserting the batch)).   SINGLE-wide+R: rank r*--wide-mult.
  MoE-oracle      one LoRA per true regime label, created (as trunk copy) on first sight, trained on that regime's requests.
  MoE-FL          facility-location experts. Embedding z = (mean final-layer prompt states - mu)/sd (mu/sd from --norm-splits prompts), distance
                  d = ||z-c||/sqrt(dim). New request: nearest centroid (none -> spawn). Spawn w.p. min(1, d/f) if #experts < Kmax; spawned expert
                  = copy of nearest expert's LoRA (+its posterior), or fresh (== trunk) if none, centroid = z. Otherwise centroid running mean.
                  Routing: nearest centroid; Bayesian fallback to the plain trunk (-1) if P(adv>0) < --fb-thr. Posterior per expert: Normal
                  (prior N(0,s0^2), plug-in variance, decay --post-decay per batch) on the *relative TTT-loss advantage* (L_trunk-L_e)/L_trunk,
                  computed from the full-information scores on requests whose nearest centroid is e (a loss proxy for the tau advantage; tau of every
                  expert on every request would multiply simulator cost by K).
                  Full-information allocation: after the batch, per-request no-grad mean TTT loss under every expert and the trunk (pre-update
                  weights); each request trains the lowest-loss expert, or its routed (nearest) expert if the trunk wins.
  MoE-FL-BS       MoE-FL + bootstrap posterior: each expert = M members (same init); on update member m trains on the expert's assigned requests
                  replicated Poisson(1) times (independent per member and per update, fixed over the update's steps), own Adam. Novelty (before routing,
                  candidate = nearest expert): members run on the prompt only (teacher-forced, last min(32,P-1) prompt positions); novelty = mean
                  pairwise top-1 disagreement; also mean JS (entropy of mean distribution - mean member entropy). thetas = running quantiles of that
                  expert's own past novelties (min 10 observations): spawn if novelty > q_spawn-quantile (--nov-q-spawn, default 0.95; rule via
                  --spawn fl|bs|fl_or_bs), trunk fallback if > q_fb-quantile (--nov-q-fb, default 0.90). Serving: one member uniformly at random
                  (Thompson). Full-information loss of an expert = mean over members.
"""
import argparse, json, math, os, sys, time, gc
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3, e6_sim as sim
from e11a_train import (offline_items, stream_pids, get_lm, get_set, exact_items, ntok, nresp1, Flops, ttt_step, make_opt, seq_losses, score_items, embed_items, NormalPost,
                        ChunkIter, LM_PARAMS, U)
from e11_lora import LoraHead, load_trunk
import torch.nn.functional as F
CACHE, RES = e3.CACHE, e3.RES
dev = "cuda"


# ------------------------------------------------------------------ stream construction
RESTRICT = {}   # {split: [allowed pids]} (E11 leakage rule: stream pools = first 400 exact prompts of each train pool)


def expand_segments(segs, seed=0):
    """segs: list of {"split","regime"(opt),"count"|"pids"}. Returns (items, regimes, seg_id, seg_meta)."""
    pools, ptr, items, regs, sid, meta = {}, {}, [], [], [], []
    for si, s in enumerate(segs):
        sp = s["split"]
        if sp not in pools:
            ex = [i for i in range(len(e3.split(sp).meta["len"])) if bool(e3.split(sp).meta["exact"][i]) and int(e3.split(sp).meta["hi"][i]) > int(e3.split(sp).meta["lo"][i])]
            if sp in RESTRICT: ex = [i for i in ex if i in set(RESTRICT[sp])]
            pools[sp] = [ex[j] for j in np.random.default_rng(seed + __import__("zlib").crc32(sp.encode()) % 1000).permutation(len(ex))]; ptr[sp] = 0
        if "pids" in s and isinstance(s["pids"], list) and len(s["pids"]) == 2 and s.get("range", True) and "count" not in s:
            a, b = s["pids"]; pid = [p for p in range(a, b) if p in set(pools[sp])]
        elif "pids" in s: pid = list(s["pids"])
        else:
            n = s["count"]; pl = pools[sp]; pid = [pl[(ptr[sp] + j) % len(pl)] for j in range(n)]; ptr[sp] += n
        items += [(sp, p) for p in pid]; regs += [s.get("regime", sp)] * len(pid); sid += [si] * len(pid)
        meta.append(dict(split=sp, regime=s.get("regime", sp), n=len(pid), pass_=s.get("pass", 1)))
    return items, regs, np.array(sid), meta


def build_stream_A(regime_split, order, seg=200, passes=2, seed=0):
    rng = np.random.default_rng(seed); segs = [dict(split=regime_split[r], regime=r, count=seg, **{"pass": 1}) for r in order]
    for p in range(2, passes + 1):
        o2 = [order[j] for j in rng.permutation(len(order))]
        segs += [dict(split=regime_split[r], regime=r, count=seg, **{"pass": p}) for r in o2]
    return segs


def build_stream_B(regime_split, order, total=2800, seed=0, width=0.18, seg=200):
    """Gradual mixture: regime j's weight at time t in [0,1] is a Gaussian bump centred at (j+.5)/R (std `width`), regimes in a seeded order.
    Returns segments of 1 request each (regime/split per request); seg_id are 'time blocks' of `seg` requests (set by caller)."""
    rng = np.random.default_rng(seed); R = len(order); o = [order[j] for j in rng.permutation(R)]; segs = []
    for t in range(total):
        w = np.exp(-0.5 * (((t + .5) / total - (np.arange(R) + .5) / R) / width) ** 2); w /= w.sum()
        r = o[rng.choice(R, p=w)]; segs.append(dict(split=regime_split[r], regime=r, count=1, **{"pass": 1}))
    return segs


# ------------------------------------------------------------------ arms
class Arm:
    name = "?"
    def __init__(self, a, trunk_name):
        self.a = a; self.rng = np.random.default_rng(a.seed); self.opt = {}; self.flops = None; self.extra = {}
    def make_lh(self, K, rank):
        self.lh = LoraHead(load_trunk(self.a.init), r=rank, K=K, seed=self.a.seed, alpha=self.a.rank); self.lh.head.eval()
        self.flops = Flops(self.lh.n_base_params(), self.lh.n_lora_params()); self.spawn_events = []
    def train_on(self, bank_id, items, steps=None):
        if not items: return
        if bank_id not in self.opt: self.opt[bank_id] = make_opt(self.lh, bank_id, self.a.lr)
        plan = e3.plan_batches(items, self.a.seed + len(self.opt) * 7 + int(self.rng.integers(1 << 30)) % 1000); q = list(plan)
        for s in range(steps or self.a.steps_per_batch):
            if not q: q = list(e3.plan_batches(items, int(self.rng.integers(1 << 30))))
            ttt_step(self.lh, bank_id, q.pop(0), self.opt[bank_id], self.a.micro, flops=self.flops)
    def route(self, items, regs, embs): raise NotImplementedError
    def update(self, items, regs, embs, dec): pass


def D(serve, k=-1, member=-1, **kw): return dict(serve=serve, expert=k, member=member, near=kw.pop("near", -1), spawn=0, fallback=0, nov=np.nan, js=np.nan, p=np.nan, **kw)


class Frozen(Arm):
    name = "FROZEN"
    def __init__(s, a): super().__init__(a, a.init); s.make_lh(0, a.rank)
    def route(s, items, regs, embs): return [D(-1) for _ in items]


class Single(Arm):
    def __init__(s, a, replay=False, wide=1):
        super().__init__(a, a.init); s.replay, s.mem, s.mem_tok, s.seen = replay, [], 0, 0
        s.name = ("SINGLE-wide+R" if wide > 1 else "SINGLE+R") if replay else "SINGLE"; s.make_lh(1, a.rank * wide)
    def route(s, items, regs, embs): return [D(0, 0, 0) for _ in items]
    def update(s, items, regs, embs, dec):
        upd = list(items)
        if s.replay and s.mem:
            ix = s.rng.choice(len(s.mem), min(len(items), len(s.mem)), replace=False); upd += [s.mem[i] for i in ix]
        s.train_on(0, upd)
        if s.replay:
            for it in items:
                s.seen += 1; t = ntok(it)
                if s.mem_tok + t <= s.a.replay_tokens: s.mem.append(it); s.mem_tok += t
                elif s.rng.random() < len(s.mem) / s.seen and s.mem:
                    j = int(s.rng.integers(len(s.mem))); s.mem_tok += t - ntok(s.mem[j]); s.mem[j] = it
                while s.mem_tok > s.a.replay_tokens and s.mem: j = int(s.rng.integers(len(s.mem))); s.mem_tok -= ntok(s.mem.pop(j))
        s.extra["mem_tokens"] = s.mem_tok


class Oracle(Arm):
    name = "MoE-oracle"
    def __init__(s, a): super().__init__(a, a.init); s.make_lh(0, a.rank); s.ids = {}; s.labels = []
    def route(s, items, regs, embs):
        out = []
        for r in regs:
            if r not in s.ids: s.ids[r] = s.lh.add_expert(); s.labels.append(r)
            out.append(D(s.ids[r], s.labels.index(r), 0, near=s.labels.index(r)))
        return out
    def update(s, items, regs, embs, dec):
        for r in set(regs): s.train_on(s.ids[r], [it for it, rr in zip(items, regs) if rr == r])


class OfflineMT(Arm):
    """E11a's MT LoRA (trained offline on all regimes), frozen. Reference only (knows the future)."""
    name = "OFFLINE-MT"
    def __init__(s, a):
        super().__init__(a, a.init); s.make_lh(1, a.rank); s.lh.load_state(0, torch.load(os.path.join(CACHE, "ckpt", f"e11a_{a.mt_tag}_MT.pt")))
    def route(s, items, regs, embs): return [D(0, 0, 0) for _ in items]


class HedgeSel(Oracle):
    """MoE-oracle's experts (trained on true-regime batches, exactly as MoE-oracle), but SERVED by full-information Hedge weights per
    prompt-embedding cluster (k-means, k=--hedge-k, fit on offline embeddings). Candidates = trunk (-1) + existing experts. After each batch every
    candidate is scored on every request (pre-update weights; loss l_e = L_e/L_trunk, the relative TTT loss) and the cluster's weights are updated
    w_e *= exp(-eta*l_e) per request. A new expert enters with the cluster's mean log-weight. Serving samples an expert from the cluster's weights."""
    name = "HEDGE-SEL"
    def __init__(s, a): super().__init__(a); s.lw = {}; s.name = "HEDGE-SEL"; s.hist = []
    def cl(s, emb): z = (emb - s.mu) / s.sd; return int(((s.km - z) ** 2).sum(1).argmin())
    def route(s, items, regs, embs):
        for r in set(regs):
            if r not in s.ids: s.ids[r] = s.lh.add_expert(); s.labels.append(r)
        out = []
        for it, emb in zip(items, embs):
            c = s.cl(emb); lw = s.lw.setdefault(c, {-1: 0.0})
            keys = list(lw); w = np.exp(np.array([lw[k] for k in keys]) - max(lw.values())); w /= w.sum(); kk = keys[int(s.rng.choice(len(keys), p=w))]
            out.append(D(kk, kk if kk >= 0 else -1, 0, near=c)); out[-1]["p"] = float(w[keys.index(kk)])
        return out
    def update(s, items, regs, embs, dec):
        ids = sorted(s.ids.values()); s.flops.add_fullinfo(items, 1 + len(ids))
        Lt = seq_losses(s.lh, -1, items, s.a.micro); Le = {k: seq_losses(s.lh, k, items, s.a.micro) for k in ids}
        for j, emb in enumerate(embs):
            c = s.cl(emb); lw = s.lw.setdefault(c, {-1: 0.0})
            for k in ids:
                if k not in lw: lw[k] = float(np.mean(list(lw.values())))
            for k in ids: lw[k] -= s.a.eta * Le[k][j] / max(Lt[j], 1e-8)
            lw[-1] -= s.a.eta * 1.0
        super().update(items, regs, embs, dec)


class Expert:
    def __init__(s, eid, members, c, post): s.eid, s.members, s.c, s.n, s.post, s.nov = eid, members, c, 1, post, []


class MoEFL(Arm):
    name = "MoE-FL"
    def __init__(s, a, bs=False):
        super().__init__(a, a.init); s.bs = bs; s.M = a.members if bs else 1; s.name = "MoE-FL-BS" if bs else "MoE-FL"
        s.make_lh(0, a.rank); s.E = []; s.spawn_mode = a.spawn if bs else "fl"; s.nov_cost = 0.0

    def novelty(s, e, item, nlast=32):
        """Members (bank ids) of expert e on the prompt only. Returns (mean pairwise top-1 disagreement, mean JS)."""
        meta, fin = get_set(item[0]); o, P = int(meta["off"][item[1]]), int(meta["P"][item[1]]); T = P - 1; n = min(nlast, T)
        if n < 1 or len(e.members) < 2: return 0.0, 0.0
        f = fin[o:o + T].to(dev).float()[None]; nx = meta["tok"][o + 1:o + P].long().to(dev)[None]; lm = get_lm().float(); ps = []
        with torch.no_grad():
            for m in e.members:
                s.lh.set_active(m); out = s.lh.head(nx, [f])[0, -n:]; ps.append(F.linear(out, lm).float().softmax(-1))
        s.lh.set_active(-1); M = len(ps); top = torch.stack([p.argmax(-1) for p in ps])
        dis = np.mean([(top[i] != top[j]).float().mean().item() for i in range(M) for j in range(i + 1, M)])
        ent = lambda p: -(p * (p + 1e-12).log()).sum(-1)
        js = (ent(torch.stack(ps).mean(0)) - torch.stack([ent(p) for p in ps]).mean(0)).mean().item()
        s.nov_cost += M * (2 * s.flops.pb * T + 2 * LM_PARAMS * n); return float(dis), float(js)

    def spawn_expert(s, parent, z, post_src):
        if parent is None: members = [s.lh.add_expert() for _ in range(s.M)]
        else: members = [s.lh.add_expert(src=m) for m in parent.members]
        # all-new members of a fresh (trunk) expert start identical: copy member 0's A (same init) so they only differ through training
        if parent is None and s.M > 1:
            for m in members[1:]:
                s.lh.load_state(m, s.lh.get_state(members[0]))
        e = Expert(len(s.E), members, z.copy(), post_src.copy() if post_src is not None else NormalPost(s.a.post_s0, 1e-4)); s.E.append(e); return e

    def thr(s, e, q):
        h = e.nov[-500:]; return np.quantile(h, q) if len(h) >= s.a.nov_min_hist else np.inf

    def route(s, items, regs, embs):
        a = s.a; out = []
        for it, emb in zip(items, embs):
            z = (emb - s.mu) / s.sd; d_ = D(-1)
            if s.E:
                C = np.stack([e.c for e in s.E]); dist = np.linalg.norm(C - z, axis=1) / math.sqrt(len(z)); j = int(dist.argmin()); near = s.E[j]; dmin = float(dist[j])
            else: near, dmin = None, float("inf")
            nov = js = np.nan
            if s.bs and near is not None: nov, js = s.novelty(near, it)
            fl_trig = s.rng.random() < min(1.0, dmin / a.f) if near is not None else True
            bs_trig = bool(near is not None and s.bs and nov > s.thr(near, a.nov_q_spawn))
            sp = near is None or (len(s.E) < a.kmax and {"fl": fl_trig, "bs": bs_trig, "fl_or_bs": fl_trig or bs_trig}[s.spawn_mode])
            reason = "init" if near is None else ("fl" if fl_trig and s.spawn_mode in ("fl", "fl_or_bs") else "bs")
            fb_nov = bool(near is not None and s.bs and nov > s.thr(near, a.nov_q_fb))
            if near is not None: near.nov.append(nov) if s.bs else None
            if sp:
                new = s.spawn_expert(near, z, near.post if near is not None else None); s.spawn_events.append(dict(req=None, parent=-1 if near is None else near.eid, new=new.eid, d=dmin, reason=reason, nov=nov))
                d_["spawn"] = 1; d_["spawn_idx"] = len(s.spawn_events) - 1; tgt = new
            else:
                near.n += 1
                if a.warmup == 0 or near.n <= a.warmup: near.c += (z - near.c) / near.n   # pre-declared centroid warm-up: centroid frozen after its first `warmup` routed requests
                tgt = near
            p = tgt.post.p_pos(); fb = (p < a.fb_thr) or (fb_nov and not sp)
            mem = int(s.rng.integers(len(tgt.members))) if s.bs else 0
            d_.update(near=tgt.eid, expert=tgt.eid, nov=nov, js=js, p=p, fallback=int(fb), member=mem, serve=-1 if fb else tgt.members[mem], dist=dmin)
            out.append(d_)
        return out

    def update(s, items, regs, embs, dec):
        a = s.a
        if not s.E: return
        cand = [e for e in s.E]; n = len(items)
        s.flops.add_fullinfo(items, 1 + sum(len(e.members) for e in cand))
        Lt = seq_losses(s.lh, -1, items, a.micro); Le = np.stack([np.mean([seq_losses(s.lh, m, items, a.micro) for m in e.members], 0) for e in cand])   # [E, n]
        near = np.array([d["near"] for d in dec]); assign = {}
        for r in range(n):
            b = int(Le[:, r].argmin()); k = b if Le[b, r] < Lt[r] else int(near[r]); assign.setdefault(k, []).append(r)
        for e in cand:
            e.post.decay(a.post_decay); m = near == e.eid
            if m.any(): e.post.add((Lt[m] - Le[e.eid][m]) / np.maximum(Lt[m], 1e-8))
        for k, rows in assign.items():
            e = s.E[k]; its = [items[r] for r in rows]
            for mi, m in enumerate(e.members):
                if s.bs:
                    w = s.rng.poisson(1.0, len(its)); its_m = [it for it, c in zip(its, w) for _ in range(int(c))]
                    if not its_m: continue
                else: its_m = its
                s.train_on(m, its_m)
        s.extra["n_experts"] = len(s.E)
        for d in dec: d["assigned"] = -1
        for k, rows in assign.items():
            for r in rows: dec[r]["assigned"] = k


ARMS = {"FROZEN": lambda a: Frozen(a), "SINGLE": lambda a: Single(a), "SINGLE+R": lambda a: Single(a, True), "SINGLE-wide+R": lambda a: Single(a, True, a.wide_mult),
        "MoE-oracle": lambda a: Oracle(a), "OFFLINE-MT": lambda a: OfflineMT(a), "HEDGE-SEL": lambda a: HedgeSel(a), "MoE-FL": lambda a: MoEFL(a), "MoE-FL-BS": lambda a: MoEFL(a, True)}


# ------------------------------------------------------------------ run
def tree_cost_per_request(tau_tree, nresp):
    """Estimated serving FLOPs of the tree draft for a request (head forwards: internal non-root nodes + tau prefix tokens per cycle; top-k on 26 outputs)."""
    n_int = sum(1 for p, cs in sim.TREE.children.items() if cs and len(p) > 0); n_nodes = len(sim.TREE.paths) + 1
    return lambda pb: (nresp / max(tau_tree, 1.0)) * ((n_int + tau_tree) * 2 * pb + n_nodes * 2 * LM_PARAMS)


KM = None


def run_arm(a, arm, items, regs, seg_id, meta, mu, sd):
    n = len(items); B = a.batch; arm.mu, arm.sd = mu, sd; arm.km = KM; t0 = time.time(); R = {k: [] for k in ["tree", "chain", "ns", "serve", "expert", "member", "near", "spawn", "fallback", "nov", "js", "p", "assigned"]}
    bt = []; tree_cost = 0.0; resp_tok = 0
    for b0 in range(0, n, B):
        its, rg = items[b0:b0 + B], regs[b0:b0 + B]; ts = time.time()
        embs = embed_items(its); dec = arm.route(its, rg, embs)
        for d in dec:
            if d["spawn"]: arm.spawn_events[d["spawn_idx"]]["req"] = b0 + dec.index(d)
        tr, ch, ns = score_items(arm.lh, [d["serve"] for d in dec], its, a.stride, True); t_sc = time.time() - ts; tu = time.time()
        arm.update(its, rg, embs, dec); t_up = time.time() - tu
        for j, d in enumerate(dec):
            R["tree"].append(tr[j]); R["chain"].append(ch[j]); R["ns"].append(ns[j])
            for k in ["serve", "expert", "member", "near", "spawn", "fallback", "nov", "js", "p"]: R[k].append(d[k])
            R["assigned"].append(d.get("assigned", -1)); tree_cost += tree_cost_per_request(tr[j], nresp1(its[j]))(arm.lh.n_base_params()); resp_tok += nresp1(its[j])
        gc.collect(); torch.cuda.empty_cache()   # (fix) sim.run_seq's recursive closure forms a reference cycle holding GPU tensors until gc runs: ~0.4 GB/batch leaked -> OOM after ~30 batches
        bt.append(dict(batch=b0 // B, t_route_score=t_sc, t_update=t_up, t_total=time.time() - ts, n_experts=arm.extra.get("n_experts", 0)))
        print(f"  [{arm.name}] batch {b0 // B + 1}/{math.ceil(n / B)} tau_tree={np.nanmean(tr):.3f} tau_chain={np.nanmean(ch):.3f} score {t_sc:.1f}s update {t_up:.1f}s experts={arm.extra.get('n_experts', '-')} gpu_alloc={torch.cuda.memory_allocated() / 2**30:.2f}G", flush=True)
    out = {k: np.array(v) for k, v in R.items()}; out["seg_id"] = seg_id; out["regime"] = np.array(regs); out["pid"] = np.array([i for _, i in items]); out["split"] = np.array([s for s, _ in items])
    sm = dict(arm=arm.name, wall=time.time() - t0, batches=bt, sec_per_batch=float(np.mean([x["t_total"] for x in bt])), tau_tree=float(np.nanmean(out["tree"])), tau_chain=float(np.nanmean(out["chain"])),
              train_flops=arm.flops.train, fullinfo_flops=arm.flops.fullinfo, flops_per_served_token=(arm.flops.train + arm.flops.fullinfo) / resp_tok, served_resp_tokens=resp_tok,
              spawn_events=arm.spawn_events, n_experts_final=len(getattr(arm, "E", [])) or len(getattr(getattr(arm, "lh", None), "lins", {}) and range(arm.lh.n)), extra=arm.extra)
    segs = []
    for si, m in enumerate(meta):
        msk = seg_id == si; segs.append(dict(seg=si, regime=m["regime"], pass_=m["pass_"], n=int(msk.sum()), tau_tree=float(np.nanmean(out["tree"][msk])), tau_chain=float(np.nanmean(out["chain"][msk]))))
    sm["segments"] = segs
    if isinstance(arm, MoEFL) and arm.bs:
        nov = out["nov"]; ex = dict(novelty_flops=arm.nov_cost, tree_serving_flops=tree_cost, novelty_pass_total_vs_tree=arm.nov_cost / tree_cost,
                                    novelty_pass_extra_vs_tree=arm.nov_cost * (arm.M - 1) / arm.M / tree_cost, M=arm.M,
                                    note="total = M member prompt passes + top-1 on last 32 positions; extra = (M-1)/M of it (serving member's prompt pass is the normal prefill)")
        tr = []   # novelty around segment boundaries: 10 requests before / after
        for si in range(1, len(meta)):
            b = int(np.where(seg_id == si)[0][0]); lo = max(0, b - 10); w = nov[lo:b + 10]
            tr.append(dict(boundary_req=b, new_regime=meta[si]["regime"], prev_regime=meta[si - 1]["regime"], trace=np.round(w, 3).tolist(), offsets=list(range(lo - b, lo - b + len(w))),
                           mean_before=float(np.nanmean(nov[lo:b])) if b - lo else None, mean_after=float(np.nanmean(nov[b:b + 10])), spawns_after=int(out["spawn"][b:b + 10].sum()), fallbacks_after=int(out["fallback"][b:b + 10].sum())))
        ex["novelty_boundaries"] = tr
        ex["novelty_mean_within"] = float(np.nanmean(nov)); ex["js_mean"] = float(np.nanmean(out["js"])); sm["bs"] = ex
    if getattr(arm, "E", None) is not None and len(arm.E):
        lab = sorted(set(regs)); ne = out["near"]; M_ = np.zeros((len(lab), int(ne.max()) + 1))
        for r, k in zip(regs, ne): M_[lab.index(r), int(k)] += 1
        pj = M_ / M_.sum(); pr, pk = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True); nz = pj > 0
        sm["MI_regime_expert"] = float((pj[nz] * np.log(pj[nz] / (pr @ pk)[nz])).sum()); sm["H_regime"] = float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum())
    elif isinstance(arm, Oracle): sm["MI_regime_expert"] = sm["H_regime"] = None
    return out, sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--init", default="T1k12"); ap.add_argument("--arms", default="FROZEN,SINGLE,SINGLE+R,MoE-oracle,MoE-FL,MoE-FL-BS")
    ap.add_argument("--stream", default="A", help="A | B | json:<file> | segments:split:count,split:count"); ap.add_argument("--regimes-map", default=None, help='JSON {regime: stream split}')
    ap.add_argument("--order", default=None); ap.add_argument("--seg", type=int, default=200); ap.add_argument("--passes", type=int, default=2); ap.add_argument("--total", type=int, default=2800)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--batch", type=int, default=50); ap.add_argument("--max-requests", type=int, default=None)
    ap.add_argument("--rank", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps-per-batch", type=int, default=4); ap.add_argument("--micro", type=int, default=4096)
    ap.add_argument("--replay-tokens", type=int, default=14000); ap.add_argument("--wide-mult", type=int, default=4); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=10); ap.add_argument("--f", type=float, default=3.0); ap.add_argument("--fb-thr", type=float, default=0.8)
    ap.add_argument("--post-decay", type=float, default=0.95); ap.add_argument("--post-s0", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=0, help="0 = off; N = freeze an expert's centroid after its first N routed requests (pre-declared collapse fix)")
    ap.add_argument("--restrict-stream", type=int, default=0, help="N>0: stream pools = first N exact prompts of each stream split (E11 leakage rule)")
    ap.add_argument("--norm-offline", type=int, default=0, help="N>0: embedding mu/sd from offline prompts (not the first N exact) of the --norm-splits (train pools)")
    ap.add_argument("--mt-tag", default="main", help="E11a tag whose MT LoRA is OFFLINE-MT"); ap.add_argument("--eta", type=float, default=10.0, help="HEDGE-SEL learning rate"); ap.add_argument("--hedge-k", type=int, default=7)
    ap.add_argument("--members", type=int, default=3); ap.add_argument("--spawn", default="fl_or_bs", choices=["fl", "bs", "fl_or_bs"])
    ap.add_argument("--nov-q-spawn", type=float, default=0.95); ap.add_argument("--nov-q-fb", type=float, default=0.90); ap.add_argument("--nov-min-hist", type=int, default=10)
    ap.add_argument("--norm-splits", default=None, help="comma list of splits whose prompts give the embedding mean/std (default: the stream's splits)"); ap.add_argument("--norm-n", type=int, default=300)
    ap.add_argument("--unit-check", action="store_true"); ap.add_argument("--unit-n", type=int, default=4)
    a = ap.parse_args(); a.post_s0 = a.post_s0; torch.backends.cuda.matmul.allow_tf32 = False
    if a.unit_check: sys.exit(0 if unit_check(a) else 1)
    # stream
    if a.stream.startswith("segments:"):
        segs = [dict(split=x.split(":")[0], count=int(x.split(":")[1])) for x in a.stream[9:].split(",")]
    elif a.stream.startswith("json:"): segs = json.load(open(a.stream[5:]))
    else:
        rm = json.loads(a.regimes_map); order = a.order.split(",") if a.order else list(rm)
        segs = build_stream_A(rm, order, a.seg, a.passes, a.seed) if a.stream == "A" else build_stream_B(rm, order, a.total, a.seed, seg=a.seg)
    if a.restrict_stream:
        for sp in {x["split"] for x in segs}: RESTRICT[sp] = stream_pids(sp, a.restrict_stream)
    items, regs, seg_id, meta = expand_segments(segs, a.seed)
    if a.stream == "B": seg_id = np.arange(len(items)) // a.seg; meta = [dict(split="mix", regime=f"block{i}", n=int((seg_id == i).sum()), pass_=1) for i in range(seg_id.max() + 1)]
    if a.max_requests: items, regs, seg_id = items[:a.max_requests], regs[:a.max_requests], seg_id[:a.max_requests]
    print(f"[E11b {a.tag}] stream: {len(items)} requests, {len(meta)} segments: {[(m['regime'], m['n']) for m in meta][:12]}", flush=True)
    ns_ = a.norm_splits.split(",") if a.norm_splits else sorted({s for s, _ in items}); rng = np.random.default_rng(0); nm_items = []
    for sp in ns_:
        if a.norm_offline:
            pool = [i for _, i in offline_items(sp, a.norm_offline)]; nm_items += [(sp, int(i)) for i in rng.choice(pool, min(a.norm_n, len(pool)), replace=False)]
        else:
            ln = len(e3.split(sp).meta["len"]); nm_items += [(sp, int(i)) for i in rng.choice(ln, min(a.norm_n, ln), replace=False)]
    E_ = embed_items(nm_items); mu, sd = E_.mean(0), E_.std(0) + 1e-6
    global KM; zz = (E_ - mu) / sd; kr = np.random.default_rng(0); KM = zz[kr.choice(len(zz), a.hedge_k, replace=False)]
    for _ in range(50): KM = np.stack([zz[((zz[:, None] - KM[None]) ** 2).sum(-1).argmin(1) == c].mean(0) if (((zz[:, None] - KM[None]) ** 2).sum(-1).argmin(1) == c).any() else KM[c] for c in range(a.hedge_k)])
    z = (embed_items(items[:min(len(items), 150)]) - mu) / sd; dd = np.linalg.norm(z[:, None] - z[None], axis=-1) / math.sqrt(z.shape[1]); rr = np.array(regs[:len(z)])
    same = rr[:, None] == rr[None]; print(f"[embed] pairwise dist (first {len(z)} reqs): within-regime mean {dd[same & (dd > 0)].mean():.3f}, between-regime mean {dd[~same].mean():.3f}; f={a.f}", flush=True)
    summ = {}; outp = os.path.join(RES, f"e11b_{a.tag}.json")
    for nm in a.arms.split(","):
        arm = ARMS[nm](a); torch.manual_seed(a.seed); print(f"[E11b {a.tag}] === {nm} ===", flush=True)
        out, sm = run_arm(a, arm, items, regs, seg_id, meta, mu, sd)
        np.savez(os.path.join(RES, f"e11b_{a.tag}_{nm.replace('+', 'R')}.npz"), **out); summ[nm] = sm
        print(f"[E11b {a.tag}] {nm}: tau_tree={sm['tau_tree']:.4f} tau_chain={sm['tau_chain']:.4f} sec/batch={sm['sec_per_batch']:.1f} segs(tree)={[round(s['tau_tree'], 3) for s in sm['segments']]}", flush=True)
        json.dump(dict(args=vars(a), arms=summ), open(outp, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        del arm; gc.collect(); torch.cuda.empty_cache()


def unit_check(a):
    """FROZEN tau (merged-none head via LoraHead, and expert with B=0 merged) == plain e6_sim tau for T1-12k on a few sequences, exactly."""
    lm = get_lm().float(); plain = load_trunk(a.init); items = exact_items("gsm_test")[:a.unit_n]; ok = True
    lh = LoraHead(load_trunk(a.init), r=8, K=1); lh.head.eval()
    ref = e6npz = None
    p = os.path.join(RES, "e9_T1k12_gsm_test.npz"); e6 = np.load(p) if os.path.exists(p) else None
    for it in items:
        t0 = sim.__dict__  # noqa
        tr0, ch0, n0 = __import__("e11a_train").score_item(plain, lm, it, 1, True)
        r1 = score_items(lh, [-1], [it], 1, True); r2 = score_items(lh, [0], [it], 1, True); tr1, ch1, tr2, ch2 = r1[0][0], r1[1][0], r2[0][0], r2[1][0]
        msg = f"[unit] gsm_test pid {it[1]}: plain e6 tree/chain={tr0:.6f}/{ch0:.6f}  LoraHead(-1)={tr1:.6f}/{ch1:.6f}  LoraHead(B=0 merged)={tr2:.6f}/{ch2:.6f}"
        if e6 is not None:
            m = e6["pid"] == it[1]; msg += f"  stored e9 npz={e6['tau_tree'][m].mean():.6f}/{e6['tau_chain'][m].mean():.6f}"; ok &= abs(e6["tau_tree"][m].mean() - tr1) < 1e-9 and abs(e6["tau_chain"][m].mean() - ch1) < 1e-9
        print(msg); ok &= (tr0 == tr1 == tr2) and (ch0 == ch1 == ch2)
    print("[unit-check FROZEN==e6_sim]", "PASS" if ok else "FAIL"); return ok


if __name__ == "__main__":
    main()
