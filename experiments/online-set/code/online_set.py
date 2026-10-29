"""Online draft heads on the GSM8K -> Spider stream: serve a set vs. merge vs. one head.

One arm per job. Every arm starts from the shared warm-up head and replays the same
stream (the target-greedy text of run_switch_v2A_fix, 100 rounds of 40 prompts), with the
v2 recipe: 5 epochs per round, batch 4, fresh AdamW per round with a 10% linear ramp,
EAGLE loss (feature SmoothL1 + 0.1 soft CE), no hidden-state noise.

Arms:
  set       3 heads, own shuffle seeds, never interact; served together as a set
  merge     3 heads, own shuffle seeds; after each round all heads are replaced by their
            weight average (merge-and-recopy, the interaction in upstream pipeline_hedge.py,
            with uniform instead of Hedge weights)
  single    1 head
  single3x  1 head trained 3x the epochs per round (equal training compute to a 3-head arm)
  routed    3 heads, verification-routed training (METHOD.md): each token's full loss goes to
            the head whose distinct tree slot holds the target's token; if none does, to the
            head with the lowest recent win share (explorer); the other heads get weight alpha
  hedge     Ens-EAGLE (upstream pipeline_ens.py) with our training code: 3 heads at learning
            rates lr, 2lr, 4lr (paper B.10: 3e-5, 6e-5, 1.2e-4) train independently; the served
            head is their weight average with Hedge weights softmax(-eps * cumulative training
            loss); probe saves the served head first, then the 3 heads. --hedge-loss online
            weights by each head's 1 - top-1 on the round before it trains on it, and
            --hedge-share adds fixed share so the weights can move after a shift
  complement 1 head trained to complement a free lookup drafter (prompt lookup over the context):
            positions where lookup's first candidate is the target's token get loss weight
            --look-weight (default 1 = normal training); see experiments/lookup-overlap
  labeled   one head per domain plus one (TAPS/MetaSD-style reference for a mixed stream): head k
            trains on the round's rows of domain k only (--domains order), the last head on all
            rows (= single, same seed). Served by label: the request's domain head

--head-layers N (N > 1) gives every head N decoder layers instead of EAGLE-1's one: layer 0
and fc come from the warm-up head, the extra layers start with zero output projections
(o_proj, down_proj), so the deeper head starts as exactly the warm-up head's function. With
`single`, the equal-capacity baseline for `labeled` (N = D heads' parameters).

Mixed streams (make_mixed.py) carry a "domain" field per row (names in --domains); routed
then also logs win shares per domain. --pick-order confidence lets the most confident head take its slot first
(random tie-break), so identical heads start symmetric; the default keeps head order.

Each round:
  1. score the round's chunk BEFORE training on it (prequential, unseen text):
     per head top-1/top-3; for 3-head arms, distinct-slot set coverage (head k takes its
     best token not already taken), i.e. 3 tree slots, vs one head's own top-3
  2. train on the chunk (and merge, for the merge arm)
  3. score the fixed held-out probe (200 GSM8K + 200 Spider prompts) and save per-position
     top-3 tokens and q(y*) per head -> churn, forgetting, homogenization metrics offline

Run from upstream/EAGLE with implementation/rashomon on PYTHONPATH.
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eagle.model.cnets import Model
from eagle.model.configs import EConfig
from measure_round import load_head_state_dict, load_lm_head
from lookup_overlap import lookup_candidates
from train_joint import GRAD_CLIP, P_W, V_W, encode, run_heads, target_batch

ARMS = {"set": (3, 1, False), "merge": (3, 1, True), "single": (1, 1, False), "single3x": (1, 3, False),
        "routed": (3, 1, False), "hedge": (3, 1, False),
        "labeled": (3, 1, False), "complement": (1, 1, False)}


# ---------------------------------------------------------------- cached target outputs

@torch.no_grad()
def cache_samples(base, samples, device, pad_id, keep_logits, dom=None, lookup=False):
    """Run the target once per sample; keep what heads need (fp16 to save memory).
    dom: optional per-sample domain index, kept so batches can report per-domain stats."""
    out = []
    for i, s in enumerate(samples):
        tb = target_batch(base, [s], device, pad_id)
        c = dict(hidden=tb["hidden"][0].half(), head_ids=tb["head_ids"][0], sel=tb["sel"][0], y=tb["y"],
                 target=tb["target"].half())
        if keep_logits:
            c["t_logp"] = tb["t_logp"].half()
        if dom is not None:
            c["dom"] = dom[i]
        if lookup:                       # lookup's first candidate at each scored position j (context to x_{j+1})
            cand = lookup_candidates(s[0].tolist(), k=1)
            js = tb["sel"][0].nonzero().squeeze(-1).tolist()
            c["look"] = torch.tensor([cand[j + 1][0] if cand[j + 1] else -1 for j in js], device=device)
        out.append(c)
        del tb
    return out


def assemble(cached):
    """Pad cached samples into one batch; per-sample selections concatenate in row order."""
    L = max(c["hidden"].shape[0] for c in cached)
    B, D = len(cached), cached[0]["hidden"].shape[1]
    dev = cached[0]["hidden"].device
    hidden = torch.zeros(B, L, D, dtype=torch.float16, device=dev)
    head_ids = torch.zeros(B, L, dtype=torch.long, device=dev)
    attn = torch.zeros(B, L, dtype=torch.long, device=dev)
    sel = torch.zeros(B, L, dtype=torch.bool, device=dev)
    for b, c in enumerate(cached):
        n = c["hidden"].shape[0]
        hidden[b, :n], head_ids[b, :n], attn[b, :n], sel[b, :n] = c["hidden"], c["head_ids"], 1, c["sel"]
    tb = dict(hidden=hidden, head_ids=head_ids, attn=attn, sel=sel, y=torch.cat([c["y"] for c in cached]))
    if "target" in cached[0]:
        tb["target"] = torch.cat([c["target"] for c in cached]).float()
    if "t_logp" in cached[0]:
        tb["t_logp"] = torch.cat([c["t_logp"] for c in cached]).float()
    if "look" in cached[0]:
        tb["look"] = torch.cat([c["look"] for c in cached])
    if "dom" in cached[0]:
        tb["dom"] = torch.cat([torch.full((int(c["sel"].sum()),), c["dom"], dtype=torch.long, device=dev)
                               for c in cached])
    return tb


# ---------------------------------------------------------------- scoring

@torch.no_grad()
def top3(heads, lm_head, cached, bs=8):
    """Per head: top-3 tokens [H, P, 3] and q(y*) [H, P]; plus y [P]."""
    for h in heads:
        h.eval()
    tops, qys, ys = [], [], []
    for s in range(0, len(cached), bs):
        tb = assemble(cached[s:s + bs])
        _, logps = run_heads(heads, lm_head, tb)
        tops.append(torch.stack([lp.topk(3, -1).indices for lp in logps]))
        qys.append(torch.stack([lp.gather(-1, tb["y"][:, None]).squeeze(-1).exp() for lp in logps]))
        ys.append(tb["y"])
        del tb, logps
    for h in heads:
        h.train()
    return torch.cat(tops, 1), torch.cat(qys, 1), torch.cat(ys)


def distinct_cover(tops, y):
    """Head k takes its best token not already taken; share of positions where some pick is y."""
    return (distinct_picks(tops) == y[None]).any(0).float().mean().item()


def chunk_metrics(tops, y):
    hit = tops == y[None, :, None]                      # [H, P, 3]
    m = {f"head{k+1}_top1": hit[k, :, 0].float().mean().item() for k in range(tops.shape[0])}
    m.update({f"head{k+1}_top3": hit[k].any(-1).float().mean().item() for k in range(tops.shape[0])})
    m["best_head_top1"] = max(m[f"head{k+1}_top1"] for k in range(tops.shape[0]))
    m["best_head_top3"] = max(m[f"head{k+1}_top3"] for k in range(tops.shape[0]))
    if tops.shape[0] > 1:
        m["cover_top1"] = hit[:, :, 0].any(0).float().mean().item()
        m["cover_distinct"] = distinct_cover(tops, y)
    return m


# ---------------------------------------------------------------- training

def train_round(head, cached, lm_head, lr, epochs, bs, seed, warmup_ratio, look_weight=1.0):
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95))
    steps = math.ceil(len(cached) / bs) * epochs
    ramp = max(1, round(warmup_ratio * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / ramp))
    total = 0.0
    for _ in range(epochs):
        order = rng.sample(range(len(cached)), len(cached))
        for s in range(0, len(order), bs):
            tb = assemble([cached[i] for i in order[s:s + bs]])
            feats, logps = run_heads([head], lm_head, tb)
            if "look" in tb and look_weight != 1.0:     # down-weight tokens lookup already gets
                w = torch.where(tb["look"] == tb["y"], look_weight, 1.0)
                ploss = -((tb["t_logp"].exp() * logps[0]).sum(-1) * w).sum() / w.sum().clamp(min=1e-6)
                vloss = (F.smooth_l1_loss(feats[0], tb["target"], reduction="none").mean(-1) * w).sum() \
                    / w.sum().clamp(min=1e-6)
            else:
                ploss = -(tb["t_logp"].exp() * logps[0]).sum(-1).mean()
                vloss = F.smooth_l1_loss(feats[0], tb["target"], reduction="none").mean(-1).mean()
            loss = V_W * vloss + P_W * ploss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(head.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            total += loss.item()
            del tb, feats, logps, loss
    return total / steps


def distinct_picks(tops, conf=None):
    """tops [H, P, 3] -> picks [H, P]: each head's best token not already picked by an earlier head.
    Heads pick in index order, or per position in descending conf [H, P] when given."""
    if conf is None:
        picks = []
        for k in range(tops.shape[0]):
            free = torch.ones_like(tops[k], dtype=torch.bool)
            for p in picks:
                free &= tops[k] != p[:, None]
            picks.append(tops[k].gather(-1, free.float().argmax(-1, keepdim=True)).squeeze(-1))
        return torch.stack(picks)
    H, P, _ = tops.shape
    order = conf.argsort(0, descending=True)                # [H, P]: rank r -> head
    cols = torch.arange(P, device=tops.device)
    picks, taken = torch.empty(H, P, dtype=tops.dtype, device=tops.device), []
    for r in range(H):
        cand = tops[order[r], cols]                          # [P, 3]
        free = torch.ones_like(cand, dtype=torch.bool)
        for p in taken:
            free &= cand != p[:, None]
        pick = cand.gather(-1, free.float().argmax(-1, keepdim=True)).squeeze(-1)
        picks[order[r], cols] = pick
        taken.append(pick)
    return picks


def train_routed(heads, cached, lm_head, lr, epochs, bs, seed, warmup_ratio, alpha, share, decay,
                 pick_order="index", domains=()):
    """All heads see the same batches; each position's weight is 1 for the routed head, alpha
    for the rest. share: running win share per head (updated in place)."""
    n = len(heads)
    rng = random.Random(seed)
    gen = torch.Generator(device=cached[0]["hidden"].device).manual_seed(seed)
    opts = [torch.optim.AdamW([p for p in h.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95))
            for h in heads]
    steps = math.ceil(len(cached) / bs) * epochs
    ramp = max(1, round(warmup_ratio * steps))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1.0, (s + 1) / ramp)) for o in opts]
    stats = {"loss": [0.0] * n, "won": [0.0] * n, "explored": [0.0] * n, "miss": 0.0, "positions": 0.0,
             "won_dom": [[0.0] * n for _ in domains], "dom_positions": [0.0] * len(domains)}
    for _ in range(epochs):
        order = rng.sample(range(len(cached)), len(cached))
        for s in range(0, len(order), bs):
            tb = assemble([cached[i] for i in order[s:s + bs]])
            feats, logps = run_heads(heads, lm_head, tb)
            y = tb["y"]
            with torch.no_grad():
                top = [lp.topk(3, -1) for lp in logps]
                conf = None
                if pick_order == "confidence":
                    conf = torch.stack([t.values[:, 0] for t in top])
                    conf = conf + 1e-6 * torch.rand(conf.shape, generator=gen, device=conf.device)
                picks = distinct_picks(torch.stack([t.indices for t in top]), conf)
                won = picks == y[None]                                     # [H, P], at most one True per column
                miss = ~won.any(0)
                explorer = int(torch.tensor(share).argmin())
                route = torch.where(miss, torch.full_like(y, explorer), won.float().argmax(0))
                frac = won.float().mean(1).tolist()
                for k in range(n):
                    share[k] = decay * share[k] + (1 - decay) * frac[k]
                    stats["won"][k] += won[k].sum().item()
                    stats["explored"][k] += (miss & (route == k)).sum().item()
                stats["miss"] += miss.sum().item()
                stats["positions"] += y.numel()
                if "dom" in tb:
                    for d in range(len(domains)):
                        m = tb["dom"] == d
                        for k in range(n):
                            stats["won_dom"][d][k] += (won[k] & m).sum().item()
                        stats["dom_positions"][d] += m.sum().item()
            t_p = tb["t_logp"].exp()
            for k, (h, o, sc) in enumerate(zip(heads, opts, scheds)):
                w = torch.where(route == k, 1.0, alpha)
                ploss = -((t_p * logps[k]).sum(-1) * w).sum() / w.sum()
                vloss = (F.smooth_l1_loss(feats[k], tb["target"], reduction="none").mean(-1) * w).sum() / w.sum()
                loss = V_W * vloss + P_W * ploss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss {loss.item()}")
                o.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_value_(h.parameters(), GRAD_CLIP)
                o.step()
                sc.step()
                stats["loss"][k] += loss.item() / steps
            del tb, feats, logps, t_p
    P = max(stats["positions"], 1)
    out = {}
    for d, name in enumerate(domains):
        if stats["dom_positions"][d]:
            out[f"won_share_{name}"] = [w / stats["dom_positions"][d] for w in stats["won_dom"][d]]
    return {**out, "loss": stats["loss"], "won_share": [w / P for w in stats["won"]],
            "explored_share": [e / P for e in stats["explored"]], "miss_share": stats["miss"] / P,
            "running_share": list(share)}


def hedge_update(w, losses, eps, share):
    """One Hedge step, w * exp(-eps * loss) renormalized, then fixed share: mix in `share` of uniform.
    With share 0 this equals softmax(-eps * cumulative loss)."""
    w = torch.tensor(w, dtype=torch.float64) * torch.exp(-eps * torch.tensor(losses, dtype=torch.float64))
    w = w / w.sum()
    return ((1 - share) * w + share / len(w)).tolist()


@torch.no_grad()
def merge_heads(heads, weights=None, into=None):
    """Weighted average of the heads' weights, loaded into `into` (default: every head)."""
    weights = weights if weights is not None else [1.0 / len(heads)] * len(heads)
    sds = [h.state_dict() for h in heads]
    avg = {k: sum(w * sd[k].float() for w, sd in zip(weights, sds)) for k in sds[0]}
    for h in (into if into is not None else heads):
        h.load_state_dict({k: v.to(h.state_dict()[k].dtype) for k, v in avg.items()})


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--warmup-ckpt", required=True)
    ap.add_argument("--chunk-dir", required=True, help="stream chunks with chunk_XXX_with_assist.jsonl")
    ap.add_argument("--probe", required=True, help="probe.jsonl from make_probe.py")
    ap.add_argument("--config-path", default="config/config.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=5, help="per round, before the arm's multiplier")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--seed-offset", type=int, default=0, help="change to run another seed of the same arm")
    ap.add_argument("--alpha", type=float, default=0.1, help="routed: weight for heads that don't own a token")
    ap.add_argument("--share-decay", type=float, default=0.99, help="routed: running win-share decay per step")
    ap.add_argument("--hedge-eps", type=float, default=10.0, help="hedge: epsilon (paper B.10: 10)")
    ap.add_argument("--hedge-lr-mult", type=float, default=2.0,
                    help="hedge: head k trains at lr * mult**k (paper: 2); 1 = heads differ only in data order")
    ap.add_argument("--hedge-loss", default="train", choices=["train", "online"],
                    help="hedge: train = mean training loss on the round (paper B.10); online = 1 - top-1 on "
                         "the round before training on it (Hedge's f_t(w_t), bounded in [0, 1])")
    ap.add_argument("--hedge-share", type=float, default=0.0,
                    help="hedge: fixed share, mix this much of uniform into the weights each round so they "
                         "can move after a shift (0 = plain Hedge)")
    ap.add_argument("--hedge-heads", type=int, default=3, help="hedge: number of heads (learning rates)")
    ap.add_argument("--look-weight", type=float, default=1.0,
                    help="complement: loss weight on tokens lookup's first candidate gets")
    ap.add_argument("--head-layers", type=int, default=1, help="decoder layers per head (EAGLE-1: 1)")
    ap.add_argument("--domains", default="gsm8k,spider",
                    help="mixed stream: domain names in order (labeled: one head each, then one on all)")
    ap.add_argument("--pick-order", default="index", choices=["index", "confidence"],
                    help="routed: which head takes its slot first")
    args = ap.parse_args()

    n_heads, mult, merge = ARMS[args.arm]
    domains = args.domains.split(",")
    if args.arm == "labeled":
        n_heads = len(domains) + 1
    if args.arm == "hedge":
        n_heads = args.hedge_heads
    os.makedirs(os.path.join(args.out_dir, "probe"), exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed_offset)

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).to(device).eval()
    lm_head = load_lm_head(args.base_model_path, device).to(torch.bfloat16)

    config = EConfig.from_pretrained(args.config_path)
    config.num_hidden_layers = args.head_layers
    state = load_head_state_dict(args.warmup_ckpt)
    heads = []
    for _ in range(n_heads):
        h = Model(config, load_emb=False, bias=True)
        missing, unexpected = h.load_state_dict(state, strict=args.head_layers == 1)
        assert not unexpected and all(k.startswith("layers.") and int(k.split(".")[1]) > 0 for k in missing), \
            (missing, unexpected)
        with torch.no_grad():
            for layer in h.layers[1:]:     # zero residual branches: the extra layers start as identity
                for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
                    lin.weight.zero_()
                    if lin.bias is not None:
                        lin.bias.zero_()
        heads.append(h.to(device).train())
    print(f"{n_heads} heads x {sum(p.numel() for p in heads[0].parameters()) / 1e6:.0f}M parameters "
          f"({args.head_layers} layers)", flush=True)

    served = None
    if args.arm == "hedge":
        served = Model(config, load_emb=False, bias=True)
        served.load_state_dict(state, strict=True)
        served = served.to(device).eval()
    lrs = [args.lr * args.hedge_lr_mult ** k for k in range(n_heads)] if args.arm == "hedge" else [args.lr] * n_heads
    hedge_w = [1.0 / n_heads] * n_heads

    with open(args.probe) as f:
        probe_rows = [json.loads(l) for l in f if l.strip()]
    probe_enc, probe_dom = [], []
    for r in probe_rows:
        e = encode([r], tok)
        if e:
            probe_enc += e
            probe_dom.append(r["domain"])
    probe = cache_samples(base, probe_enc, device, pad_id, keep_logits=False)
    dom = np.concatenate([np.full(int(c["sel"].sum()), domains.index(d), dtype=np.int8) for c, d in zip(probe, probe_dom)])
    sample_idx = np.concatenate([np.full(int(c["sel"].sum()), i, dtype=np.int32) for i, c in enumerate(probe)])
    np.savez_compressed(os.path.join(args.out_dir, "probe", "meta.npz"), y=torch.cat([c["y"] for c in probe]).cpu().numpy(),
                        domain=dom, domains=np.array(domains), spider=dom == (domains.index("spider") if "spider" in domains else -1),
                        sample=sample_idx)
    print(f"arm {args.arm}: {n_heads} heads x {args.epochs * mult} epochs/round, merge={merge}; "
          f"probe {len(probe)} samples, {len(dom)} positions; share by domain "
          f"{dict(zip(domains, (np.bincount(dom, minlength=len(domains)) / len(dom)).round(2).tolist()))}", flush=True)

    def save_probe(tag):
        tops, qy, _ = top3(([served] if served is not None else []) + heads, lm_head, probe)
        np.savez_compressed(os.path.join(args.out_dir, "probe", f"{tag}.npz"),
                            top3=tops.cpu().numpy().astype(np.int32), qy=qy.cpu().numpy().astype(np.float16))

    logf = open(os.path.join(args.out_dir, "rounds.jsonl"), "w")
    save_probe("init")
    share = [1.0 / n_heads] * n_heads
    t0 = time.time()
    for t in range(args.rounds):
        with open(os.path.join(args.chunk_dir, f"chunk_{t:03d}_with_assist.jsonl")) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        if "domain" in rows[0]:          # mixed stream: encode per row to keep each sample's domain
            enc, flags = [], []
            for r in rows:
                e = encode([r], tok)
                enc += e
                flags += [domains.index(r["domain"])] * len(e)
            cached = cache_samples(base, enc, device, pad_id, keep_logits=True, dom=flags)
        else:
            cached = cache_samples(base, encode(rows, tok), device, pad_id, keep_logits=True,
                                   lookup=args.arm == "complement")

        if served is not None:          # weights from rounds < t, as in pipeline_ens.py
            w = hedge_w
            merge_heads(heads, w, into=[served])
            served.eval()
        tops, _, y = top3(([served] if served is not None else []) + heads, lm_head, cached)
        rec = {"round": t, "positions": int(y.numel()), **chunk_metrics(tops, y)}
        if served is not None:
            rec["hedge_w"] = w
            rec["online_loss"] = (tops[1:, :, 0] != y[None]).float().mean(1).tolist()   # heads, before training

        if args.arm == "routed":
            rec.update(train_routed(heads, cached, lm_head, args.lr, args.epochs, args.bs,
                                    args.seed_offset * 100000 + t, args.warmup_ratio, args.alpha, share,
                                    args.share_decay, args.pick_order, domains))
        elif args.arm == "labeled":
            if "dom" not in cached[0]:
                raise ValueError("labeled arm needs a mixed stream with a domain field")
            subsets = [[c for c in cached if c["dom"] == d] for d in range(len(domains))] + [cached]
            seed_k = [k + 1 for k in range(len(domains))] + [0]     # the all-rows head gets single's seed
            rec["loss"] = [train_round(h, sub, lm_head, args.lr, args.epochs, args.bs,
                                       (args.seed_offset * 1000 + sk) * 100000 + t, args.warmup_ratio) if sub else None
                           for h, sub, sk in zip(heads, subsets, seed_k)]
        else:
            losses = []
            for k, h in enumerate(heads):
                seed = (args.seed_offset * 1000 + k) * 100000 + t
                losses.append(train_round(h, cached, lm_head, lrs[k], args.epochs * mult, args.bs, seed,
                                          args.warmup_ratio, args.look_weight))
            if served is not None:
                hedge_w = hedge_update(hedge_w, losses if args.hedge_loss == "train" else rec["online_loss"],
                                       args.hedge_eps, args.hedge_share)
            if merge:
                merge_heads(heads)
            rec["loss"] = losses
        rec["elapsed_s"] = round(time.time() - t0)
        if served is not None:          # probe the head that would be served next round
            rec["hedge_w_next"] = hedge_w
            merge_heads(heads, rec["hedge_w_next"], into=[served])
        save_probe(f"round_{t:03d}")
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        del cached
    for k, h in enumerate(heads):
        torch.save({kk: v.to(torch.bfloat16) for kk, v in h.state_dict().items()},
                   os.path.join(args.out_dir, f"h{k+1}_final.bin"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
