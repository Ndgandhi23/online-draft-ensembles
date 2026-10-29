"""Offline joint training of N EAGLE-1 heads with a set-coverage term (lecture 09).

Each head k minimizes upstream's EAGLE loss (v_w * feature SmoothL1 + p_w * soft CE to
the target) on its own shuffled batch. On top of that, the whole set minimizes

    lam * mean_positions[ -log(1 - prod_j (1 - q_j(y*))) ]

over the union of all heads' batches, where y* is the target's greedy token. The
gradient for head k is scaled by how badly the others miss y*, so lam > 0 pushes heads
to cover each other's misses. lam = 0 is the v2 setup: identical heads from one warm-up
checkpoint, differing only by data order.

Every step all heads run on the same union batch, so at lam = 0 the heads still see
exactly their own samples in their own order (the coverage term is the only coupling).

Alignment matches train.py with EAGLE_SHIFT=1: the head is fed (h_j, x_{j+1}) and
predicts h_{j+1}; its distribution lm_head(pred_j) is scored against the target's
distribution lm_head(h_{j+1}). No hidden-state noise (v2 setting).

Data: target-greedy responses (chunk_*_with_assist.jsonl from an earlier online run),
split by chunk into train / val / test.

Run from upstream/EAGLE with implementation/rashomon on PYTHONPATH.
"""

import argparse
import glob
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eagle.model.cnets import Model
from eagle.model.configs import EConfig
from measure_round import conversation_loss_mask, load_head_state_dict, load_lm_head

MAX_LEN = 2048
P_W, V_W = 0.1, 1.0  # upstream train.py
GRAD_CLIP = 0.5


# ---------------------------------------------------------------- data

def load_split(chunk_dir, lo, hi):
    rows = []
    for i in range(lo, hi):
        path = os.path.join(chunk_dir, f"chunk_{i:03d}_with_assist.jsonl")
        with open(path) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def question(row):
    return row["conversations"][0][1].strip()


def encode(rows, tokenizer):
    """Tokenize like train.py; drop rows with no loss positions."""
    out = []
    for r in rows:
        ids = tokenizer(r["prompt"], return_tensors="pt", max_length=MAX_LEN, truncation=True).input_ids[0]
        mask = conversation_loss_mask(ids, r["prompt"], tokenizer)
        # EAGLE_SHIFT=1: last position has no next token
        mask[-1] = 0
        if mask.sum() > 0:
            out.append((ids, mask))
    return out


@torch.no_grad()
def target_batch(base, samples, device, pad_id):
    """Pad samples, run the frozen target once. Returns the tensors every head needs."""
    L = max(ids.shape[0] for ids, _ in samples)
    B = len(samples)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    mask = torch.zeros(B, L)
    attn = torch.zeros(B, L, dtype=torch.long)
    for b, (x, m) in enumerate(samples):
        ids[b, :len(x)] = x
        mask[b, :len(x)] = m
        attn[b, :len(x)] = 1
    ids, mask, attn = ids.to(device), mask.to(device), attn.to(device)
    outs = base(ids, attention_mask=attn, output_hidden_states=True)
    hidden = outs.hidden_states[-1]  # after final norm
    sel = mask.bool()
    sel[:, -1] = False  # position j is scored against the target at j+1
    # target at head position j is (h_{j+1}, logits_{j+1}); keep only scored positions
    nxt = sel.roll(1, dims=1)
    target = hidden[nxt].float()
    t_logits = outs.logits[nxt].float()
    del outs
    head_ids = torch.cat((ids[:, 1:], torch.zeros_like(ids[:, :1])), dim=1)  # (h_j, x_{j+1})
    rows = torch.arange(len(samples), device=device)[:, None].expand_as(sel)[sel]
    return dict(hidden=hidden, head_ids=head_ids, attn=attn, sel=sel, rows=rows, target=target,
                t_logp=F.log_softmax(t_logits, -1), y=t_logits.argmax(-1))


def run_heads(heads, lm_head, tb):
    """Features and log-probs at the scored positions only, [P, D] and [P, V] per head."""
    feats, logps = [], []
    for h in heads:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = h(tb["hidden"], input_ids=tb["head_ids"], attention_mask=tb["attn"])[tb["sel"]]
            logits = lm_head(pred)
        feats.append(pred.float())
        logps.append(F.log_softmax(logits.float(), -1))
    return feats, logps


def coverage_nll(logps, y):
    """mean over scored positions of -log(1 - prod_j (1 - q_j(y)))."""
    log_miss = 0
    for lp in logps:
        q = lp.gather(-1, y[..., None]).squeeze(-1).exp().clamp(max=1 - 1e-6)
        log_miss = log_miss + torch.log1p(-q)
    nll = -torch.log((-torch.expm1(log_miss)).clamp(min=1e-12))  # -log(1 - exp(log_miss))
    return nll.mean()


def margin_coverage_nll(logps, y, tau):
    """Rank-aware coverage: -log(1 - prod_j (1 - sigmoid(margin_j / tau))), where margin_j is
    log q_j(y) minus the best other token's log-prob, so the term rewards y being SOME head's
    top guess rather than just having probability."""
    log_miss = 0
    for lp in logps:
        ly = lp.gather(-1, y[:, None]).squeeze(-1)
        top2 = lp.topk(2, -1)
        other = torch.where(top2.indices[:, 0] == y, top2.values[:, 1], top2.values[:, 0])
        log_miss = log_miss + F.logsigmoid(-(ly - other) / tau)  # log(1 - sigmoid(m/tau))
    nll = -torch.log((-torch.expm1(log_miss)).clamp(min=1e-12))
    return nll.mean()


@torch.no_grad()
def others_wrong(top1, y, k, sequential):
    """[P] bool: every other head's top guess misses y (heads before k only if sequential).
    Head 0 under a sequential loss has no predecessors: all False."""
    others = [j for j in range(len(top1)) if j != k and (not sequential or j < k)]
    if not others:
        return torch.zeros_like(y, dtype=torch.bool)
    return torch.stack([top1[j] != y for j in others]).all(0)


# ---------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(heads, lm_head, base, data, device, pad_id, bs=8, per_row=None):
    """Aggregate metrics; if per_row is a list, also append one dict per sample (for bootstrap over prompts)."""
    for h in heads:
        h.eval()
    n = len(heads)
    acc = {}

    def add(k, v):
        acc[k] = acc.get(k, 0.0) + float(v)

    for s in range(0, len(data), bs):
        tb = target_batch(base, data[s:s + bs], device, pad_id)
        _, logps = run_heads(heads, lm_head, tb)
        y, tp, lp = tb["y"], tb["t_logp"], logps           # [P], [P, V], n x [P, V]
        top9 = [l.topk(9, -1).indices for l in lp]         # n x [P, 9]
        hit = [(t == y[:, None]) for t in top9]            # n x [P, 9]
        add("positions", y.numel())
        for k in range(n):
            for r in (1, 2, 3, 9):
                add(f"head{k+1}_top{r}", hit[k][:, :r].any(-1).sum())
            add(f"head{k+1}_q_y", lp[k].gather(-1, y[:, None]).exp().sum())
            add(f"head{k+1}_kl", (tp.exp() * (tp - lp[k])).sum(-1).sum())
        for r in (1, 2, 3):
            any_r = torch.stack([h[:, :r].any(-1) for h in hit]).any(0)
            add(f"cover_top{r}", any_r.sum())
        top1 = torch.stack([t[:, 0] for t in top9])        # [n, P]
        # distinct slots, as a tree would fill them: head k takes its best token not already taken
        picks = []
        for k in range(n):
            free = torch.ones_like(top9[k], dtype=torch.bool)
            for pk in picks:
                free &= top9[k] != pk[:, None]
            picks.append(top9[k].gather(-1, free.float().argmax(-1, keepdim=True)).squeeze(-1))
        covered = torch.stack([pk == y for pk in picks]).any(0)
        add("cover_distinct", covered.sum())
        if per_row is not None:
            nb = len(data[s:s + bs])
            cnt = lambda v: torch.bincount(tb["rows"], weights=v.float(), minlength=nb).tolist()
            pos = cnt(torch.ones_like(y))
            cd = cnt(covered)
            t1 = [cnt(hit[k][:, 0]) for k in range(n)]
            t3 = [cnt(hit[k][:, :3].any(-1)) for k in range(n)]
            for b in range(nb):
                per_row.append({"positions": int(pos[b]), "cover_distinct": int(cd[b]),
                                "head_top1": [int(t[b]) for t in t1], "head_top3": [int(t[b]) for t in t3]})
        right = top1 == y[None]
        add("all_right", right.all(0).sum())
        add("all_wrong", (~right).all(0).sum())
        # distinct top-1 tokens: the tree width the set actually uses
        add("distinct_top1", sum(len(set(col.tolist())) for col in top1.T))
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if pairs:
            dis = torch.stack([top1[i] != top1[j] for i, j in pairs]).float().mean(0)
        else:  # single head
            dis = torch.zeros_like(y, dtype=torch.float)
        some_wrong = ~right.all(0)
        add("disagree", dis.sum())
        add("disagree_somewrong", dis[some_wrong].sum())
        add("somewrong_positions", some_wrong.sum())
        miss = torch.stack([1 - l.gather(-1, y[:, None]).squeeze(-1).exp() for l in lp]).prod(0)
        add("set_q_y", (1 - miss).sum())

    P = acc["positions"]
    res = {"positions": int(P)}
    for k, v in acc.items():
        if k in ("positions", "somewrong_positions"):
            continue
        den = acc["somewrong_positions"] if k == "disagree_somewrong" else P
        res[k] = v / max(den, 1)
    res["mean_head_top1"] = sum(res[f"head{k+1}_top1"] for k in range(n)) / n
    res["best_head_top1"] = max(res[f"head{k+1}_top1"] for k in range(n))
    # equal-candidate comparison: n heads x top-1 vs the best single head's top-n
    res[f"best_head_top{n}"] = max(res[f"head{k+1}_top{n}"] for k in range(n))
    res["best_head_top9"] = max(res[f"head{k+1}_top9"] for k in range(n))
    for h in heads:
        h.train()
    return res


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--warmup-ckpt", required=True)
    ap.add_argument("--chunk-dir", required=True, help="dir with chunk_XXX_with_assist.jsonl")
    ap.add_argument("--config-path", default="config/config.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--loss", default="coverage",
                    choices=["coverage", "margin", "reweight", "seqreweight", "seqresidual", "mcl"],
                    help="coverage/margin: add lam x set term; reweight: upweight positions the other heads' "
                         "top-1 misses by alpha; seqreweight: same, head k looks only at heads < k; "
                         "seqresidual: head k fits the target with heads < k's top-1 tokens removed; "
                         "mcl: relaxed multiple choice learning, each union position's soft-CE goes to the head with "
                         "the highest q(y*), the others get weight alpha (feature loss stays on own batch)")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--target", default="soft", choices=["soft", "hard"],
                    help="soft: fit the target distribution p (EAGLE); hard: fit the target's greedy token y*")
    ap.add_argument("--anchor", type=float, default=0.0,
                    help="seqresidual: weight of the plain target loss kept on heads k > 0")
    ap.add_argument("--mcl-own", action="store_true",
                    help="mcl: each head's soft-CE only on its own batch (default: on the whole union, 3x the data)")
    ap.add_argument("--union-ce", action="store_true",
                    help="coverage: each head's soft-CE on the whole union batch (control for mcl's extra data); "
                         "feature loss stays on its own batch")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4, help="samples per head per step")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--train-chunks", nargs=2, type=int, default=[0, 80])
    ap.add_argument("--val-chunks", nargs=2, type=int, default=[80, 90])
    ap.add_argument("--test-chunks", nargs=2, type=int, default=[90, 100])
    ap.add_argument("--run-test", action="store_true", help="score the test split at the end")
    ap.add_argument("--max-train", type=int, default=None, help="smoke test: cap train samples")
    ap.add_argument("--max-eval", type=int, default=None, help="smoke test: cap eval samples")
    args = ap.parse_args()
    if args.union_ce and args.loss != "coverage":
        ap.error("--union-ce only with --loss coverage")
    if args.mcl_own and args.loss != "mcl":
        ap.error("--mcl-own only with --loss mcl")

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seeds[0])
    n = len(args.seeds)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    train_rows = load_split(args.chunk_dir, *args.train_chunks)
    val_rows = load_split(args.chunk_dir, *args.val_chunks)
    test_rows = load_split(args.chunk_dir, *args.test_chunks)
    seen = {question(r) for r in train_rows}
    val_rows = [r for r in val_rows if question(r) not in seen]
    seen |= {question(r) for r in val_rows}
    n_test_raw = len(test_rows)
    test_rows = [r for r in test_rows if question(r) not in seen]
    train, val, test = (encode(r, tokenizer) for r in (train_rows, val_rows, test_rows))
    if args.max_train:
        train = train[:args.max_train]
    if args.max_eval:
        val, test = val[:args.max_eval], test[:args.max_eval]
    print(f"train {len(train)}  val {len(val)}  test {len(test)} (dropped {n_test_raw - len(test_rows)} dup test questions)")

    base = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).to(device)
    base.eval()
    lm_head = load_lm_head(args.base_model_path, device).to(torch.bfloat16)

    config = EConfig.from_pretrained(args.config_path)
    state = load_head_state_dict(args.warmup_ckpt)
    heads = []
    for _ in range(n):
        h = Model(config, load_emb=False, bias=True)
        h.load_state_dict(state, strict=True)
        heads.append(h.to(device).train())
    opts = [torch.optim.AdamW([p for p in h.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95))
            for h in heads]

    steps_per_epoch = math.ceil(len(train) / args.bs)
    total = steps_per_epoch * args.epochs
    ramp = max(1, round(args.warmup_ratio * total))
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1.0, (s + 1) / ramp)) for o in opts]
    rngs = [random.Random(s) for s in args.seeds]

    log_path = os.path.join(args.out_dir, "log.jsonl")
    logf = open(log_path, "w")

    def log(rec):
        rec.update(loss=args.loss, target=args.target, anchor=args.anchor, lam=args.lam, alpha=args.alpha,
                   tau=args.tau, lr=args.lr, seeds=args.seeds, epochs=args.epochs,
                   mcl_own=args.mcl_own, union_ce=args.union_ce)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(json.dumps(rec))

    log({"event": "eval", "split": "val", "epoch": 0, **evaluate(heads, lm_head, base, val, device, pad_id)})

    step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        orders = [rng.sample(range(len(train)), len(train)) for rng in rngs]
        run = {"own": [0.0] * n, "cov": 0.0, "hard": [0.0] * n, "k": 0}
        for s in range(steps_per_epoch):
            idx = [o[s * args.bs:(s + 1) * args.bs] for o in orders]
            union = [train[i] for ix in idx for i in ix]
            owner = [k for k, ix in enumerate(idx) for _ in ix]
            tb = target_batch(base, union, device, pad_id)
            feats, logps = run_heads(heads, lm_head, tb)

            loss = 0
            owner = torch.tensor(owner, device=device)[tb["rows"]]
            y = tb["y"]
            if args.target == "hard":
                t_p = F.one_hot(y, tb["t_logp"].shape[-1]).float()
            else:
                t_p = tb["t_logp"].exp()
            top1 = [lp.argmax(-1).detach() for lp in logps]
            sequential = args.loss in ("seqreweight", "seqresidual")
            if args.loss == "mcl":
                with torch.no_grad():
                    winner = torch.stack([lp.gather(-1, y[:, None]).squeeze(-1) for lp in logps]).argmax(0)
            for k in range(n):
                m = (owner == k).float()
                if args.loss == "mcl":
                    # soft-CE on every union position, weighted by whether head k wins it
                    wp = torch.where(winner == k, 1.0, args.alpha)
                    if args.mcl_own:
                        wp = wp * m
                    run["hard"][k] += (winner == k).float().mean().item()
                    ploss = -((t_p * logps[k]).sum(-1) * wp).sum() / wp.sum()
                    vloss = (F.smooth_l1_loss(feats[k], tb["target"], reduction="none").mean(-1) * m).sum() / m.sum().clamp(min=1)
                    own_loss = V_W * vloss + P_W * ploss
                    loss = loss + own_loss
                    run["own"][k] += own_loss.item()
                    continue
                if args.loss in ("reweight", "seqreweight"):
                    w = 1 + args.alpha * others_wrong(top1, y, k, sequential).float()
                    run["hard"][k] += ((w > 1).float() * m).sum().item() / m.sum().clamp(min=1).item()
                    m = m * w
                den = m.sum().clamp(min=1)
                target_p = t_p
                if args.loss == "seqresidual" and k > 0:
                    # head k's target: the target distribution with earlier heads' top-1 tokens removed
                    keep = torch.ones_like(t_p)
                    for j in range(k):
                        keep.scatter_(-1, top1[j][:, None], 0.0)
                    target_p = t_p * keep
                    # hard target: positions an earlier head already got right drop out entirely
                    target_p = target_p / target_p.sum(-1, keepdim=True).clamp(min=1e-12)
                if args.union_ce:
                    ploss = -(target_p * logps[k]).sum(-1).mean()
                else:
                    ploss = -((target_p * logps[k]).sum(-1) * m).sum() / den
                if args.loss == "seqresidual" and k > 0 and args.anchor > 0:
                    ploss = ploss - args.anchor * ((t_p * logps[k]).sum(-1) * m).sum() / den
                vloss = (F.smooth_l1_loss(feats[k], tb["target"], reduction="none").mean(-1) * m).sum() / den
                own_loss = V_W * vloss + P_W * ploss
                loss = loss + own_loss
                run["own"][k] += own_loss.item()
            if args.loss == "margin":
                cov = margin_coverage_nll(logps, y, args.tau)
            else:
                cov = coverage_nll(logps, y)
            if not (torch.isfinite(cov) and torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss at step {step}: own {loss.item()}, cov {cov.item()}")
            run["cov"] += cov.item()
            if args.loss in ("coverage", "margin") and args.lam > 0:
                loss = loss + args.lam * cov

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for h, o, sc in zip(heads, opts, scheds):
                torch.nn.utils.clip_grad_value_(h.parameters(), GRAD_CLIP)
                o.step()
                sc.step()
            step += 1
            run["k"] += 1
            if step % 100 == 0:
                log({"event": "train", "epoch": epoch, "step": step, "elapsed_s": round(time.time() - t0),
                     "own_loss": [round(x / run["k"], 4) for x in run["own"]],
                     "cov_nll": round(run["cov"] / run["k"], 4),
                     "hard_share": [round(x / run["k"], 4) for x in run["hard"]]})
                run = {"own": [0.0] * n, "cov": 0.0, "hard": [0.0] * n, "k": 0}
            del tb, feats, logps, loss, cov, t_p

        log({"event": "eval", "split": "val", "epoch": epoch, **evaluate(heads, lm_head, base, val, device, pad_id)})

    for k, h in enumerate(heads):
        d = os.path.join(args.out_dir, f"h{k+1}")
        os.makedirs(d, exist_ok=True)
        torch.save({kk: v.to(torch.bfloat16) for kk, v in h.state_dict().items()}, os.path.join(d, "pytorch_model.bin"))
    if args.run_test:
        per_row = []
        log({"event": "eval", "split": "test", "epoch": args.epochs,
             **evaluate(heads, lm_head, base, test, device, pad_id, per_row=per_row)})
        with open(os.path.join(args.out_dir, "test_per_row.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in per_row)
    log({"event": "done", "elapsed_s": round(time.time() - t0)})


if __name__ == "__main__":
    main()
