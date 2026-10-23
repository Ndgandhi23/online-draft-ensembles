"""Run one experiment arm on cached features.

    python code/02_run.py --run B0                     # public head, no training (pipeline check)
    python code/02_run.py --run B1 --epochs 6          # dense FFN fine-tune baseline
    python code/02_run.py --run S1 --epochs 3          # MoEfy + router pretrain + fine-tune; step-2 evals
    python code/02_run.py --run A  --epochs 3          # R1 disjoint routes, T1  (from S1)
    python code/02_run.py --run G1 --epochs 3 --beta 0.25   # R4 + T3 (from S1); G0: beta 0
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import moe
from moe import MoEFFN, eagle_terms, evaluate, load_balance, moefy, wta, E, S, P_W, V_W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, RES = os.path.join(HERE, "cache"), os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
os.makedirs(os.path.join(CACHE, "ckpt"), exist_ok=True)


def load_split(name, n_prompts=None):
    d = torch.load(os.path.join(CACHE, f"{name}.pt"))
    if n_prompts is not None:
        keep = d["pid"] < n_prompts
        d = {k: v[keep] for k, v in d.items()}
    return d


def split_val(d, n_val=100):
    cut = int(d["pid"].max()) + 1 - n_val
    tr, va = d["pid"] < cut, d["pid"] >= cut
    return {k: v[tr] for k, v in d.items()}, {k: v[va] for k, v in d.items()}


def head_ffn_weights():
    sd = torch.load(os.path.join(CACHE, "eagle_head", "pytorch_model.bin"), map_location="cpu")
    p = "layers.0."
    return (sd[p + "post_attention_layernorm.weight"], sd[p + "mlp.gate_proj.weight"],
            sd[p + "mlp.up_proj.weight"], sd[p + "mlp.down_proj.weight"])


def train(model, data, val, lm_head, mode, K, epochs, lr, bs, beta=0.0, lb=0.0, seed=0, log=None, allon=0.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    n = data["label"].shape[0]
    steps_per = n // bs
    total = steps_per * epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 1.0) * max(0.1, 1 - s / total))
    X, T, Y = data["ffn_in"].cuda(), data["tgt"].cuda(), data["label"].cuda().long()
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device="cuda", generator=g)
        for b in range(steps_per):
            idx = perm[b * bs:(b + 1) * bs]
            x, tgt, y = X[idx].float(), T[idx], Y[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    tprob = F.linear(tgt, lm_head).float().softmax(-1)
                out, info = model(x, mode, K)
                feat, soft, hard = eagle_terms(out, tgt, tprob, lm_head, y)
                if allon > 0:
                    out2, _ = model(x, "all", 1)
                    feat2, soft2, _ = eagle_terms(out2, tgt, tprob, lm_head, y)
            loss = (V_W * feat + P_W * soft).mean()                         # T1
            if allon > 0:
                l_allon = (V_W * feat2 + P_W * soft2).mean()
                loss = loss + allon * l_allon
            if beta > 0 and K > 1:
                loss = loss + beta * P_W * wta(hard)                        # T3, beta relative to the CE weight
            if lb > 0:
                loss = loss + lb * load_balance(info)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0 or step == total:
                rec = dict(step=step, loss=loss.item(), feat=feat.tolist(), soft=soft.tolist(),
                           hard=hard.mean(0).tolist(), t=round(time.time() - t0))
                if allon > 0:
                    rec["allon"] = l_allon.item()
                if info and "lam" in info:
                    rec["lam"] = info["lam"].mean().item()
                log.append(rec); print(rec, flush=True)
        r, _ = evaluate(model, val, lm_head, mode, K)
        log.append(dict(epoch=ep + 1, val=r)); print(f"epoch {ep + 1} val", {k: r[k] for k in ("single", "pooled") if k in r}, flush=True)


def pretrain_router(model, data, steps=300, bs=1024, lr=1e-3):
    """Teach the router which groups have the largest activation energy (BCE on oracle top-4)."""
    opt = torch.optim.Adam(list(model.router.parameters()), lr=lr)
    n = data["label"].shape[0]
    X = data["ffn_in"]
    for s in range(steps):
        x = X[torch.randint(0, n, (bs,))].cuda().float()
        with torch.no_grad():
            nrm, a = model.acts(x)
            en = a.pow(2).view(bs, E, S).sum(-1)
            tgt = torch.zeros_like(en).scatter_(1, en.topk(4, -1).indices, 1.0)
        logit = model.router(nrm)
        loss = F.binary_cross_entropy_with_logits(logit, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 0 or s == steps - 1:
            hit = (torch.zeros_like(en).scatter_(1, logit.topk(4, -1).indices, 1.0) * tgt).sum(-1).mean().item()
            print(f"router pretrain {s} loss {loss.item():.4f} oracle-top4 overlap {hit:.2f}/4", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["B0", "B1", "S1", "A", "G0", "G1", "G2", "G3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=None, help="cap on training prompts (smoke tests)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--allon-weight", type=float, default=0.0, help="S1 only: extra T1 on the all-on pass")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    name = f"{args.run}{args.tag}_s{args.seed}"

    lm_head = torch.load(os.path.join(CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)
    train_all = load_split("train", args.n_train)
    tr, va = split_val(train_all)
    evals = {"gsm_test": load_split("gsm_test"), "spider": load_split("spider")}
    nw, gate, up, down = head_ffn_weights()
    log, notes = [], {}

    if args.run in ("B0", "B1", "S1"):
        if args.run == "S1":
            xs = tr["ffn_in"][torch.randperm(len(tr["label"]))[:2000]].cuda()
            perm, st = moefy(gate.cuda(), up.cuda(), nw.cuda(), xs)
            notes["moefy"] = st; print("moefy", st, flush=True)
            model = MoEFFN(nw, gate, up, down, perm=perm.cpu()).cuda()
            # all-on must reproduce the dense FFN (neuron permutation is exact)
            dense = MoEFFN(nw, gate, up, down).cuda()
            x = xs[:512].float()
            with torch.no_grad():
                d = (model(x, "all")[0] - dense(x, "all")[0]).abs().max().item()
            notes["all_on_vs_dense_maxabs"] = d; print("all-on vs dense max|diff|", d, flush=True)
            del dense
        else:
            model = MoEFFN(nw, gate, up, down).cuda()
    else:
        model = MoEFFN(nw, gate, up, down).cuda()
        sd = torch.load(os.path.join(CACHE, "ckpt", f"S1{args.tag}_s{args.seed}.pt"))
        model.load_state_dict(sd)
    for p in (model.router.parameters() if args.run in ("B0", "B1") else []):
        p.requires_grad_(False)
    for p in model.lam.parameters():
        p.requires_grad_(args.run in ("A", "G0", "G1", "G2", "G3"))

    plan = {"B0": [("dense", "all", 1)],
            "B1": [("dense", "all", 1)],
            "S1": [("R0_top4of16", "R0", 1), ("all_on", "all", 1), ("R1_noretrain", "R1", args.K), ("rand_floor", "rand", args.K), ("oracle", "oracle", 1)],
            "A": [("R1", "R1", args.K), ("all_on", "all", 1)],
            "G0": [("R4", "R4", args.K), ("all_on", "all", 1)], "G1": [("R4", "R4", args.K), ("all_on", "all", 1)],
            "G2": [("R4", "R4", args.K), ("all_on", "all", 1)], "G3": [("R4", "R4", args.K), ("all_on", "all", 1)]}[args.run]
    beta = {"G0": 0.0, "G1": 0.25, "G2": 1.0, "G3": 4.0}.get(args.run, 0.0)
    if args.beta is not None:
        beta = args.beta

    results = {}

    def run_evals(stage):
        for tag, mode, K in plan:
            for dn, d in evals.items():
                r, hits = evaluate(model, d, lm_head, mode, K)
                results[f"{stage}/{tag}/{dn}"] = r
                np.savez(os.path.join(RES, f"{name}_{stage}_{tag}_{dn}.npz"), pid=d["pid"].numpy(), **hits)
                print(f"[{stage}/{tag}/{dn}] single={r['single']}" + (f" pooled={r['pooled']}" if "pooled" in r else ""), flush=True)

    if args.run == "S1":
        # before any training: how much does 4-of-16 lose?
        r, _ = evaluate(model, va, lm_head, "R0", 1); print("S1 pre-train (random router) val", r["single"])
        pretrain_router(model, tr)
        r, _ = evaluate(model, va, lm_head, "R0", 1); notes["pre_finetune_val"] = r["single"]; print("S1 router-pretrained val", r["single"], flush=True)
        train(model, tr, va, lm_head, "R0", 1, args.epochs, args.lr, args.bs, lb=0.01, seed=args.seed, log=log, allon=args.allon_weight)
        torch.save(model.state_dict(), os.path.join(CACHE, "ckpt", f"S1{args.tag}_s{args.seed}.pt"))
        run_evals("final")
    elif args.run == "B0":
        run_evals("final")
    elif args.run == "B1":
        train(model, tr, va, lm_head, "all", 1, args.epochs, args.lr, args.bs, seed=args.seed, log=log)
        run_evals("final")
    else:
        mode = "R1" if args.run == "A" else "R4"
        train(model, tr, va, lm_head, mode, args.K, args.epochs, args.lr, args.bs, beta=beta, seed=args.seed, log=log)
        run_evals("final")

    with open(os.path.join(RES, f"{name}.json"), "w") as f:
        json.dump(dict(args=vars(args), beta=beta, notes=notes, log=log, results=results), f, indent=1)
    print("saved", name)


if __name__ == "__main__":
    main()
