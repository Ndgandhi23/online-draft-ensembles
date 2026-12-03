"""Slide 5's disagreement sort, redone under Medusa typical acceptance (lossy verification).

At every held-out probe position (target's own text, first draft position), for the start checkpoint
and h1..h3 of a `set` run, save each head's top-3 tokens and the TARGET's probability of each at
temperature T, plus the target's entropy. A head "covers" a position under a rule if one of its
top-3 tokens is accepted:
  greedy:  token == target's argmax (lossless, as in the paper)
  typical: p_T(x) > min(eps, alpha * exp(-H(p_T))), alpha = sqrt(eps)  (same formula as decode_order.make_typical)
Then, per rule and domain, over the 3 pairs of h1..h3 (averaged):
  d1 = P[top-1 differs], dc = P[cover differs], and among top-1 disagreements the shares
  both / neither / one covers (beta / nu / omega). Also one head's own top-3 vs the 3 heads' top-1s.

  python probe_lossy.py --run-dir ... --start-ckpt ... --base-model-path ... --probe ... --out f.npz
"""

import argparse
import json
import math
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eagle.model.cnets import Model
from eagle.model.configs import EConfig
from measure_round import load_head_state_dict, load_lm_head
from online_set import assemble, cache_samples
from train_joint import encode, run_heads

EPS = [0.25, 0.09, 0.03, 0.01]


@torch.no_grad()
def score(run_dir, start_ckpt, base_model_path, probe, out, temp, config_path="config/config.json"):
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(base_model_path, use_fast=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.float16).to(device).eval()
    lm_head = load_lm_head(base_model_path, device).to(torch.bfloat16)
    config = EConfig.from_pretrained(config_path)
    states = [load_head_state_dict(start_ckpt)] + [torch.load(os.path.join(run_dir, f"h{k}_final.bin"), map_location="cpu")
                                                  for k in (1, 2, 3)]
    heads = []
    for st in states:
        h = Model(config, load_emb=False, bias=True)
        h.load_state_dict({k: v.float() for k, v in st.items()}, strict=True)
        heads.append(h.to(device).eval())

    rows = [json.loads(l) for l in open(probe) if l.strip()]
    tops, tp3s, ents, ys, doms = [], [], [], [], []
    for r in rows:
        enc = encode([r], tok)
        if not enc:                                                            # skipped, as in online_set.py
            continue
        c = cache_samples(base, enc, device, pad_id, keep_logits=True)
        tb = assemble(c)
        _, logps = run_heads(heads, lm_head, tb)
        top = torch.stack([lp.topk(3, -1).indices for lp in logps])            # [H, P, 3]
        p = torch.softmax(tb["t_logp"] / temp, -1)                             # target at T (log_softmax shift-invariant)
        ent = -(p * torch.log(p + 1e-5)).sum(-1)                               # [P], as in make_typical
        tp3 = torch.stack([p.gather(-1, t) for t in top])                      # [H, P, 3]
        tops.append(top.cpu()); tp3s.append(tp3.cpu()); ents.append(ent.cpu()); ys.append(tb["y"].cpu())
        doms += [r.get("domain", "all")] * top.shape[1]
        del c, tb, logps, p
    top3 = torch.cat(tops, 1).numpy().astype(np.int32)
    tp3 = torch.cat(tp3s, 1).numpy().astype(np.float32)
    ent = torch.cat(ents).numpy().astype(np.float32)
    y = torch.cat(ys).numpy()
    np.savez_compressed(out, heads=np.array(["start", "h1", "h2", "h3"]), top3=top3, tp3=tp3, ent=ent, y=y,
                        dom=np.array(doms), temp=temp)
    print(f"saved {out}: {top3.shape[1]} positions", flush=True)
    return dict(top3=top3, tp3=tp3, ent=ent, y=y, dom=np.array(doms))


def accepted(d, rule):
    """[H, P, 3] bool: is each head's k-th candidate accepted under the rule."""
    if rule == "greedy":
        return d["top3"] == d["y"][None, :, None]
    eps = float(rule)
    thr = np.minimum(eps, math.sqrt(eps) * np.exp(-d["ent"]))                  # [P]
    return d["tp3"] > thr[None, :, None]


def sort_table(d):
    lines = ["| Domain | Rule | Positions | d1 | dc | both / neither / one (beta / nu / omega) | "
             "one head top-3 | 3 heads' top-1 |", "|---|---|---|---|---|---|---|---|"]
    res = {}
    for dom in sorted(set(d["dom"].tolist())):
        m = d["dom"] == dom
        sub = {k: (v[:, m] if k in ("top3", "tp3") else v[m]) for k, v in d.items() if k != "dom"}
        for rule in ["greedy"] + [str(e) for e in EPS]:
            acc = accepted(sub, rule)[1:]                                      # h1..h3
            cov = acc.any(-1)                                                  # [3, P]
            a1 = sub["top3"][1:, :, 0]
            d1s, dcs, b, n, o = [], [], [], [], []
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                dis = a1[i] != a1[j]
                d1s.append(dis.mean()); dcs.append((cov[i] != cov[j]).mean())
                k = max(dis.sum(), 1)
                b.append((dis & cov[i] & cov[j]).sum() / k)
                n.append((dis & ~cov[i] & ~cov[j]).sum() / k)
                o.append((dis & (cov[i] != cov[j])).sum() / k)
            own3 = cov.mean(1).mean()
            union1 = acc[:, :, 0].any(0).mean()
            r = dict(n=int(m.sum()), d1=float(np.mean(d1s)), dc=float(np.mean(dcs)), beta=float(np.mean(b)),
                     nu=float(np.mean(n)), omega=float(np.mean(o)), own_top3=float(own3), union_top1=float(union1))
            res[f"{dom}|{rule}"] = r
            lines.append(f"| {dom} | {'greedy (lossless)' if rule == 'greedy' else 'eps ' + rule} | {r['n']} | "
                         f"{r['d1']:.3f} | {r['dc']:.3f} | {r['beta']:.2f} / {r['nu']:.2f} / {r['omega']:.2f} | "
                         f"{r['own_top3']:.3f} | {r['union_top1']:.3f} |")
    return "\n".join(lines), res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--start-ckpt", required=True)
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temp", type=float, default=0.7)
    a = ap.parse_args()
    if os.path.exists(a.out):
        z = np.load(a.out)
        d = {k: z[k] for k in ("top3", "tp3", "ent", "y", "dom")}
    else:
        d = score(a.run_dir, a.start_ckpt, a.base_model_path, a.probe, a.out, a.temp)
    table, res = sort_table(d)
    print(table, flush=True)
    with open(a.out.replace(".npz", ".md"), "w") as f:
        f.write(table + "\n")
    with open(a.out.replace(".npz", ".json"), "w") as f:
        json.dump(res, f, indent=1)
