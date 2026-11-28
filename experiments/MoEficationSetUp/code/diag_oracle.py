"""Single coverage@1,2,4,8 for modes R0 / oracle / all on val, gsm_test, spider, for one S1 checkpoint.

    python code/diag_oracle.py --tag "" --seed 0        # S1_s0
    python code/diag_oracle.py --init                   # MoEfied, router pretrained, no fine-tune
"""

import argparse
import importlib
import json
import os

import torch

import moe
from moe import MoEFFN, evaluate, moefy

run = importlib.import_module("02_run")

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init", action="store_true")
args = ap.parse_args()
name = f"S1{args.tag}_s{args.seed}" + ("_init" if args.init else "")
torch.manual_seed(args.seed)

lm_head = torch.load(os.path.join(run.CACHE, "lm_head.pt")).cuda().to(torch.bfloat16)
tr, va = run.split_val(run.load_split("train"))
sets = {"val": va, "gsm_test": run.load_split("gsm_test"), "spider": run.load_split("spider")}
nw, gate, up, down = run.head_ffn_weights()
if args.init:
    xs = tr["ffn_in"][torch.randperm(len(tr["label"]))[:2000]].cuda()
    perm, _ = moefy(gate.cuda(), up.cuda(), nw.cuda(), xs)
    model = MoEFFN(nw, gate, up, down, perm=perm.cpu()).cuda()
    run.pretrain_router(model, tr)
else:
    model = MoEFFN(nw, gate, up, down).cuda()
    model.load_state_dict(torch.load(os.path.join(run.CACHE, "ckpt", f"{name}.pt")))
out = {}
for mode in ("R0", "oracle", "all"):
    for dn, d in sets.items():
        r, _ = evaluate(model, d, lm_head, mode, 1)
        out[f"{mode}/{dn}"] = {N: r["single"][N] for N in (1, 2, 4, 8)}
        print(name, mode, dn, {N: round(v, 4) for N, v in out[f"{mode}/{dn}"].items()}, flush=True)
json.dump(out, open(os.path.join(run.RES, f"diag_oracle_{name}.json"), "w"), indent=1)
