"""Queue item 8 input: each head's top-3 tokens AND their probabilities on the held-out probe.

The probe files saved during the online runs keep only top-3 ids and q(y*), so near-ties between
two heads' top-1 picks can't be measured from them. This rescoring saves, per head
(start checkpoint, then h1..h3 of a `set` run, final round):
  top3 [H, P, 3] int32, p3 [H, P, 3] float16 (probabilities of those tokens), qy [H, P] float16, y [P]
in the same position order as the run's probe/meta.npz (same encode + cache code as online_set.py).

Called from decode_order.py before decoding (GPU node only), or standalone:
  python probe_probs.py --run-dir ... --start-ckpt ... --base-model-path ... --probe ... --out f.npz
"""

import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eagle.model.cnets import Model
from eagle.model.configs import EConfig
from measure_round import load_head_state_dict, load_lm_head
from online_set import assemble, cache_samples
from train_joint import encode, run_heads


@torch.no_grad()
def score(run_dir, start_ckpt, base_model_path, probe, out, config_path="config/config.json", bs=8):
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
    enc = []
    for r in rows:
        enc += encode([r], tok)
    cached = cache_samples(base, enc, device, pad_id, keep_logits=False)
    del base
    torch.cuda.empty_cache()

    tops, p3s, qys, ys = [], [], [], []
    for s in range(0, len(cached), bs):
        tb = assemble(cached[s:s + bs])
        _, logps = run_heads(heads, lm_head, tb)
        tk = [lp.topk(3, -1) for lp in logps]
        tops.append(torch.stack([t.indices for t in tk]))
        p3s.append(torch.stack([t.values.exp() for t in tk]))
        qys.append(torch.stack([lp.gather(-1, tb["y"][:, None]).squeeze(-1).exp() for lp in logps]))
        ys.append(tb["y"])
        del tb, logps
    np.savez_compressed(out, heads=np.array(["start", "h1", "h2", "h3"]),
                        top3=torch.cat(tops, 1).cpu().numpy().astype(np.int32),
                        p3=torch.cat(p3s, 1).cpu().numpy().astype(np.float16),
                        qy=torch.cat(qys, 1).cpu().numpy().astype(np.float16),
                        y=torch.cat(ys).cpu().numpy())
    del heads, lm_head, cached
    torch.cuda.empty_cache()
    print(f"probe probs saved: {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--start-ckpt", required=True)
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    score(a.run_dir, a.start_ckpt, a.base_model_path, a.probe, a.out)
