"""Seed baseline for the typical-acceptance sweep: how often does the target's answer flip from sampling alone?

Vicuna-7B alone (no draft), plain sampling at temperature --temp (0.7, the sweep's temperature; no top-p
or top-k), one sample per prompt per seed. Same prompt format as decode_tasks.py (Vicuna template, plus
"assistant_prefix" for code). Batched with left padding: the sampling distribution is the target's, so
batching only changes which random sample is drawn.

Rows match decode_tasks.py's (i, id, domain, head = "seed<k>", rep = 0, text, tok, gold /
assistant_prefix), so score_tasks.py scores them unchanged. --domain keeps only rows of that domain
(e.g. the GSM8K rows of the probe).

Run on a GPU node through SLURM. Usage:
  python sample_seeds.py --base-model-path ... --prompts p.jsonl --out o.jsonl [--seeds 0,1,2] [--domain gsm8k]
"""

import argparse
import json
import os

import torch
from fastchat.model import get_conversation_template
from transformers import AutoModelForCausalLM, AutoTokenizer


def prompt_text(r):
    conv = get_conversation_template("vicuna")
    user = next(t for role, t in r["conversations"] if role == "USER")
    conv.append_message(conv.roles[0], user)
    conv.append_message(conv.roles[1], None)
    text = conv.get_prompt()
    if r.get("assistant_prefix"):
        text += " " + r["assistant_prefix"]
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--domain")
    ap.add_argument("--n", type=int, default=100000)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    tok.pad_token = tok.unk_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16,
                                                 device_map="auto").eval()

    rows = [json.loads(l) for l in open(args.prompts) if l.strip()]
    rows = [(i, r) for i, r in enumerate(rows) if not args.domain or r.get("domain") == args.domain][: args.n]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            r = json.loads(l)
            done.add((r["i"], r["head"]))
    f = open(args.out, "a")
    for seed in [int(s) for s in args.seeds.split(",")]:
        todo = [(i, r) for i, r in rows if (i, f"seed{seed}") not in done]
        for b in range(0, len(todo), args.bs):
            batch = todo[b: b + args.bs]
            torch.manual_seed(seed * 100003 + b)
            enc = tok([prompt_text(r) for _, r in batch], return_tensors="pt", padding=True,
                      truncation=True, max_length=2000).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, temperature=args.temp, top_p=1.0, top_k=0,
                                     max_new_tokens=args.max_new, pad_token_id=tok.pad_token_id)
            for (i, r), g in zip(batch, gen[:, enc.input_ids.shape[1]:].tolist()):
                if tok.eos_token_id in g:
                    g = g[: g.index(tok.eos_token_id)]
                g = [t for t in g if t != tok.pad_token_id]
                rec = dict(i=i, id=r.get("id"), domain=r.get("domain"), head=f"seed{seed}", rep=0,
                           verify="sample", temp=args.temp, text=tok.decode(g, skip_special_tokens=True), tok=g)
                for k in ("gold", "assistant_prefix"):
                    if k in r:
                        rec[k] = r[k]
                f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"seed {seed}: {b + len(batch)}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
