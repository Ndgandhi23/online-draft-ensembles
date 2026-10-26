"""Target-greedy responses for the extra mixed-stream domains (CNN/DM summarization, WMT14 De->En).

Prompts follow Spec-Bench's tasks. Stream rows come from the validation split, probe rows
from the test split, so the probe never overlaps the stream. Vicuna-7B greedy, batched with
left padding (the heads train on the target's logits at every position, so tiny batching
differences in the generated text don't matter). Rows look like the stream's
*_with_assist.jsonl rows, plus a "domain" field.

Usage: python gen_domain.py --base-model-path ... --domain cnndm --out-dir ... [--n-stream 1000 --n-probe 100]
"""

import argparse
import json
import os

import torch
from datasets import load_dataset
from fastchat.model import get_conversation_template
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_WORDS = 400          # CNN/DM articles truncated so prompts stay well under the 2048-token limit


def questions(domain, split, n):
    if domain == "cnndm":
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split).select(range(n))
        return [(r["id"], "Summarize the following news article in a few sentences.\n\n"
                 + " ".join(r["article"].split()[:MAX_WORDS])) for r in ds]
    if domain == "wmt":
        ds = load_dataset("wmt/wmt14", "de-en", split=split).select(range(n))
        return [(f"wmt_{split}_{i}", "Translate German to English: " + r["translation"]["de"])
                for i, r in enumerate(ds)]
    raise ValueError(domain)


def prompt_of(question, answer=None):
    conv = get_conversation_template("vicuna")
    if answer is not None:
        conv.messages = []
    conv.append_message("USER", question)
    conv.append_message("ASSISTANT", answer)
    return conv.get_prompt()


@torch.no_grad()
def generate(model, tok, qs, max_new_tokens, bs):
    out = []
    for s in range(0, len(qs), bs):
        enc = tok([prompt_of(q) for q in qs[s:s + bs]], return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.pad_token_id)[:, enc.input_ids.shape[1]:]
        for g in gen.tolist():
            if tok.eos_token_id in g:
                g = g[:g.index(tok.eos_token_id)]
            out.append(tok.decode(g, skip_special_tokens=True).strip())
        print(s + bs, repr(out[-1][:100]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--domain", required=True, choices=["cnndm", "wmt"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-stream", type=int, default=1000)
    ap.add_argument("--n-probe", type=int, default=100)
    ap.add_argument("--bs", type=int, default=32)
    args = ap.parse_args()
    max_new = {"cnndm": 256, "wmt": 128}[args.domain]

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).cuda().eval()
    os.makedirs(args.out_dir, exist_ok=True)
    for part, split, n in (("probe", "test", args.n_probe), ("stream", "validation", args.n_stream)):
        qs = questions(args.domain, split, n)
        answers = generate(model, tok, [q for _, q in qs], max_new, args.bs)
        path = os.path.join(args.out_dir, f"{args.domain}_{part}.jsonl")
        with open(path, "w") as f:
            for (i, q), a in zip(qs, answers):
                f.write(json.dumps({"id": i, "conversations": [["USER", q], ["ASSISTANT", a]],
                                    "prompt": prompt_of(q, a), "domain": args.domain}) + "\n")
        print(f"wrote {len(qs)} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
