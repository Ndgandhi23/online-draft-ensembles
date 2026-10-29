"""Target-greedy responses for the extra mixed-stream domains.

Near ShareGPT (Spec-Bench tasks): cnndm (CNN/DM summarization), wmt (WMT14 De->En).
Far from ShareGPT ("hard" set): code (CodeAlpaca-20k), math (MATH competition problems),
ende (WMT14 En->De, German output), enzh (WMT19 En->Zh, Chinese output).
Stream and probe rows never overlap: different splits, or disjoint index ranges of one split. Vicuna-7B greedy, batched with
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


SPLITS = {"cnndm": ("validation", "test"), "wmt": ("validation", "test"), "ende": ("validation", "test"),
          "code": ("train", "train"), "math": ("train", "test"), "enzh": ("validation", "validation")}
PROBE_OFFSET = {"code": 10000, "enzh": 3000}      # probe rows from later in the same split


def questions(domain, split, n, start=0):
    if domain == "cnndm":
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split).select(range(start, start + n))
        return [(r["id"], "Summarize the following news article in a few sentences.\n\n"
                 + " ".join(r["article"].split()[:MAX_WORDS])) for r in ds]
    if domain in ("wmt", "ende"):
        ds = load_dataset("wmt/wmt14", "de-en", split=split).select(range(start, start + n))
        if domain == "wmt":
            return [(f"wmt_{split}_{start + i}", "Translate German to English: " + r["translation"]["de"])
                    for i, r in enumerate(ds)]
        return [(f"ende_{split}_{start + i}", "Translate English to German: " + r["translation"]["en"])
                for i, r in enumerate(ds)]
    if domain == "enzh":
        ds = load_dataset("wmt/wmt19", "zh-en", split=split).select(range(start, start + n))
        return [(f"enzh_{split}_{start + i}", "Translate English to Chinese: " + r["translation"]["en"])
                for i, r in enumerate(ds)]
    if domain == "code":
        ds = load_dataset("sahil2801/CodeAlpaca-20k", split=split).select(range(start, start + n))
        return [(f"code_{start + i}", r["instruction"] + ("\n\n" + r["input"] if r["input"] else ""))
                for i, r in enumerate(ds)]
    if domain == "math":
        from datasets import concatenate_datasets
        subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"]
        ds = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split=split) for c in subjects])
        ds = ds.shuffle(seed=0).select(range(start, start + n))
        return [(f"math_{split}_{start + i}", r["problem"]) for i, r in enumerate(ds)]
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
    ap.add_argument("--domain", required=True, choices=list(SPLITS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-stream", type=int, default=1000)
    ap.add_argument("--n-probe", type=int, default=100)
    ap.add_argument("--bs", type=int, default=None, help="default 32; 8 for math (512-token answers)")
    args = ap.parse_args()
    bs = args.bs or (8 if args.domain == "math" else 32)
    max_new = {"cnndm": 256, "wmt": 128, "ende": 192, "enzh": 256, "code": 384, "math": 512}[args.domain]

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).cuda().eval()
    os.makedirs(args.out_dir, exist_ok=True)
    stream_split, probe_split = SPLITS[args.domain]
    for part, split, n, start in (("probe", probe_split, args.n_probe, PROBE_OFFSET.get(args.domain, 0)),
                                  ("stream", stream_split, args.n_stream, 0)):
        path = os.path.join(args.out_dir, f"{args.domain}_{part}.jsonl")
        if os.path.exists(path):                 # resume: keep what an earlier job wrote
            print(f"{path} exists, skipping", flush=True)
            continue
        qs = questions(args.domain, split, n, start)
        answers = generate(model, tok, [q for _, q in qs], max_new, bs)
        with open(path, "w") as f:
            for (i, q), a in zip(qs, answers):
                f.write(json.dumps({"id": i, "conversations": [["USER", q], ["ASSISTANT", a]],
                                    "prompt": prompt_of(q, a), "domain": args.domain}) + "\n")
        print(f"wrote {len(qs)} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
