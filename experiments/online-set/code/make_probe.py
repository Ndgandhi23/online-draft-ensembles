"""Build the fixed held-out probe set: target-greedy responses to prompts outside the stream.

GSM8K: the last 200 target responses from the earlier run_gsm run (prompts identity_4600-4799,
never in the switch stream, which uses identity_800-2799).
Spider: the target (Vicuna-7B, greedy) is run here on spider_online_4k_conv rows 3800-3999
(identity_4600-4799; the stream uses Spider identity_800-2799). Formatting follows
upstream evaluation.py, so rows look exactly like the stream's *_with_assist.jsonl rows.

Writes probe.jsonl with an extra "domain" field.
"""

import argparse
import json
import os

import torch
from fastchat.model import get_conversation_template
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(model, tok, question, max_new_tokens):
    conv = get_conversation_template("vicuna")
    conv.append_message("USER", question)
    conv.append_message("ASSISTANT", None)
    ids = tok([conv.get_prompt()], return_tensors="pt", max_length=2000, truncation=True).input_ids.cuda()
    with torch.no_grad():
        out = model.generate(ids, do_sample=False, max_new_tokens=max_new_tokens)[0][ids.shape[1]:]
    stop = [i for i, t in enumerate(out.tolist()) if t == tok.eos_token_id]
    if stop:
        out = out[:stop[0]]
    text = tok.decode(out, spaces_between_special_tokens=False)
    for s in tok.special_tokens_map.values():
        for x in (s if isinstance(s, list) else [s]):
            text = text.replace(x, "")
    return text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--gsm-chunk-dir", required=True, help="run_gsm/chunks")
    ap.add_argument("--spider-file", required=True, help="spider_online_4k_conv.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    rows = []
    for c in range(95, 100):
        with open(os.path.join(args.gsm_chunk_dir, f"chunk_{c:03d}_with_assist.jsonl")) as f:
            rows += [dict(json.loads(l), domain="gsm8k") for l in f if l.strip()]
    rows = rows[:args.n]

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(args.base_model_path, torch_dtype=torch.float16).cuda().eval()
    with open(args.spider_file) as f:
        spider = [json.loads(l) for l in f if l.strip()][3800:3800 + args.n]
    for i, q in enumerate(spider):
        question = q["conversations"][0][1]
        answer = generate(model, tok, question, args.max_new_tokens)
        conv = get_conversation_template("vicuna")
        conv.messages = []
        conv.append_message("USER", question)
        conv.append_message("ASSISTANT", answer)
        rows.append({"id": q["id"], "conversations": [["USER", question], ["ASSISTANT", answer]],
                     "prompt": conv.get_prompt(), "domain": "spider"})
        if i % 50 == 0:
            print(i, repr(answer[:120]), flush=True)

    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
