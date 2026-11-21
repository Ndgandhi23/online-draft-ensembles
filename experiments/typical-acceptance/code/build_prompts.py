"""Build the task prompt files for the typical-acceptance sweep, and check for train/test overlap.

Writes to --out:
  gsm8k_test500.jsonl   500 GSM8K test problems (seed 0), with the gold number
  gsm8k_probe_gold.json gold answers for the GSM8K probe prompts of the `set` and `set_g_mixed4` runs,
                        matched by question text, with the split they came from
  humaneval.jsonl, mbppplus.jsonl
                        EvalPlus chat prompts (instruction + forced response prefix), as EvalPlus does
                        for chat models, so pass@1 is comparable with published numbers
  checks.json           overlap checks: GSM8K stream / warm-up / probe vs GSM8K test; CodeAlpaca vs
                        HumanEval / MBPP+ (word 13-gram overlap)

Rows use the probe's format (id, domain, conversations=[["USER", text]]), plus "gold" (GSM8K) or
"assistant_prefix" (code), which decode_order.py appends after "ASSISTANT:".

CPU only, a few minutes. Run in ~/envs/evalplus through SLURM (not on the login node).
Usage: python build_prompts.py --out <dir> --eagle-data <upstream/EAGLE/data> --probes <probe.jsonl ...>
"""

import argparse
import json
import os
import random
import re

from datasets import load_dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus

INSTR = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
RESP = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"


def norm(q):
    return " ".join(q.split()).strip().lower()


def gold_num(ans):
    return ans.split("####")[-1].strip().replace(",", "")


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def user_text(r):
    return next(t for role, t in r["conversations"] if role == "USER")


def ngrams(text, n=13):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eagle-data", required=True)
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--n-gsm", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    checks = {}

    # GSM8K
    gsm = {s: load_dataset("gsm8k", "main", split=s) for s in ("train", "test")}
    index = {}
    for s, ds in gsm.items():
        for i, r in enumerate(ds):
            index[norm(r["question"])] = (s, i, gold_num(r["answer"]))
    test_q = {norm(r["question"]) for r in gsm["test"]}

    for name in ("gsm_offline_conv.jsonl", "gsm_online_4k_conv.jsonl", "switch_gsm_spider.jsonl"):
        rows = read(os.path.join(args.eagle_data, name))
        qs = [norm(user_text(r)) for r in rows]
        hit = [index.get(q, ("none",))[0] for q in qs]
        checks[name] = {"rows": len(qs), "in_train": hit.count("train"), "in_test": hit.count("test"),
                        "unmatched": hit.count("none")}

    probe_gold = {}
    for p in args.probes:
        rows = [r for r in read(p) if r.get("domain") == "gsm8k"]
        st = {"train": 0, "test": 0, "none": 0}
        for r in rows:
            m = index.get(norm(user_text(r)))
            st[m[0] if m else "none"] += 1
            if m:
                probe_gold[r["id"]] = {"split": m[0], "index": m[1], "gold": m[2]}
        checks[f"probe:{p}"] = st
    json.dump(probe_gold, open(os.path.join(args.out, "gsm8k_probe_gold.json"), "w"), indent=0)

    idx = sorted(random.Random(0).sample(range(len(gsm["test"])), args.n_gsm))
    with open(os.path.join(args.out, f"gsm8k_test{args.n_gsm}.jsonl"), "w") as f:
        for i in idx:
            r = gsm["test"][i]
            f.write(json.dumps({"id": f"gsm8k_test_{i}", "domain": "gsm8k",
                                "conversations": [["USER", r["question"]]], "gold": gold_num(r["answer"])}) + "\n")
    checks["gsm8k_test_sample_in_stream"] = sum(
        norm(gsm["test"][i]["question"]) in {norm(user_text(r)) for r in
                                             read(os.path.join(args.eagle_data, "switch_gsm_spider.jsonl"))}
        for i in idx)

    # Code
    alpaca = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    alpaca_ng = set()
    for r in alpaca:
        alpaca_ng |= ngrams(r["instruction"] + " " + r["input"] + " " + r["output"])
    for name, data in (("humaneval", get_human_eval_plus()), ("mbppplus", get_mbpp_plus())):
        n_overlap = 0
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as f:
            for tid, t in data.items():
                n_overlap += bool(ngrams(t["prompt"]) & alpaca_ng)
                task = f"{INSTR}\n```\n{t['prompt'].strip()}\n```"
                f.write(json.dumps({"id": tid, "domain": name, "conversations": [["USER", task]],
                                    "assistant_prefix": f"{RESP}\n```python\n"}) + "\n")
        checks[f"{name}_codealpaca_13gram_overlap"] = {"problems": len(data), "with_overlap": n_overlap}

    json.dump(checks, open(os.path.join(args.out, "checks.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
