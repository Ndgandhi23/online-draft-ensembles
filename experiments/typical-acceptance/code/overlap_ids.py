"""IDs of HumanEval / MBPP+ problems with a word 13-gram overlap with CodeAlpaca-20k (same check as build_prompts.py)."""
import json, re
from datasets import load_dataset
from evalplus.data import get_human_eval_plus, get_mbpp_plus
def ngrams(t, n=13):
    w = re.findall(r"\w+", t.lower()); return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}
ng = set()
for r in load_dataset("sahil2801/CodeAlpaca-20k", split="train"):
    ng |= ngrams(r["instruction"] + " " + r["input"] + " " + r["output"])
ids = [tid for d in (get_human_eval_plus(), get_mbpp_plus()) for tid, t in d.items() if ngrams(t["prompt"]) & ng]
print(json.dumps(ids))
