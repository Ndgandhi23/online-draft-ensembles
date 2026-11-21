"""Score decode_tasks.py outputs: GSM8K answer correctness, HumanEval / MBPP+ pass@1 (EvalPlus).

GSM8K: the last number in the output (commas, $ and a trailing period stripped) vs the gold number.
Gold comes from the row ("gold", new test prompts) or from gsm8k_probe_gold.json (probe prompts,
matched by question text; only rows with domain gsm8k).
Code: the completion is the text up to the first closing ``` (the prompt forced the opening
```python), run through EvalPlus's base and plus tests, one sample per (prompt, head, rep).

Writes <in>.scores.jsonl: one row per (i, head, rep) with id, domain, correct (GSM8K) or base/plus pass
and the test status (code). Rows with other domains are skipped.

Runs generated code: run it only inside a SLURM CPU job, in ~/envs/evalplus.
Usage: python score_tasks.py <decode.jsonl ...> [--probe-gold gsm8k_probe_gold.json] [--parallel 4]
"""

import argparse
import json
import os
import re
import subprocess
import tempfile

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gsm_answer(text):
    m = NUM.findall(text.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def same_num(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def code_of(text):
    return text.split("```")[0]


def run_evalplus(dataset, rows, parallel):
    """rows: list of (key, task_id, solution), key = (i, head, rep). Returns key -> (base_status, plus_status).
    EvalPlus needs every problem in each samples file, so one file per (head, rep), with missing problems
    filled by a dummy solution whose results are ignored."""
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    all_ids = list((get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()).keys())
    ev_name = {"humaneval": "humaneval", "mbppplus": "mbpp"}[dataset]          # EvalPlus's own names
    out = {}
    with tempfile.TemporaryDirectory() as d:
        groups = {}
        for key, tid, sol in rows:
            groups.setdefault(key[1:], {})[tid] = (key, sol)
        for g, items in enumerate(groups.values()):
            path = os.path.join(d, f"s{g}.jsonl")
            with open(path, "w") as f:
                for tid in all_ids:
                    sol = items[tid][1] if tid in items else "pass\n"
                    f.write(json.dumps({"task_id": tid, "solution": sol}) + "\n")
            subprocess.run(["evalplus.evaluate", "--dataset", ev_name, "--samples", path,
                            "--parallel", str(parallel)], check=True, stdout=subprocess.DEVNULL)
            res = json.load(open(path.replace(".jsonl", "_eval_results.json")))["eval"]
            for tid, (key, _) in items.items():
                r = res[tid][0]
                out[key] = (r["base_status"], r["plus_status"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--probe-gold")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--control", action="store_true",
                    help="positive control: score each benchmark's reference solutions through the same path")
    args = ap.parse_args()
    if args.control:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus
        for ds, data in (("humaneval", get_human_eval_plus()), ("mbppplus", get_mbpp_plus())):
            items = []
            for n, (tid, t) in enumerate(data.items()):
                sol = (t["prompt"] + t["canonical_solution"]) if ds == "humaneval" else t["canonical_solution"]
                items.append(((n, "ref", 0), tid, code_of(sol + "\n```\nexplanation")))
            res = run_evalplus(ds, items, args.parallel)
            b = sum(v[0] == "pass" for v in res.values()); p = sum(v[1] == "pass" for v in res.values())
            print(f"control {ds}: reference solutions pass base {b}/{len(res)}, plus {p}/{len(res)}", flush=True)
        return
    pgold = json.load(open(args.probe_gold)) if args.probe_gold else {}
    for fn in args.files:
        rows = [json.loads(l) for l in open(fn)]
        scores = []
        code = {"humaneval": [], "mbppplus": []}
        for r in rows:
            key = (r["i"], r["head"], r["rep"])
            base = dict(i=r["i"], id=r["id"], domain=r["domain"], head=r["head"], rep=r["rep"])
            if r["domain"] == "gsm8k":
                gold = r.get("gold") or pgold.get(r["id"], {}).get("gold")
                if gold is None:
                    continue
                ans = gsm_answer(r["text"])
                scores.append(dict(base, answer=ans, gold=gold, correct=int(same_num(ans, gold))))
            elif r["domain"] in code:
                code[r["domain"]].append((key, r["id"], code_of(r["text"])))
        for ds, items in code.items():
            if not items:
                continue
            res = run_evalplus(ds, items, args.parallel)
            meta = {(r["i"], r["head"], r["rep"]): r for r in rows}
            for key, tid, _ in items:
                b, p = res[key]
                r = meta[key]
                scores.append(dict(i=r["i"], id=tid, domain=ds, head=r["head"], rep=r["rep"],
                                   base_status=b, plus_status=p,
                                   base_pass=int(b == "pass"), plus_pass=int(p == "pass")))
        out = fn.replace(".jsonl", ".scores.jsonl")
        with open(out, "w") as f:
            for s in scores:
                f.write(json.dumps(s) + "\n")
        print(f"{fn}: {len(scores)} scored -> {out}", flush=True)


if __name__ == "__main__":
    main()
