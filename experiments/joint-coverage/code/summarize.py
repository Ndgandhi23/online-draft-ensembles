"""Pull joint-coverage logs from Amarel and print the lecture-09 table.

    python code/summarize.py            # pull, then summarize
    python code/summarize.py --no-pull  # summarize what's already in results/
"""

import argparse
import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")
REMOTE = "amarel:/scratch/ndg53/onlinespec-rashomon/joint/"

COLS = [("mean_head_top1", "head top-1 (mean)"), ("best_head_top1", "best head top-1"),
        ("cover_top1", "cover@1"), ("best_head_top3", "best head top-3"),
        ("cover_top3", "cover@3"), ("best_head_top9", "best head top-9"),
        ("all_wrong", "all wrong"), ("disagree", "disagree"), ("disagree_somewrong", "disagree | some wrong")]


def pull():
    subprocess.run(["rsync", "-a", "--include=*/", "--include=log.jsonl", "--exclude=*", "--prune-empty-dirs",
                    REMOTE, RESULTS + "/"], check=True)


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def table(rows, title):
    print(f"\n{title}\n")
    print("| run | epoch | " + " | ".join(c for _, c in COLS) + " |")
    print("|---|---|" + "---|" * len(COLS))
    for name, r in rows:
        print(f"| {name} | {r['epoch']} | " + " | ".join(f"{r[k]:.3f}" for k, _ in COLS) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pull", action="store_true")
    args = ap.parse_args()
    if not args.no_pull:
        pull()

    val_final, test = [], []
    for path in sorted([p for p in glob.glob(os.path.join(RESULTS, "*", "log.jsonl")) if "smoke" not in p]):
        name = os.path.basename(os.path.dirname(path))
        recs = load(path)
        vals = [r for r in recs if r.get("event") == "eval" and r["split"] == "val"]
        tests = [r for r in recs if r.get("event") == "eval" and r["split"] == "test"]
        done = any(r.get("event") == "done" for r in recs)
        if not vals:
            continue
        val_final.append((name + ("" if done else " (running)"), vals[-1]))
        if tests:
            test.append((name, tests[-1]))
    if val_final:
        table([("init (warm-up)", load([p for p in glob.glob(os.path.join(RESULTS, "*", "log.jsonl")) if "smoke" not in p][0])[0])], "Starting point (val)")
    table(val_final, "Val, latest epoch")
    if test:
        table(test, "Test (final epoch; pick the run on val, not here)")


if __name__ == "__main__":
    main()
