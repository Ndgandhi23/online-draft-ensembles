"""How much room is there for an EAGLE head trained to complement a free lookup drafter?

Lookup drafter = prompt-lookup decoding: match the last n context tokens (n = 3, 2, 1, longest
first) against earlier context, prompt included, and propose the tokens that followed, most
recent match first; up to 3 distinct candidates. No training, no model.

Scored on the online-set probe (200 GSM8K + 200 Spider prompts), at exactly the positions the
heads were scored on: head position j sees tokens up to x_{j+1} and the target's token is
y = argmax target logits at j+1 (saved in probe/meta.npz). Head predictions come from the
online-set probe files of the set arm's head 1 (init = warm-up head, round 49 = end of GSM8K,
round 99 = end of Spider).

Reported per domain:
  lookup_any      lookup proposes something
  lookup_top1     lookup's first candidate is y
  head_top1/top3  the head alone
  lookup1_and_head1_wrong   lookup's first candidate right where the head's top-1 is wrong
  lookup1_not_in_head3      lookup's first candidate right and y not in the head's top-3
  head3                     3 slots: head top-3 (baseline)
  head2_lookup1             3 slots: head top-2 + lookup's first candidate (equal slots)
  head3_lookup1             4 slots: head top-3 + lookup's first candidate (free extra slot)

Usage (Amarel, eagle env, PYTHONPATH=$UP:$IMPL):
  python lookup_overlap.py --probe probe.jsonl --run-dir online_set/set --out out.json
"""

import argparse
import json

import numpy as np
from transformers import AutoTokenizer

from train_joint import encode

STATES = ["init", "round_049", "round_099"]


def lookup_candidates(ids, max_n=3, k=3):
    """ids: list of token ids. Returns cand[c] (list of up to k tokens) proposed after context
    ids[:c+1], using only earlier occurrences inside ids[:c+1]."""
    seen = [dict() for _ in range(max_n + 1)]   # seen[n][ngram] -> next tokens, oldest first
    out = []
    for c in range(len(ids)):
        if c >= 1:                               # ngrams ending at c-1 now have a known next token
            for n in range(1, max_n + 1):
                if c - n >= 0:
                    seen[n].setdefault(tuple(ids[c - n:c]), []).append(ids[c])
        cand = []
        for n in range(max_n, 0, -1):
            if c - n + 1 < 0:
                continue
            for t in reversed(seen[n].get(tuple(ids[c - n + 1:c + 1]), [])):
                if t not in cand:
                    cand.append(t)
                if len(cand) == k:
                    break
            if len(cand) == k:
                break
        out.append(cand)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--run-dir", required=True, help="online_set arm folder with probe/*.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    rows = [json.loads(l) for l in open(args.probe) if l.strip()]
    look, next_tok = [], []
    for r in rows:                               # same per-row encoding as online_set.py's probe
        for ids, mask in encode([r], tok):
            ids, mask = ids.tolist(), mask.bool().tolist()
            mask[-1] = False                     # sel[:, -1] = False in target_batch
            cand = lookup_candidates(ids)
            for j in range(len(ids)):
                if mask[j]:
                    c = cand[j + 1]              # context x_0..x_{j+1}
                    look.append((c + [-1, -1, -1])[:3])
                    next_tok.append(ids[j + 2] if j + 2 < len(ids) else -1)
    look = np.array(look)
    np.savez_compressed(args.out.replace(".json", "_cands.npz"), look=look.astype(np.int32))
    meta = np.load(f"{args.run_dir}/probe/meta.npz")
    y, spider = meta["y"], meta["spider"]
    assert len(y) == len(look), (len(y), len(look))
    print(f"{len(y)} positions; target token equals the logged next token at {np.mean(np.array(next_tok) == y):.3f}")

    res = {}
    for state in STATES:
        top3 = np.load(f"{args.run_dir}/probe/{state}.npz")["top3"][0]      # set arm head 1, [P, 3]
        h1 = top3[:, 0] == y
        h3 = (top3 == y[:, None]).any(1)
        h2 = (top3[:, :2] == y[:, None]).any(1)
        l1 = look[:, 0] == y
        for name, m in (("gsm", ~spider), ("spider", spider)):
            res[f"{state}/{name}"] = {
                "positions": int(m.sum()),
                "lookup_any": float((look[m, 0] >= 0).mean()),
                "lookup_top1": float(l1[m].mean()),
                "head_top1": float(h1[m].mean()),
                "head_top3": float(h3[m].mean()),
                "lookup1_and_head1_wrong": float((l1 & ~h1)[m].mean()),
                "lookup1_not_in_head3": float((l1 & ~h3)[m].mean()),
                "head3": float(h3[m].mean()),
                "head2_lookup1": float((h2 | l1)[m].mean()),
                "head3_lookup1": float((h3 | l1)[m].mean()),
            }
    json.dump(res, open(args.out, "w"), indent=1)
    keys = list(next(iter(res.values())))
    print("| state/domain | " + " | ".join(keys) + " |")
    print("|---|" + "---|" * len(keys))
    for k, v in res.items():
        print(f"| {k} | " + " | ".join(f"{v[x]:.4f}" if isinstance(v[x], float) else str(v[x]) for x in keys) + " |")


if __name__ == "__main__":
    main()
