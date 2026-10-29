"""Why is the head weak on the hard domains? Break probe coverage down by token type.

For each probe position (head position j sees x_0..x_{j+1}, target token y): token type of y
(byte-fallback: UTF-8 lead byte / continuation byte; word start "▁..."; word piece; digit or
punctuation), position in the response, whether prompt lookup's first candidate is y
(copyable), and whether the last context token x_{j+1} is a byte. Reports share of positions
and top-3 coverage per type for: the untrained head, a gentle head and an aggressive head at
the end of the stream, plus the head's probability on y (q).

Usage (Amarel, eagle env, PYTHONPATH=$UP:$IMPL):
  python diag_hard.py --base-model-path ... --probe hard_chunks/probe.jsonl \
      --gentle online_set/labeled_g_hard:-1 --aggressive online_set/single_v2_hard --round 99 --out diag.md
"""

import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer

from lookup_overlap import lookup_candidates
from train_joint import encode


def load(spec, tag):
    d, _, h = spec.partition(":")
    z = np.load(os.path.join(d, "probe", f"{tag}.npz"))
    return z["top3"][int(h or 0)], z["qy"][int(h or 0)].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--gentle", required=True)
    ap.add_argument("--aggressive", required=True)
    ap.add_argument("--round", type=int, default=99)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model_path, use_fast=False)
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    rows = [json.loads(l) for l in open(args.probe) if l.strip()]
    last, look, rpos = [], [], []                      # per probe position, same order as online_set.py
    for r in rows:
        for ids, mask in encode([r], tok):
            ids, mask = ids.tolist(), mask.bool().tolist()
            mask[-1] = False
            cand = lookup_candidates(ids, k=1)
            js = [j for j in range(len(ids)) if mask[j]]
            for n, j in enumerate(js):
                last.append(ids[j + 1])
                look.append(cand[j + 1][0] if cand[j + 1] else -1)
                rpos.append(n)
    meta = np.load(os.path.join(args.gentle.partition(":")[0], "probe", "meta.npz"))
    y, dom, names = meta["y"], meta["domain"], [str(n) for n in meta["domains"]]
    last, look, rpos = np.array(last), np.array(look), np.array(rpos)
    assert len(last) == len(y), (len(last), len(y))

    def kind(t):
        p = pieces[t]
        if p.startswith("<0x") and p.endswith(">"):
            b = int(p[3:-1], 16)
            return "byte: continuation" if 0x80 <= b <= 0xBF else "byte: lead"
        s = p.lstrip("▁")
        if s and all(not c.isalpha() for c in s):
            return "digit/punct"
        if not s.isascii():
            return "non-ASCII piece"
        return "word start" if p.startswith("▁") else "word piece"
    ky = np.array([kind(t) for t in y])
    last_byte = np.array([pieces[t].startswith("<0x") for t in last])

    heads = {"untrained": load(args.gentle, "init"),
             "gentle": load(args.gentle, f"round_{args.round:03d}"),
             "aggressive": load(args.aggressive, f"round_{args.round:03d}")}
    cov = {k: (v[0] == y[:, None]).any(-1) for k, v in heads.items()}
    lines = [f"# Hard-domain diagnosis (round {args.round}; gentle = {args.gentle}, aggressive = {args.aggressive})", ""]

    def table(title, groups, m):
        out = [f"### {title}", "", "| group | share | " + " | ".join(f"{k} top-3" for k in heads)
               + " | gentle q(y) | lookup copyable |", "|---|---|" + "---|" * (len(heads) + 2)]
        for g, gm in groups:
            s = m & gm
            if s.sum() < 20:
                continue
            out.append(f"| {g} | {s.sum() / m.sum():.3f} | " + " | ".join(f"{cov[k][s].mean():.3f}" for k in heads)
                       + f" | {heads['gentle'][1][s].mean():.3f} | {(look[s] == y[s]).mean():.3f} |")
        return out + [""]

    for d, n in enumerate(names):
        m = dom == d
        lines += [f"## {n} ({m.sum()} positions; top-3 untrained {cov['untrained'][m].mean():.3f}, "
                  f"gentle {cov['gentle'][m].mean():.3f}, aggressive {cov['aggressive'][m].mean():.3f})", ""]
        lines += table("by target token type", [(k, ky == k) for k in sorted(set(ky[m]))], m)
        lines += table("by position in the response",
                       [("0–7", rpos < 8), ("8–31", (rpos >= 8) & (rpos < 32)), ("32–127", (rpos >= 32) & (rpos < 128)),
                        ("128+", rpos >= 128)], m)
        lines += table("by copyability and context",
                       [("lookup's guess is right", look == y), ("lookup guesses, wrong", (look >= 0) & (look != y)),
                        ("lookup has nothing", look < 0), ("last context token is a byte", last_byte),
                        ("last context token is not a byte", ~last_byte)], m)
        miss = m & ~cov["gentle"]
        top_miss = sorted(((int((y[miss] == t).sum()), pieces[t]) for t in set(y[miss].tolist())), reverse=True)[:12]
        lines += ["Most frequent targets the gentle head misses: " + ", ".join(f"`{p}` ({c})" for c, p in top_miss), ""]
    text = "\n".join(lines)
    open(args.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
