"""Build a mixed stream from the switch stream's chunks, optionally with extra domains.

The switch stream has 100 chunks: 0-49 GSM8K, 50-99 Spider.

Two domains (no extra files): mixed chunk t takes half of GSM8K chunk t // 2 and the same half
of Spider chunk 50 + t // 2 (first half for even t, second half for odd t), shuffled with a
fixed seed. Same prompts and target text, same 100 rounds of about 40 prompts.

Extra domains (gen_domain.py's <domain>_stream.jsonl / _probe.jsonl): with D domains in all,
each round takes the next 40 // D rows of each domain (GSM8K and Spider rows in stream
order), shuffled with seed t. Also writes <out dir>/probe.jsonl: the first 400 // D GSM8K and
Spider rows of the old probe plus each extra domain's probe rows (up to 400 // D).

Every row gets a "domain" field.

Usage: python make_mixed.py <switch chunk dir> <out dir> [--probe old_probe.jsonl --extra a_stream.jsonl ...]
"""

import argparse
import json
import os
import random


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def chunk(d, c):
    return read(os.path.join(d, f"chunk_{c:03d}_with_assist.jsonl"))


def half(rows, t):
    m = len(rows) // 2
    return rows[:m] if t % 2 == 0 else rows[m:]


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--probe", help="old 2-domain probe.jsonl (needed with --extra)")
    ap.add_argument("--extra", nargs="*", default=[], help="<domain>_stream.jsonl files from gen_domain.py")
    ap.add_argument("--base", default="gsm8k,spider", help="switch-stream domains to include ('' for none)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.extra:
        for t in range(100):
            rows = ([dict(r, domain="gsm8k") for r in half(chunk(args.src, t // 2), t)]
                    + [dict(r, domain="spider") for r in half(chunk(args.src, 50 + t // 2), t)])
            random.Random(t).shuffle(rows)
            write(os.path.join(args.out, f"chunk_{t:03d}_with_assist.jsonl"), rows)
        print(f"wrote 100 mixed chunks to {args.out}")
        return

    switch = {"gsm8k": range(50), "spider": range(50, 100)}
    base = [d for d in args.base.split(",") if d]
    pools = {d: [dict(r, domain=d) for c in switch[d] for r in chunk(args.src, c)] for d in base}
    for p in args.extra:
        rows = read(p)
        pools[rows[0]["domain"]] = rows
    per = 40 // len(pools)
    for d, rows in pools.items():
        assert len(rows) >= 100 * per, (d, len(rows), 100 * per)
    for t in range(100):
        rows = [r for d in pools for r in pools[d][t * per:(t + 1) * per]]
        random.Random(t).shuffle(rows)
        write(os.path.join(args.out, f"chunk_{t:03d}_with_assist.jsonl"), rows)
    old = read(args.probe) if base else []
    probe = [r for d in base for r in [x for x in old if x["domain"] == d][:400 // len(pools)]]
    for p in args.extra:
        probe += read(p.replace("_stream.jsonl", "_probe.jsonl"))[:400 // len(pools)]
    write(os.path.join(args.out, "probe.jsonl"), probe)
    print(f"wrote 100 chunks of {per} rows per domain ({', '.join(pools)}) and a {len(probe)}-row probe to {args.out}")


if __name__ == "__main__":
    main()
