"""Build a recurring-workload stream: domain blocks, with the first domain coming back.

Rounds 0-19 GSM8K, 20-39 Spider, 40-59 CNN/DM, 60-79 WMT14 De->En, 80-99 GSM8K again; 40
prompts per round, never repeated (the GSM8K return uses later GSM8K rows). GSM8K and Spider
rows come from the switch stream's chunks in stream order, CNN/DM and WMT from gen_domain.py.
Score with the 4-domain probe (mixed4_chunks/probe.jsonl). Every row gets a "domain" field.

--blocks picks another order, e.g. code,math,ende,enzh,code for the hard domains (the first
domain then needs 1600 stream rows: gen_domain.py --n-stream 1700).

Usage: python make_recurring.py <switch chunk dir> <domains dir> <out dir> [--blocks a,b,c,d,a]
"""

import argparse
import json
import os

BLOCKS = "gsm8k,spider,cnndm,wmt,gsm8k"
ROUNDS_PER_BLOCK, PER_ROUND = 20, 40


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("doms")
    ap.add_argument("out")
    ap.add_argument("--blocks", default=BLOCKS)
    args = ap.parse_args()
    blocks = args.blocks.split(",")
    os.makedirs(args.out, exist_ok=True)
    chunk = lambda c: read(os.path.join(args.src, f"chunk_{c:03d}_with_assist.jsonl"))
    switch = {"gsm8k": range(50), "spider": range(50, 100)}
    pools = {d: ([dict(r, domain=d) for c in switch[d] for r in chunk(c)] if d in switch
                 else read(os.path.join(args.doms, f"{d}_stream.jsonl"))) for d in dict.fromkeys(blocks)}
    used = {d: 0 for d in pools}
    for b, d in enumerate(blocks):
        for i in range(ROUNDS_PER_BLOCK):
            rows = pools[d][used[d]:used[d] + PER_ROUND]
            assert len(rows) == PER_ROUND, (d, used[d], len(pools[d]))
            used[d] += PER_ROUND
            t = b * ROUNDS_PER_BLOCK + i
            with open(os.path.join(args.out, f"chunk_{t:03d}_with_assist.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    print(f"wrote {len(blocks) * ROUNDS_PER_BLOCK} chunks to {args.out}: {' -> '.join(blocks)}; rows used {used}")


if __name__ == "__main__":
    main()
