"""Build a mixed GSM8K + Spider stream from the switch stream's chunks.

The switch stream has 100 chunks: 0-49 GSM8K, 50-99 Spider. Mixed chunk t takes half of
GSM8K chunk t // 2 and the same half of Spider chunk 50 + t // 2 (first half for even t,
second half for odd t), shuffled with a fixed seed. Same prompts and target text, same 100
rounds of about 40 prompts; every row gets a "domain" field.

Usage: python make_mixed.py <switch chunk dir> <out dir>
"""

import json
import os
import random
import sys


def read(d, c):
    with open(os.path.join(d, f"chunk_{c:03d}_with_assist.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def half(rows, t):
    m = len(rows) // 2
    return rows[:m] if t % 2 == 0 else rows[m:]


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for t in range(100):
        rows = ([dict(r, domain="gsm8k") for r in half(read(src, t // 2), t)]
                + [dict(r, domain="spider") for r in half(read(src, 50 + t // 2), t)])
        random.Random(t).shuffle(rows)
        with open(os.path.join(out, f"chunk_{t:03d}_with_assist.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote 100 mixed chunks to {out}")


if __name__ == "__main__":
    main()
