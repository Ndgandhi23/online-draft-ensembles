"""Generate teacher responses and cache the frozen head's FFN inputs (no training).

Teacher: Vicuna-7B-v1.3 in 4-bit (12 GB GPU), greedy decoding. The public EAGLE-1 head has
attention, fc and embeddings frozen in every run, so for each position j we only need:

    ffn_in[j]  = residual stream entering the head's FFN (after fc + frozen attention)
    tgt[j]     = teacher's last hidden state h_{j+1}   (EAGLE regression target)
    label[j]   = argmax lm_head(h_{j+1})               (teacher greedy token)
    pid[j]     = prompt id (for bootstrap over prompts)
    ent[j]     = teacher entropy at h_{j+1}

Everything downstream trains/evaluates the FFN on these tensors alone.

    python code/01_cache.py --n-train 1200 --n-gsm-test 300 --n-spider 300

Broad-domain splits (added 2026-10-23; all single-turn USER prompts in the Vicuna template):
    sharegpt_train / sharegpt_val : first human turn of ShareGPT conversations, from
        anon8231489123/ShareGPT_Vicuna_unfiltered (ShareGPT_V3_unfiltered_cleaned_split.json).
        Filter: non-empty first human turn, 10..1500 chars, "English-ish" = >=90% ASCII characters.
        Shuffle with seed 0; val = the n_val prompts right after the n_train train prompts (disjoint).
    mtbench   : 80 first-turn questions (HuggingFaceH4/mt_bench_prompts)
    humaneval : 164 problems (openai_humaneval), "Complete the following Python function:\n" + prompt
    alpaca    : tatsu-lab/alpaca, 200 (seed 0), instruction (+ "\n\n" + input if present)
    cnndm     : abisee/cnn_dailymail 3.0.0 test, 200 (seed 0), "Summarize the following article:\n" + article[:2000]
    nq        : google-research-datasets/nq_open validation, 200 (seed 0), the question
    python code/01_cache.py --sets sharegpt_train,sharegpt_val,mtbench,humaneval,alpaca,cnndm,nq --max-new 200 --bs 24
"""

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, "cache")
SYS = ("A chat between a curious user and an artificial intelligence assistant. "
       "The assistant gives helpful, detailed, and polite answers to the user's questions.")
H, NH, HD = 4096, 32, 128


def prompt_gsm(q):
    return f"{SYS} USER: {q.strip()} ASSISTANT:"


def prompt_spider(q, db):
    return f"{SYS} USER: Write a SQL query for the database '{db}' that answers: {q.strip()} ASSISTANT:"


def prompt_mbpp(text):
    return f"{SYS} USER: Write a Python function for this task: {text.strip()} ASSISTANT:"


def prompt_plain(q):
    return f"{SYS} USER: {q.strip()} ASSISTANT:"


def _sharegpt_prompts(args):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("anon8231489123/ShareGPT_Vicuna_unfiltered",
                           "ShareGPT_V3_unfiltered_cleaned_split.json", repo_type="dataset")
    with open(path) as f:
        data = json.load(f)
    qs = []
    for c in data:
        turns = [t for t in c.get("conversations", []) if t.get("from") == "human"]
        if not turns:
            continue
        q = (turns[0].get("value") or "").strip()
        if not (10 <= len(q) <= 1500):
            continue
        if sum(ch.isascii() for ch in q) < 0.9 * len(q):
            continue
        qs.append(q)
    import random
    random.Random(0).shuffle(qs)
    n_tr, n_va = args.n_sharegpt_train, args.n_sharegpt_val
    print(f"sharegpt: {len(qs)} prompts after filtering", flush=True)
    assert len(qs) >= n_tr + n_va + (args.n_sharegpt_more if "sharegpt_more" in args.sets else 0)
    more = qs[n_tr + n_va:n_tr + n_va + args.n_sharegpt_more]   # E9: pool indices 3300..12299 with defaults
    return qs[:n_tr], qs[n_tr:n_tr + n_va], more


def get_prompts(args):
    sets = [x.strip() for x in args.sets.split(",") if x.strip()]
    out = {}
    if "train" in sets or "gsm_test" in sets:
        gsm = load_dataset("openai/gsm8k", "main")
        if "train" in sets:
            out["train"] = [prompt_gsm(r["question"]) for r in gsm["train"].select(range(args.n_train))]
        if "gsm_test" in sets:
            out["gsm_test"] = [prompt_gsm(r["question"]) for r in gsm["test"].select(range(args.n_gsm_test))]
    if "spider" in sets:
        spider = load_dataset("xlangai/spider", split="validation")
        out["spider"] = [prompt_spider(r["question"], r["db_id"])
                         for r in spider.shuffle(seed=0).select(range(args.n_spider))]
    if "spider_train" in sets:
        st = load_dataset("xlangai/spider", split="train")
        out["spider_train"] = [prompt_spider(r["question"], r["db_id"])
                               for r in st.shuffle(seed=0).select(range(args.n_spider_train))]
    if "mbpp" in sets:
        try:
            mb = load_dataset("google-research-datasets/mbpp", "full", split="test")
        except Exception as e:
            print("mbpp 'full' failed:", e, "-> trying 'mbpp'", flush=True)
            mb = load_dataset("google-research-datasets/mbpp", "mbpp", split="test")
        out["mbpp"] = [prompt_mbpp(r["text"]) for r in mb.select(range(min(args.n_mbpp, len(mb))))]
    if "sharegpt_train" in sets or "sharegpt_val" in sets or "sharegpt_more" in sets:
        tr, va, more = _sharegpt_prompts(args)
        if "sharegpt_more" in sets:
            # E9: pool indices [n_tr+n_va, n_tr+n_va+n_more). --shard i/n takes a contiguous slice; the global pool
            # index of every prompt is written to cache/sharegpt_more{tag}_pool.json (pids inside the .pt stay shard-local).
            base = args.n_sharegpt_train + args.n_sharegpt_val; i, n = (int(x) for x in args.shard.split("/"))
            sz = math.ceil(len(more) / n); lo, hi = i * sz, min(len(more), (i + 1) * sz)
            out["sharegpt_more"] = [prompt_plain(q) for q in more[lo:hi]]
            json.dump(list(range(base + lo, base + hi)), open(os.path.join(CACHE, f"sharegpt_more{args.tag}_pool.json"), "w"))
        if "sharegpt_train" in sets:
            out["sharegpt_train"] = [prompt_plain(q) for q in tr]
        if "sharegpt_val" in sets:
            out["sharegpt_val"] = [prompt_plain(q) for q in va]
    if "mtbench" in sets:
        mt = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
        out["mtbench"] = [prompt_plain(r["prompt"][0]) for r in mt.select(range(min(args.n_mtbench, len(mt))))]
    if "humaneval" in sets:
        he = load_dataset("openai_humaneval", split="test")
        out["humaneval"] = [prompt_plain("Complete the following Python function:\n" + r["prompt"])
                            for r in he.select(range(min(args.n_humaneval, len(he))))]
    if "alpaca" in sets:
        al = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=0).select(range(args.n_alpaca))
        out["alpaca"] = [prompt_plain(r["instruction"] + (("\n\n" + r["input"]) if r["input"].strip() else ""))
                         for r in al]
    if "cnndm" in sets:
        cn = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test").shuffle(seed=0).select(range(args.n_cnndm))
        out["cnndm"] = [prompt_plain("Summarize the following article:\n" + r["article"][:2000]) for r in cn]
    if "nq" in sets:
        nq = load_dataset("google-research-datasets/nq_open", split="validation").shuffle(seed=0).select(range(args.n_nq))
        out["nq"] = [prompt_plain(r["question"]) for r in nq]
    unknown = set(sets) - set(out)
    assert not unknown, f"unknown sets {unknown}"
    return {k: out[k] for k in sets}


# ---------------------------------------------------------------- frozen head front-end

def rope(x, pos):
    # x: [1, NH, L, HD]; HF Llama half-split convention, base 10000
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2, device=x.device).float() / HD))
    f = torch.outer(pos.float(), inv)
    emb = torch.cat([f, f], -1)
    cos, sin = emb.cos()[None, None].to(x.dtype), emb.sin()[None, None].to(x.dtype)
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class Frontend(torch.nn.Module):
    """fc + frozen attention of the EAGLE-1 head; returns the residual entering the FFN."""

    def __init__(self, sd, emb_first=True):
        super().__init__()
        self.emb_first = emb_first
        g = lambda k: sd[k].half().cuda()
        self.embed = g("embed_tokens.weight")
        self.fc_w, self.fc_b = g("fc.weight"), g("fc.bias")
        self.q, self.k, self.v, self.o = (g(f"layers.0.self_attn.{n}_proj.weight") for n in "qkvo")

    @torch.no_grad()
    def forward(self, ids, h):
        """ids, h: [L] / [L, H] for one sequence. Returns ffn_in [L-1, H] for positions j=0..L-2."""
        e = self.embed[ids[1:]]
        inp = torch.cat([e, h[:-1]], -1) if self.emb_first else torch.cat([h[:-1], e], -1)
        x = F.linear(inp, self.fc_w, self.fc_b)
        L = x.shape[0]
        sp = lambda t: t.view(1, L, NH, HD).transpose(1, 2)
        pos = torch.arange(L, device=x.device)
        q, k, v = rope(sp(F.linear(x, self.q)), pos), rope(sp(F.linear(x, self.k)), pos), sp(F.linear(x, self.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return x + F.linear(a.transpose(1, 2).reshape(L, H), self.o)


# ---------------------------------------------------------------- generation

@torch.no_grad()
def generate(model, tok, prompts, max_new, bs):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    def run(idx):
        # OOM-safe: on CUDA OOM (long prompts at large bs) split the batch in half and retry.
        oom = False
        try:
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            oom = True
        if oom:   # retry outside the except block so the failed batch's tensors are freed
            enc = gen = None
            torch.cuda.empty_cache()
            assert len(idx) > 1, "OOM with a single prompt"
            h = len(idx) // 2
            run(idx[:h]); run(idx[h:])
            return
        gen = gen[:, enc.input_ids.shape[1]:]
        for r, i in enumerate(idx):
            p = enc.input_ids[r][enc.attention_mask[r].bool()].tolist()
            g = gen[r].tolist()
            if tok.eos_token_id in g:
                g = g[: g.index(tok.eos_token_id) + 1]
            else:
                while g and g[-1] == tok.pad_token_id:
                    g.pop()
            out[i] = (p, g)

    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        run(idx)
        print(f"  generated {min(s + bs, len(order))}/{len(order)}", flush=True)
    return out


@torch.no_grad()
def featurize(model, front, lm_head, seqs, fb=8):
    # Teacher prefill is dominated by 4-bit dequantization (~1 s per call), so batch it.
    # Right padding is exact for a causal model at the valid positions.
    torch.cuda.empty_cache()   # generate() leaves a big reserved cache; near 12 GB the allocator thrashes
    ffn_in, tgt, label, pid, ent = [], [], [], [], []
    for s0 in range(0, len(seqs), fb):
        chunk = seqs[s0:s0 + fb]
        Lm = max(len(p) + len(g) for p, g in chunk)
        ids_b = torch.zeros(len(chunk), Lm, dtype=torch.long, device="cuda")
        am = torch.zeros_like(ids_b)
        for r, (p, g) in enumerate(chunk):
            ids_b[r, :len(p) + len(g)] = torch.tensor(p + g); am[r, :len(p) + len(g)] = 1
        hb = model.model(input_ids=ids_b, attention_mask=am, use_cache=False).last_hidden_state   # post-norm, what lm_head sees
        for r, (p, g) in enumerate(chunk):
            L, P = len(p) + len(g), len(p)
            ids, h = ids_b[r, :L], hb[r, :L]
            x = front(ids, h)                                        # [L-1, H], position j
            lo, hi = max(P - 2, 0), L - 2                            # j+2 >= P (label in response), j+1 <= L-2
            if hi <= lo:
                continue
            sl = slice(lo, hi)
            t = h[1:][sl]
            lg = F.linear(t, lm_head).float()
            lp = lg.log_softmax(-1)
            ffn_in.append(x[sl].cpu()); tgt.append(t.cpu())
            label.append(lg.argmax(-1).cpu()); ent.append(-(lp.exp() * lp).sum(-1).half().cpu())
            pid.append(torch.full((hi - lo,), s0 + r, dtype=torch.int32))
    return dict(ffn_in=torch.cat(ffn_in), tgt=torch.cat(tgt), label=torch.cat(label).int(),
                pid=torch.cat(pid), ent=torch.cat(ent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-gsm-test", type=int, default=300)
    ap.add_argument("--n-spider", type=int, default=300)
    ap.add_argument("--n-spider-train", type=int, default=1200)
    ap.add_argument("--n-mbpp", type=int, default=400)
    ap.add_argument("--n-sharegpt-train", type=int, default=3000)
    ap.add_argument("--n-sharegpt-val", type=int, default=300)
    ap.add_argument("--n-sharegpt-more", type=int, default=9000)
    ap.add_argument("--shard", default="0/1", help="i/n: shard of sharegpt_more (use with --tag _i)")
    ap.add_argument("--n-mtbench", type=int, default=80)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--n-alpaca", type=int, default=200)
    ap.add_argument("--n-cnndm", type=int, default=200)
    ap.add_argument("--n-nq", type=int, default=200)
    ap.add_argument("--sets", default="train,gsm_test,spider")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(os.path.join(CACHE, "vicuna"), use_fast=False, padding_side="left")
    tok.pad_token = tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(
        os.path.join(CACHE, "vicuna"), dtype=torch.float16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16)).eval()
    lm_head = model.lm_head.weight.detach().half()
    lm_path = os.path.join(CACHE, "lm_head.pt")
    if not os.path.exists(lm_path):
        torch.save(lm_head.cpu(), lm_path)
    front = Frontend(torch.load(os.path.join(CACHE, "eagle_head", "pytorch_model.bin"), map_location="cpu"))
    print("GPU mem after load (GB):", torch.cuda.memory_allocated() / 2**30, flush=True)

    for name, prompts in get_prompts(args).items():
        t0 = time.time()
        print(f"[{name}] {len(prompts)} prompts", flush=True)
        seqs = generate(model, tok, prompts, args.max_new, args.bs)
        with open(os.path.join(CACHE, f"responses_{name}{args.tag}.jsonl"), "w") as f:
            for p, g in seqs:
                f.write(json.dumps({"prompt": tok.decode(p), "response": tok.decode(g)}) + "\n")
        d = featurize(model, front, lm_head, seqs)
        torch.save(d, os.path.join(CACHE, f"{name}{args.tag}.pt"))
        print(f"[{name}] positions={len(d['label'])}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
