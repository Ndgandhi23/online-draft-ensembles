"""Queue item 7: real EAGLE tree decoding per prompt for heads that differ only in data order.

Loads Vicuna-7B with EAGLE's 26-node tree (mc_sim_7b_63) once, then for each probe prompt runs
greedy tree decoding with every head in turn (the start checkpoint, then h1..h3 from a `set` run),
interleaved per prompt so GPU drift hits all heads alike. Head 1 is decoded a second time at the
end of each prompt to measure timing noise for the same head.

Greedy verification is lossless, so every head should produce the same text; we store a hash of
the output to check that (fp16 tree attention can break ties differently, which we count).

Per prompt x head it records: domain, new tokens, steps, mean accepted length (tokens per target
pass, upstream's definition), wall time, tokens/s, output hash.

With --probs-out it first rescores the probe with each head's top-3 probabilities (queue item 8).

Queue item 10: --verify typical swaps greedy verification for Medusa's typical acceptance
(arXiv 2401.10774): a drafted token x is accepted if p_T(x) > min(eps, alpha * exp(-H(p_T))), with p_T the
target's distribution at temperature T. Among candidates with the longest accepted prefix, the one
with the highest target likelihood wins (as in Medusa). The bonus token stays greedy, so decoding is
deterministic and the head is the only thing that changes the output. Rows then also store the
generated token ids and the target's log-prob (T = 1) of the emitted tokens.

Run from upstream/EAGLE on a GPU node (never the login node).

Usage: python decode_order.py --run-dir <online_set/set_g_mixed4> --start-ckpt <ckpts/vicuna/eagle_official>
          --config <dir with config.json> --probe <probe.jsonl> --out <out.jsonl> [--n 400] [--max-new 512]
"""

import argparse
import hashlib
import json
import os
import time

import torch
from fastchat.model import get_conversation_template

from eagle.model.ea_model import EaModel
from eagle.model.choices import mc_sim_7b_63
import evaluation
from evaluation import ea_forward

STEP_LP = []        # per-step (sum target log-prob at T=1, n tokens) of emitted tokens, typical mode


def make_typical(temp, eps, alpha):
    def typical_posterior(logits, candidates, logits_processor, *rest):
        cand = candidates[:, 1:].to(logits.device)                    # [C, D-1], -1 = padding
        lg = logits[:, :-1].float()
        p = torch.softmax(lg / temp, dim=-1)
        pc = torch.gather(p, -1, cand.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        ent = -(p * torch.log(p + 1e-5)).sum(-1)
        thr = torch.minimum(torch.full_like(ent, eps), alpha * torch.exp(-ent))
        mask = ((pc > thr) & (cand >= 0)).int()
        acc_len = torch.cumprod(mask, dim=1).sum(dim=1)
        acc = acc_len.max()
        if acc == 0:
            best = torch.tensor(0, dtype=torch.long, device=candidates.device)
        else:
            idx = torch.where(acc_len == acc)[0]
            ll = torch.log(pc[idx, :acc]).sum(-1)
            best = idx[torch.argmax(ll)].to(torch.long)
        bonus_logits = logits[best, acc]
        lp1 = torch.log_softmax(logits[best, : acc + 1].float(), dim=-1)
        toks = torch.cat([cand[best, :acc], torch.argmax(bonus_logits)[None]])
        STEP_LP.append((float(lp1.gather(-1, toks[:, None]).sum()), int(acc) + 1))
        return best, acc, bonus_logits
    return typical_posterior


def load_state(path):
    if os.path.isdir(path):
        path = os.path.join(path, "pytorch_model.bin")
    return {k: v.half().cuda() for k, v in torch.load(path, map_location="cpu").items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--start-ckpt", required=True)
    ap.add_argument("--config", required=True, help="EAGLE head dir with config.json (official head)")
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--verify", choices=["greedy", "typical"], default="greedy")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--eps", type=float, default=0.09)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--probs-out", help="item 8: first rescore the probe with top-3 probabilities (probe_probs.py)")
    args = ap.parse_args()

    if args.probs_out and not os.path.exists(args.probs_out):     # before EaModel, so only one 7B copy is loaded
        from probe_probs import score
        score(args.run_dir, args.start_ckpt, args.base_model_path, args.probe, args.probs_out)

    if args.verify == "typical":
        evaluation.evaluate_posterior = make_typical(args.temp, args.eps, args.alpha)   # ea_forward looks it up at call time

    model = EaModel.from_pretrained(base_model_path=args.base_model_path, ea_model_path=args.config,
                                    torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
    model.eval()
    tok = model.get_tokenizer()
    heads = {"start": load_state(args.start_ckpt)}
    for k in (1, 2, 3):
        heads[f"h{k}"] = load_state(os.path.join(args.run_dir, f"h{k}_final.bin"))
    order = ["start", "h1", "h2", "h3", "h1"]      # last h1 = repeat, for timing noise

    rows = [json.loads(l) for l in open(args.probe) if l.strip()][: args.n]
    done = set()
    if os.path.exists(args.out):                    # resume after preemption
        for l in open(args.out):
            r = json.loads(l)
            done.add((r["i"], r["head"], r["rep"]))
    f = open(args.out, "a")

    def prompt_ids(r):
        conv = get_conversation_template("vicuna")
        user = next(t for role, t in r["conversations"] if role == "USER")
        conv.append_message(conv.roles[0], user)
        conv.append_message(conv.roles[1], None)
        return tok([conv.get_prompt()], return_tensors="pt", max_length=2000, truncation=True).to("cuda")

    # warm-up (CUDA kernels, tree buffers), not recorded
    model.ea_layer.load_state_dict(heads["start"], strict=True)
    ea_forward(prompt_ids(rows[0]), model, tok, 64, tree_choices=mc_sim_7b_63, logits_processor=None, max_steps=64)

    for i, r in enumerate(rows):
        inp = prompt_ids(r)
        seen = {}
        for name in order:
            rep = seen.get(name, 0)
            seen[name] = rep + 1
            if (i, name, rep) in done:
                continue
            model.ea_layer.load_state_dict(heads[name], strict=True)
            STEP_LP.clear()
            torch.cuda.synchronize()
            t0 = time.time()
            out, new_tok, steps, acc = ea_forward(inp, model, tok, args.max_new, tree_choices=mc_sim_7b_63,
                                                  logits_processor=None, max_steps=512)
            torch.cuda.synchronize()
            dt = time.time() - t0
            gen = out[0, inp.input_ids.shape[1]:].tolist()
            rec = dict(i=i, id=r.get("id"), domain=r.get("domain"),
                       head=name, rep=rep, new_tokens=int(new_tok), steps=len(acc),
                       accept_len=sum(acc) / max(len(acc), 1), wall_s=dt, tok_s=int(new_tok) / dt,
                       out_hash=hashlib.md5(str(gen).encode()).hexdigest()[:12])
            if args.verify == "typical":
                rec.update(verify="typical", temp=args.temp, eps=args.eps, alpha=args.alpha, gen=gen,
                           lp_sum=sum(a for a, _ in STEP_LP), lp_n=sum(b for _, b in STEP_LP))
            f.write(json.dumps(rec) + "\n")
            f.flush()
        if i % 20 == 0:
            print(f"prompt {i}/{len(rows)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
