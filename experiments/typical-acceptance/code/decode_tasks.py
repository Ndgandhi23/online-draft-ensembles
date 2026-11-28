"""Typical-acceptance sweep: EAGLE tree decoding per prompt for order-only heads, saving per-token detail.

Same decoding as ../../online-set/code/decode_order.py (Vicuna-7B, EAGLE-1, 26-node tree mc_sim_7b_63,
one model, heads swapped in per prompt), with:
  --verify greedy | sample (EAGLE-1's lossless tree rejection sampling at T = --temp, with the bonus-token
                             temperature fix in make_sample: output distribution is the target's; random and
                             torch seeded from --seed and the prompt before each prompt x head, so every
                             head starts from the same random stream) | typical (Medusa rule: keep a drafted token if p_T(x) > min(eps, alpha * exp(-H(p_T))),
                             T = --temp; longest accepted prefix wins, ties by target likelihood; the extra
                             token after each run is greedy, so decoding is deterministic)
  --heads    which heads to decode, in order (start, h1, h2, h3; a repeated name = determinism check)
  prompts may carry "assistant_prefix" (code: EvalPlus's forced response start) and "gold" (GSM8K),
  both passed through.

Per row (one per prompt x head): as decode_order.py plus
  text                decoded output (without the assistant prefix)
  tok                 output token ids
  lp, ent             per output token from gen[1:]: target log-prob and entropy at T = 1
                      (gen[0] comes from the prefill, greedy, and has no entry)
  greedy, draft       per token: 1 if it was the target's argmax; 1 if it was an accepted draft token
                      (0 = the extra token after a run)
  step                per token: the decoding step it was decided in
  steps               per step: acc (accepted draft tokens), best (tree path index); typical also
                      p (target prob of each accepted / first rejected draft token, T = --temp) and
                      thr (the threshold at each depth)
A sidecar <out>.meta.json records the setting, GPU, versions, head and prompt file hashes.

Run from upstream/EAGLE on a GPU node (never the login node).
"""

import argparse
import hashlib
import json
import os
import platform
import random
import time

import torch
import transformers
from fastchat.model import get_conversation_template

from eagle.model.ea_model import EaModel
from eagle.model.choices import mc_sim_7b_63
import evaluation
from evaluation import ea_forward

REC = []        # per step, filled by the posterior functions


def _tokens(logits, cand, best, acc):
    """Emitted tokens decided this step: accepted draft tokens, then the greedy extra token."""
    bonus = torch.argmax(logits[best, acc])
    toks = torch.cat([cand[best, :acc], bonus[None]])
    lg = logits[best, : acc + 1].float()
    lsm = torch.log_softmax(lg, dim=-1)
    lp = lsm.gather(-1, toks[:, None]).squeeze(-1)
    ent = -(lsm.exp() * lsm).sum(-1)
    greedy = (toks == lg.argmax(-1))
    return toks, lp, ent, greedy


def make_greedy():
    def greedy_posterior(logits, candidates, logits_processor, *rest):
        cand = candidates[:, 1:].to(logits.device)
        mask = (cand == torch.argmax(logits[:, :-1], dim=-1)).int()
        acc_len = torch.cumprod(mask, dim=1).sum(dim=1)
        acc = acc_len.max()
        best = (torch.argmax(acc_len) if acc > 0 else torch.tensor(0, device=acc_len.device)).to(torch.long)
        toks, lp, ent, gr = _tokens(logits, cand, best, int(acc))
        REC.append(dict(acc=int(acc), best=int(best), toks=toks.tolist(), lp=lp.tolist(), ent=ent.tolist(),
                        greedy=gr.int().tolist()))
        return best, acc, logits[best, acc]
    return greedy_posterior


def make_typical(temp, eps, alpha):
    def typical_posterior(logits, candidates, logits_processor, *rest):
        cand = candidates[:, 1:].to(logits.device)                    # [C, D-1], -1 = padding
        p = torch.softmax(logits[:, :-1].float() / temp, dim=-1)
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
            best = idx[torch.argmax(torch.log(pc[idx, :acc]).sum(-1))].to(torch.long)
        a = int(acc)
        toks, lp, ent1, gr = _tokens(logits, cand, best, a)
        d = min(a + 1, cand.shape[1])                                  # accepted depths + first rejected one
        REC.append(dict(acc=a, best=int(best), toks=toks.tolist(), lp=lp.tolist(), ent=ent1.tolist(),
                        greedy=gr.int().tolist(), p=[round(x, 5) for x in pc[best, :d].tolist()],
                        thr=[round(x, 5) for x in thr[best, :d].tolist()]))
        return best, acc, logits[best, acc]
    return typical_posterior


def make_sample():
    """EAGLE-1's lossless tree rejection sampling (eagle/model/utils.py evaluate_posterior, sampling branch),
    copied with one fix: upstream samples the bonus token from softmax(logits) at T = 1 when no rejection
    happened at the last depth (all drafted tokens accepted, or a leaf); here it goes through
    logits_processor (T = --temp) like every other token, so the output distribution is the target's at T.
    Also guards two 0/0 cases upstream crashes on (NaN into multinomial): after removing already-tried
    siblings the draft's q has no mass left, or the residual max(p - q, 0) is empty. Both skip the
    residual update for that sibling (leaving p as is); probabilities are float32.
    Draws use Python's random (acceptance) and torch (bonus token); both are seeded per prompt x head."""
    def sample_posterior(logits, candidates, logits_processor, cart_candidates_prob, op, p_indices,
                         tree_candidates, b_indices):
        cart_candidates_prob = cart_candidates_prob.to(logits.device)
        accept_length = 1
        accept_cand = candidates[0][:1]
        best_candidate = 0
        adjustflag = False
        for i in range(1, candidates.shape[1]):
            if i != accept_length:
                break
            adjustflag = False
            is_eq = (candidates[:, :accept_length] == accept_cand).all(dim=1)
            fi = torch.nonzero(is_eq, as_tuple=True)[0][0]
            gt_logits = logits_processor(None, logits[fi, i - 1][None])[0]
            gtp = torch.softmax(gt_logits.float(), dim=0)
            seen = []
            for j in range(candidates.shape[0]):
                if not is_eq[j]:
                    continue
                x = candidates[j, i]
                xi = x.item()
                if xi in seen or xi == -1:
                    continue
                seen.append(xi)
                r = random.random()
                px = gtp[xi]
                qx = cart_candidates_prob[j, i]
                if qx <= 0:
                    continue
                if r <= px / qx:
                    accept_cand = torch.cat((accept_cand, x[None]), dim=0)
                    accept_length += 1
                    best_candidate = j
                    break
                q = op[i - 1][p_indices[j][i]].clone().float()
                b = b_indices[j][i]
                if len(b) > 0:
                    q[tree_candidates[0][b]] = 0
                    if q.sum() <= 0:                  # guard 1: draft mass was all on tried siblings (0/0 upstream)
                        continue
                    q = q / q.sum()
                res = (gtp - q).clamp(min=0)
                if not res.sum() > 0:                 # guard 2: residual empty (p == q up to rounding)
                    continue
                gtp = res / res.sum()
                adjustflag = True
        if adjustflag and accept_length != candidates.shape[1]:
            sample_p = gtp
        else:
            gt_logits = logits_processor(None, logits[best_candidate, accept_length - 1][None])[0]   # the fix
            sample_p = torch.softmax(gt_logits.float(), dim=0)
        REC.append(dict(acc=accept_length - 1, best=int(best_candidate)))
        return torch.tensor(best_candidate), accept_length - 1, sample_p
    return sample_posterior


def load_state(path):
    if os.path.isdir(path):
        path = os.path.join(path, "pytorch_model.bin")
    return path, {k: v.half().cuda() for k, v in torch.load(path, map_location="cpu").items()}


def md5(path, n=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--start-ckpt", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-model-path", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", default="start,h1,h2,h3")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--verify", choices=["greedy", "typical", "sample"], default="typical")
    ap.add_argument("--seed", type=int, default=0, help="sample: torch seed base")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--eps", type=float, default=0.09)
    ap.add_argument("--alpha", type=float, default=0.3)
    args = ap.parse_args()

    lp_proc = None                                                # ea_forward looks the posterior up at call time
    if args.verify == "typical":
        evaluation.evaluate_posterior = make_typical(args.temp, args.eps, args.alpha)
        setting = dict(verify="typical", temp=args.temp, eps=args.eps, alpha=args.alpha)
    elif args.verify == "greedy":
        evaluation.evaluate_posterior = make_greedy()
        setting = dict(verify="greedy")
    else:
        evaluation.evaluate_posterior = make_sample()
        lp_proc = evaluation.prepare_logits_processor(temperature=args.temp)
        setting = dict(verify="sample", temp=args.temp, seed=args.seed)

    model = EaModel.from_pretrained(base_model_path=args.base_model_path, ea_model_path=args.config,
                                    torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
    model.eval()
    tok = model.get_tokenizer()
    order = args.heads.split(",")
    paths, heads = {}, {}
    for name in dict.fromkeys(order):
        src = args.start_ckpt if name == "start" else os.path.join(args.run_dir, f"{name}_final.bin")
        paths[name], heads[name] = load_state(src)

    meta = dict(args=vars(args), setting=setting, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                host=platform.node(), prompts_md5=md5(args.prompts),
                heads={k: dict(path=v, md5=md5(v)) for k, v in paths.items()}, started=time.ctime())
    json.dump(meta, open(args.out + ".meta.json", "w"), indent=1)

    rows = [json.loads(l) for l in open(args.prompts) if l.strip()][: args.n]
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
        text = conv.get_prompt()
        if r.get("assistant_prefix"):
            text += " " + r["assistant_prefix"]
        return tok([text], return_tensors="pt", max_length=2000, truncation=True).to("cuda")

    model.ea_layer.load_state_dict(heads[order[0]], strict=True)      # warm-up, not recorded
    ea_forward(prompt_ids(rows[0]), model, tok, 64, tree_choices=mc_sim_7b_63, logits_processor=lp_proc, max_steps=64)

    for i, r in enumerate(rows):
        inp = prompt_ids(r)
        seen = {}
        for name in order:
            rep = seen.get(name, 0)
            seen[name] = rep + 1
            if (i, name, rep) in done:
                continue
            model.ea_layer.load_state_dict(heads[name], strict=True)
            REC.clear()
            if lp_proc is not None:
                random.seed(args.seed * 1000003 + i)
                torch.manual_seed(args.seed * 1000003 + i)
            torch.cuda.synchronize()
            t0 = time.time()
            out, new_tok, _, acc = ea_forward(inp, model, tok, args.max_new, tree_choices=mc_sim_7b_63,
                                              logits_processor=lp_proc, max_steps=512)
            torch.cuda.synchronize()
            dt = time.time() - t0
            gen = out[0, inp.input_ids.shape[1]:].tolist()
            if tok.eos_token_id in gen:                               # ea_forward keeps tokens decided after EOS
                gen = gen[: gen.index(tok.eos_token_id)]
            n_rec = max(len(gen) - 1, 0)                              # per-token detail covers gen[1:]
            per = {k: [] for k in ("lp", "ent", "greedy", "draft", "step")}
            steps = []
            for s, st in enumerate(REC):
                k = st["acc"] + 1
                if "toks" in st:                                      # sample mode records acc and best only
                    per["lp"] += [round(x, 4) for x in st["lp"]]
                    per["ent"] += [round(x, 3) for x in st["ent"]]
                    per["greedy"] += st["greedy"]
                per["draft"] += [1] * st["acc"] + [0]
                per["step"] += [s] * k
                steps.append({k2: st[k2] for k2 in ("acc", "best", "p", "thr") if k2 in st})
            per = {k: v[:n_rec] for k, v in per.items() if v}
            rec = dict(i=i, id=r.get("id"), domain=r.get("domain"), head=name, rep=rep, **setting,
                       new_tokens=int(new_tok), n_steps=len(acc), accept_len=sum(acc) / max(len(acc), 1),
                       wall_s=dt, tok_s=int(new_tok) / dt,
                       out_hash=hashlib.md5(str(gen).encode()).hexdigest()[:12],
                       text=tok.decode(gen, skip_special_tokens=True), tok=gen, **per, steps=steps)
            for k in ("gold", "assistant_prefix"):
                if k in r:
                    rec[k] = r[k]
            f.write(json.dumps(rec) + "\n")
            f.flush()
        if i % 20 == 0:
            print(f"prompt {i}/{len(rows)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
