"""Cache multi-layer teacher hidden states (views) for E3. No generation; reuses responses_*.jsonl.
Layers 8/16/24 = hidden_states[L] (residual stream out of block L, pre-norm); 'final' = last_hidden_state
(post-norm, exactly what 01_cache feeds the EAGLE head). All tokens of each sequence are stored.
Meta: off/len (token offsets), P (prompt len), lo/hi (response positions j in [lo,hi), as 01_cache),
poff (offset into label/ent/pid), tok, label, ent, pid."""
import argparse, json, os, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, "cache"); VIEWS = os.path.join(CACHE, "views")
LAYERS = ["8", "16", "24", "final"]


def encode(tok, rec, expect=None, max_new=200):
    p = tok(rec["prompt"], add_special_tokens=False).input_ids   # prompt text already contains "<s>"
    resp = rec["response"]
    if not resp[:1].isspace(): resp = " " + resp   # decode() drops the leading "▁" of the first response token
    f = tok(rec["prompt"] + resp, add_special_tokens=False).input_ids
    assert f[:len(p)] == p, "prompt prefix mismatch"
    g = f[len(p):]
    # Truncated (no-EOS) responses can retokenize +-1 token at the cut. Truncate to the original length.
    cap = expect if expect is not None else (max_new if not resp.endswith("</s>") else None)
    if cap is not None and len(g) > cap: g = g[:cap]
    return p, g


@torch.no_grad()
def run_split(model, tok, lm_head, name, bs, layers=LAYERS):
    recs = [json.loads(l) for l in open(os.path.join(CACHE, f"responses_{name}.jsonl"))]
    oldp = os.path.join(CACHE, f"{name}.pt")
    exp = torch.bincount(torch.load(oldp)["pid"].long(), minlength=len(recs)).tolist() if os.path.exists(oldp) else [None] * len(recs)
    seqs = [encode(tok, r, e) for r, e in zip(recs, exp)]
    exact = [e is None or (len(g) == e) for (p, g), e in zip(seqs, exp)]
    print(f"[{name}] sequences whose response length differs from old cache: {[i for i, x in enumerate(exact) if not x]}", flush=True)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    H = {L: [None] * len(seqs) for L in layers}
    lab, ent = [None] * len(seqs), [None] * len(seqs)
    def do_batch(idx):
        try:
            Lm = max(len(seqs[i][0]) + len(seqs[i][1]) for i in idx)
            ids = torch.zeros(len(idx), Lm, dtype=torch.long, device="cuda"); am = torch.zeros_like(ids)
            for r, i in enumerate(idx):
                p, g = seqs[i]; ids[r, :len(p) + len(g)] = torch.tensor(p + g); am[r, :len(p) + len(g)] = 1
            need_hs = any(k != "final" for k in layers)
            out = model.model(input_ids=ids, attention_mask=am, use_cache=False, output_hidden_states=need_hs)
            hs = {"final": out.last_hidden_state}
            if need_hs: hs.update({"8": out.hidden_states[8], "16": out.hidden_states[16], "24": out.hidden_states[24]})
            for r, i in enumerate(idx):
                p, g = seqs[i]; L = len(p) + len(g)
                for k in layers: H[k][i] = hs[k][r, :L].cpu()
                P = len(p); lo, hi = max(P - 2, 0), L - 2
                if hi > lo:
                    lg = F.linear(hs["final"][r, :L][1:][lo:hi], lm_head).float(); lp = lg.log_softmax(-1)
                    lab[i] = lg.argmax(-1).cpu().int(); ent[i] = (-(lp.exp() * lp).sum(-1)).half().cpu()
                else:
                    lab[i] = torch.zeros(0, dtype=torch.int32); ent[i] = torch.zeros(0, dtype=torch.half)
            del out, hs
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1: raise
            torch.cuda.empty_cache(); h = len(idx) // 2
            print(f"  OOM at batch {len(idx)}; splitting", flush=True)
            do_batch(idx[:h]); do_batch(idx[h:])
    for s0 in range(0, len(order), bs):
        do_batch(order[s0:s0 + bs])
        print(f"  [{name}] {min(s0 + bs, len(order))}/{len(order)}", flush=True)
    lens = [len(p) + len(g) for p, g in seqs]
    off = torch.tensor([0] + lens).cumsum(0)[:-1]
    P = torch.tensor([len(p) for p, g in seqs])
    lo = torch.clamp(P - 2, min=0); hi = torch.tensor(lens) - 2
    npos = torch.clamp(hi - lo, min=0); poff = torch.cat([torch.zeros(1, dtype=torch.long), npos.cumsum(0)])
    meta = dict(exact=torch.tensor(exact), off=off, len=torch.tensor(lens), P=P, lo=lo, hi=hi, poff=poff,
                tok=torch.tensor([t for p, g in seqs for t in p + g], dtype=torch.int32),
                label=torch.cat(lab), ent=torch.cat(ent),
                pid=torch.cat([torch.full((int(n),), i, dtype=torch.int32) for i, n in enumerate(npos)]))
    tot = sum(lens); print(f"[{name}] seqs={len(seqs)} tokens={tot} positions={len(meta['label'])} "
                           f"size/layer={tot * 4096 * 2 / 2**30:.2f} GiB (x{len(layers)})", flush=True)
    torch.save(meta, os.path.join(VIEWS, f"{name}_meta.pt"))
    for k in layers:
        torch.save(torch.cat(H[k]), os.path.join(VIEWS, f"{name}_L{k}.pt")); H[k] = None
    return meta


def verify(name):
    meta = torch.load(os.path.join(VIEWS, f"{name}_meta.pt")); oldp = os.path.join(CACHE, f"{name}.pt")
    old = torch.load(oldp) if os.path.exists(oldp) else None
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).cuda()
    fin = torch.load(os.path.join(VIEWS, f"{name}_Lfinal.pt"), mmap=True)
    nseq = len(meta["len"]); nex = int(meta["exact"].sum())
    print(f"[verify {name}] seqs={nseq} exact={nex} positions new={len(meta['label'])}" + (f" old={len(old['label'])}" if old else ""))
    print("  non-exact seqs:", (~meta["exact"]).nonzero().flatten().tolist()[:30])
    if old is not None: print("  pid equal:", torch.equal(meta["pid"], old["pid"]))
    agree = agree_old = tot = 0; mx = 0.0; bad = 0
    for i in range(nseq):
        a, b = int(meta["poff"][i]), int(meta["poff"][i + 1])
        o = int(meta["off"][i]); lo, hi = int(meta["lo"][i]), int(meta["hi"][i])
        if b == a: continue
        h = fin[o + lo + 1:o + hi + 1].cuda()
        if not torch.isfinite(h).all(): bad += 1
        agree += (F.linear(h, lm).argmax(-1).cpu().int() == meta["label"][a:b]).sum().item(); tot += b - a
        if old is not None and meta["exact"][i]:
            om = old["pid"] == i
            agree_old += (meta["label"][a:b] == old["label"][om]).sum().item()
            mx = max(mx, (h.cpu().float() - old["tgt"][om].float()).abs().max().item())
    print(f"  lm_head(final) vs stored label agreement={agree / max(tot,1):.6f} over {tot} positions; seqs with non-finite final in window={bad}")
    if old is not None:
        pe = sum(int(meta["poff"][i + 1] - meta["poff"][i]) for i in range(nseq) if meta["exact"][i])
        print(f"  label-vs-old-cache (exact seqs)={agree_old / max(pe,1):.6f} over {pe} positions  max|final[j+1]-tgt|={mx:.3e}")
    # whole-tensor finiteness check in chunks
    badall = 0
    for s0 in range(0, fin.shape[0], 200000): badall += (~torch.isfinite(fin[s0:s0 + 200000])).sum().item()
    print(f"  non-finite values in whole final tensor: {badall}; shape={tuple(fin.shape)} meta finite ent={bool(torch.isfinite(meta['ent'].float()).all())}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--sets", "--splits", dest="sets", default="gsm_test,spider,train,spider_train,mbpp")
    ap.add_argument("--layers", default=",".join(LAYERS), help="comma list from 8,16,24,final")
    args = ap.parse_args(); layers = args.layers.split(","); assert all(l in LAYERS for l in layers)
    sets = []
    for s in args.sets.split(","):
        if os.path.exists(os.path.join(CACHE, f"responses_{s}.jsonl")): sets.append(s)
        else: print(f"SKIP {s}: no responses jsonl", flush=True)
    tok = AutoTokenizer.from_pretrained(os.path.join(CACHE, "vicuna"), use_fast=False, padding_side="left")
    tok.pad_token = tok.unk_token
    model = AutoModelForCausalLM.from_pretrained(os.path.join(CACHE, "vicuna"), dtype=torch.float16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)).eval()
    lm_head = model.lm_head.weight.detach().half()
    for name in sets:
        t0 = time.time(); run_split(model, tok, lm_head, name, args.bs, layers)
        if "final" in layers: verify(name)
        print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
