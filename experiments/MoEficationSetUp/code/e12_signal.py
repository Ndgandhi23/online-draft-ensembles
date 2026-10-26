"""E12 step 1/2 data: roll heads along the TEACHER path (true tokens, each head's own features) from every start, and log
per-context / per-child signals for T1-12k (a), MCL-A/B disagreement (b), and T1 hidden states (for probe (c)).

  python code/e12_signal.py --sets ... [--stride 1]         -> cache/e12/sig_<set>.npz (+ h_<set>.pt for the probe fit set)
  python code/e12_signal.py --zpass                          -> cache/e12/z_<set>.npy  (probe outputs, needs probe fitted)

Context at depth d (1..6) for start j: head output after consuming teacher tokens at depths < d. Its distribution is over the depth-d token.
Children = T1's top-4 at that context. label = child token == teacher token at depth d. The parent path = teacher path (accepted by
construction). `onchain` = additionally T1's own top-1 chain matched the teacher at depths < d (the spec's chain-parent subset).
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_sim as sim
from e6_sim import D, dev, step, prefix
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E12 = os.path.join(HERE, "cache", "e12")
EVAL = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]; REF = "sharegpt_val"
KC = 4
FEATS = {"a": ["p", "logp", "cp", "logcp", "ent", "rank", "d1", "d2", "d3", "d4", "d5", "d6"],
         "b": ["top1diff", "jsab", "logpA", "logpB", "jsta", "jstb"], "c": ["zdis", "zacc"]}


def fmat(d, keys):
    """d: dict of tensors (same shape, flat) -> [N, nfeat] float32 (torch). Same code path for fitting and the tree simulator."""
    dep = d["depth"].long(); cols = []
    for k in keys:
        if k == "p": cols.append(d["p"])
        elif k == "logp": cols.append(torch.log(d["p"].clamp_min(1e-6)))
        elif k == "cp": cols.append(d["cp"])
        elif k == "logcp": cols.append(torch.log(d["cp"].clamp_min(1e-13)))
        elif k == "ent": cols.append(d["ent"])
        elif k == "rank": cols.append(d["rank"].float())
        elif k[0] == "d" and k[1:].isdigit(): cols.append((dep == int(k[1:])).float())
        elif k == "top1diff": cols.append(d["top1diff"].float())
        elif k in ("jsab", "jsta", "jstb", "zdis", "zacc"): cols.append(d[k])
        elif k == "logpA": cols.append(torch.log(d["pA"].clamp_min(1e-6)))
        elif k == "logpB": cols.append(torch.log(d["pB"].clamp_min(1e-6)))
        else: raise KeyError(k)
    return torch.stack([c.float() for c in cols], -1)


def js_div(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (torch.log(a.clamp_min(1e-12)) - torch.log(b.clamp_min(1e-12)))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def roll_ctx(m, lm, pref, js, teach):
    """Teacher-path roll. Returns h [S,D,H]: feature at each depth-d context (output used to predict depth-d token)."""
    Kp, Vp, out_all = pref
    hh = out_all[js]; hs = [hh]; dk, dv = [], []
    for k in range(2, D + 1):
        out, kk, vv = step(m, Kp, Vp, js, hh, teach[:, k - 2], js + k - 1, dk, dv)
        dk.append(kk); dv.append(vv); hh = out; hs.append(hh)
    return torch.stack(hs, 1)


def build_all(names):
    return [sim.build_head(n) for n in names]


def signal_chunk(models, lm, prefs, jc, tc, want_h):
    T1, A, B = models; S = len(jc)
    h1 = roll_ctx(T1, lm, prefs[0], jc, tc); hA = roll_ctx(A, lm, prefs[1], jc, tc); hB = roll_ctx(B, lm, prefs[2], jc, tc)
    P1 = F.linear(h1, lm).softmax(-1); PA = F.linear(hA, lm).softmax(-1); PB = F.linear(hB, lm).softmax(-1)   # [S,D,V]
    tp, ti = P1.topk(KC, -1)                                                                                   # [S,D,KC]
    ent = -(P1 * torch.log(P1.clamp_min(1e-12))).sum(-1)
    pt = P1.gather(-1, tc[:, :, None])[..., 0]                                                                 # prob of teacher token
    lpt = torch.log(pt.clamp_min(1e-12)); cumpre = torch.cumsum(lpt, 1) - lpt                                  # sum over depths < d
    top1ok = (ti[:, :, 0] == tc)
    onchain = torch.cat([torch.ones(S, 1, dtype=torch.bool, device=dev), torch.cumprod(top1ok.long(), 1)[:, :-1].bool()], 1)
    out = dict(
        prob=tp, logcpre=cumpre, ent=ent, onchain=onchain, label=(ti == tc[:, :, None]),
        top1diff=PA.argmax(-1) != PB.argmax(-1), jsab=js_div(PA, PB), jsta=js_div(P1, PA), jstb=js_div(P1, PB),
        pA=PA.gather(-1, ti), pB=PB.gather(-1, ti), tokid=ti.short(), t1top1ok=top1ok, pteach=pt)
    r = {k: v.cpu().numpy() for k, v in out.items()}
    return r, (h1.half().cpu() if want_h else None)


def run_set(s, stride, names, probe=None):
    lm = torch.load(os.path.join(sim.CACHE, "lm_head.pt")).to(dev).float(); models = build_all(names)
    meta, fin = sim.load_set(s); seqs = [i for i in range(len(meta["len"])) if bool(meta["exact"][i])]
    acc = {}; pids = []; js_all = []; hmm = None; hpos = 0; t0 = time.time()
    for i in seqs:
        sd_ = sim.seq_data(meta, fin, i, stride)
        if sd_ is None: continue
        f, tk, js, teach = sd_; L = len(tk)
        prefs = [prefix(m, f[:L - 1], tk[1:L]) for m in models]
        for c0 in range(0, len(js), 128):
            jc, tc = js[c0:c0 + 128], teach[c0:c0 + 128]
            r, h = signal_chunk(models, lm, prefs, jc, tc, s == REF)
            for k, v in r.items(): acc.setdefault(k, []).append(v)
            pids.append(np.full(len(jc), i, np.int32)); js_all.append(jc.cpu().numpy().astype(np.int32))
            if h is not None:   # stream to a .npy memmap (host RAM is limited; torch.cat of the full set got the job killed)
                if hmm is None:
                    ntot = int(sum(max(0, int(meta["len"][k]) - 7 - int(meta["lo"][k])) for k in seqs) // stride) + 8 * len(seqs)
                    hmm = np.lib.format.open_memmap(os.path.join("/dev/shm/djk255_e12", f"h_{s}.npy"), mode="w+", dtype=np.float16, shape=(ntot, D, h.shape[-1]))
                hmm[hpos:hpos + len(h)] = h.numpy(); hpos += len(h)
    out = {k: np.concatenate(v) for k, v in acc.items()}; out["pid"] = np.concatenate(pids); out["j"] = np.concatenate(js_all)
    np.savez(os.path.join(E12, f"sig_{s}.npz"), **out)
    if hmm is not None:
        hmm.flush(); assert hpos <= len(hmm); del hmm
        hm = np.load(os.path.join("/dev/shm/djk255_e12", f"h_{s}.npy"), mmap_mode="r"); n_ = hpos
        np.save(os.path.join(E12, f"hlen_{s}.npy"), np.array([n_]))
    n = len(out["pid"]); lab = out["label"]
    print(f"[sig/{s}] starts={n} (stride {stride}) acc@rank0 by depth={np.round(lab[:, :, 0].mean(0), 3).tolist()} "
          f"onchain frac={np.round(out['onchain'].mean(0), 3).tolist()} top1diff={np.round(out['top1diff'].mean(0), 3).tolist()} wall={time.time()-t0:.0f}s", flush=True)


@torch.no_grad()
def zpass(s, stride):
    """probe outputs z [N,D,2] for set s using fitted probe cache/e12/probe.pt (T1 only roll)."""
    pr = torch.load(os.path.join(E12, "probe.pt")); lm = torch.load(os.path.join(sim.CACHE, "lm_head.pt")).to(dev).float()
    T1 = sim.build_head("T1k12"); meta, fin = sim.load_set(s); zs = []
    for i in [k for k in range(len(meta["len"])) if bool(meta["exact"][k])]:
        sd_ = sim.seq_data(meta, fin, i, stride)
        if sd_ is None: continue
        f, tk, js, teach = sd_; L = len(tk); pref = prefix(T1, f[:L - 1], tk[1:L])
        for c0 in range(0, len(js), 128):
            h = roll_ctx(T1, lm, pref, js[c0:c0 + 128], teach[c0:c0 + 128])
            zs.append(probe_apply(pr, h).cpu().numpy())
    np.save(os.path.join(E12, f"z_{s}.npy"), np.concatenate(zs)); print(f"[z/{s}] done", flush=True)


def probe_apply(pr, h):
    """h [...,D,H] -> z [...,D,2] (cols: zdis, zacc). pr: dict mu [H], sd [H], W [D,H,2], b [D,2] (all on cpu)."""
    mu, sd, W, b = [pr[k].to(h.device) for k in ("mu", "sd", "W", "b")]
    x = (h.float() - mu) / sd
    return torch.einsum("...dh,dhc->...dc", x, W) + b


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", default=",".join(EVAL + [REF])); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--zpass", action="store_true"); ap.add_argument("--max", type=int, default=None)
    a = ap.parse_args(); torch.backends.cuda.matmul.allow_tf32 = False
    for s in a.sets.split(","):
        (zpass if a.zpass else (lambda s, st: run_set(s, st, ["T1k12", "MCLAk12", "MCLBk12"])))(s, a.stride)
