"""E7: TTT-unrolled EAGLE-1 head(s) (T1, T1s) and 2-head winner-take-all (MCL2). See experiment7.md.

    python code/e7_train.py --arm T1 --lr 1e-5 --seed 0
    python code/e7_train.py --arm MCL2 --lr 3e-5
    python code/e7_train.py --unit-check
    python code/e7_train.py --winshare           # MCL win shares on the 8 eval sets (needs e7_MCLA.pt / e7_MCLB.pt)

Alignment (E3/E6): head input at position j = (final[j], tok[j+1]); output predicts final[j+1].
TTT unroll (HASS-style parallel): step 1 = teacher forcing (noise on features). At step k>=2 the feature input at
position j is the head's own step-(k-1) OUTPUT at position j-1 (its prediction of final[j]); position 0 keeps the true
final[0]; token input stays the true tok[j+1]; attention runs over the step-k inputs. Loss summed over steps, on response
positions: V_W*SmoothL1(pred, final[j+1]) + P_W*softCE(lm(pred), softmax(lm(final[j+1]))). Backprop through the unroll.
"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3
import e6_sim as sim
from moe import eagle_terms, P_W, V_W

CACHE, RES = e3.CACHE, e3.RES
U, EPOCHS, TOK_PER_STEP, MICRO, EPS = 3, 2, 8192, 4096, 0.1
dev = "cuda"
SC = {"final": 1.0}


# ---------------------------------------------------------------- unroll + per-position loss
def unroll(model, bt, steps=U, noise=True):
    """Returns list of predictions [B,T,H] (one per unroll step)."""
    f1 = bt["feats"]["final"]
    p = model(bt["nxt"], [f1], noise=noise); outs = [p]
    for _ in range(2, steps + 1):
        fin = torch.cat([f1[:, :1], p[:, :-1]], 1)                  # input at j = previous step's output at j-1
        p = model(bt["nxt"], [fin]); outs.append(p)
    return outs


def pos_losses(pred, tgt, lm):
    """pred, tgt [N,H] -> per-position (feat [N], soft [N]); same terms as moe.eagle_terms but unreduced over N."""
    lm = lm if torch.is_autocast_enabled() else lm.float()
    feat = F.smooth_l1_loss(pred.float(), tgt.float(), reduction="none").mean(-1)
    with torch.no_grad(): tprob = F.linear(tgt.to(lm.dtype), lm).float().softmax(-1)
    logp = F.linear(pred, lm).float().log_softmax(-1)
    return feat, -(tprob * logp).sum(-1)


def pos_weights(pred, tgt, lm, weight, alpha=1.0, gamma=1.0):
    """E10: raw (unnormalised, detached) per-position weights from the draft's own logits at this unroll step.
    teacher token = argmax of the teacher distribution (the label). miss: 1 + alpha*1[teacher tok not in draft top-2];
    focal: (1 - softmax(draft)[teacher tok])**gamma."""
    with torch.no_grad():
        lmx = lm if torch.is_autocast_enabled() else lm.float()
        lab = F.linear(tgt.to(lmx.dtype), lmx).float().argmax(-1)
        lg = F.linear(pred, lmx).float()
        if weight == "miss":
            top2 = lg.topk(2, -1).indices
            return 1.0 + alpha * (~(top2 == lab[:, None]).any(-1)).float()
        if weight == "focal":
            p = lg.softmax(-1).gather(-1, lab[:, None])[:, 0]
            return (1.0 - p).clamp_min(0) ** gamma
        return torch.ones(len(lab), device=pred.device)


def weighted_batch_loss(h, batch, lm, N, weight, alpha, gamma, micro, noise=True, backward=True):
    """E10 loss for one single-head TTT batch (list of items). Two passes: (1) no-grad forward over all micro-batches (same RNG
    state as pass 2) -> raw weights, normalised per unroll step to mean 1 over the batch's N valid positions; (2) forward+backward
    with loss = sum_k sum_pos w*(V_W*SmoothL1 + P_W*softCE) / N. Returns (loss value, per-step unweighted parts, list of per-step (mean raw w))."""
    mbs = micro_split(batch, micro); raw, sums = [], np.zeros(U); states = []
    for mb in mbs:
        states.append((torch.get_rng_state(), torch.cuda.get_rng_state()))
        bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            outs = unroll(h, bt, U, noise=noise)
            ws = [pos_weights(o[mk], tgt, lm, weight, alpha, gamma) for o in outs]
        raw.append(ws); sums += np.array([w.sum().item() for w in ws])
    mean_w = sums / N; tot = 0.0; parts = np.zeros(U)
    for mb, ws, (cs, gs) in zip(mbs, raw, states):
        torch.set_rng_state(cs); torch.cuda.set_rng_state(gs)       # replay identical noise
        with torch.set_grad_enabled(backward):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = unroll(h, bt, U, noise=noise); loss = 0.0
                for k, o in enumerate(outs):
                    ft_, sf_ = pos_losses(o[mk], tgt, lm); l = V_W * (ft_ + (P_W / V_W) * sf_)
                    loss = loss + ((ws[k] / float(mean_w[k])) * l).sum() / N; parts[k] += l.detach().sum().item() / N
        if not torch.isfinite(loss): raise SystemExit("non-finite loss")
        if backward: loss.backward()
        tot += float(loss.detach())
    return tot, parts, mean_w


def micro_split(items, budget=MICRO):
    """Split a batch (list of items) into micro-batches with padded size <= budget tokens."""
    items = sorted(items, key=lambda it: int(e3.split(it[0]).meta["len"][it[1]])); out, cur = [], []
    for it in items:
        l = int(e3.split(it[0]).meta["len"][it[1]]) - 1
        if cur and (len(cur) + 1) * l > budget: out.append(cur); cur = []
        cur.append(it)
    if cur: out.append(cur)
    return out


def nresp(items):
    return sum(max(0, int(e3.split(n).meta["hi"][i]) - int(e3.split(n).meta["lo"][i])) for n, i in items)


# ---------------------------------------------------------------- heads / checkpoints
def new_head(sd):
    m = e3.Head(sd, 1).to(dev)
    for p in m.parameters(): p.requires_grad_(True)
    return m


def trainable_sd(m): return {k: v.detach().cpu().clone() for k, v in m.state_dict().items() if k != "embed"}


# ---------------------------------------------------------------- validation (E6 simulator on fixed subset)
class Val:
    def __init__(self, lm, nprompt=100, name="sharegpt_val"):
        self.lm = lm.float(); self.meta, self.fin = sim.load_set(name)
        ex = [i for i in range(len(self.meta["len"])) if bool(self.meta["exact"][i])]
        self.seqs = sorted(np.random.default_rng(0).choice(ex, nprompt, replace=False).tolist())
        self.data = {}
        for i in self.seqs:
            d = sim.seq_data(self.meta, self.fin, i)
            if d is not None: self.data[i] = d

    @torch.no_grad()
    def tau(self, models, mode):
        """mode 'chain' (models[0]) or 'tree' (all models; MIX if 2). Mean over all starts of the subset."""
        tot, n = 0.0, 0
        for i, (f, tk, js, teach) in self.data.items():
            L = len(tk); pref = [sim.prefix(m, f[:L - 1], tk[1:L]) for m in models]
            for c0 in range(0, len(js), 256):
                jc, tc = js[c0:c0 + 256], teach[c0:c0 + 256]
                if mode == "chain":
                    ids = sim.run_chain(models[0], self.lm, pref[0], jc, tc)
                    t = 1 + torch.cumprod((ids[:, :, 0] == tc).long(), 1).sum(1)
                else: t = sim.run_seq(models, self.lm, pref, jc, tc)
                tot += float(t.sum()); n += len(jc)
        return tot / n


# ---------------------------------------------------------------- unit check
@torch.no_grad()
def unit_check():
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev).float()
    m = new_head(e3.load_sd()).eval()
    meta, fin = sim.load_set("sharegpt_val"); ex = [i for i in range(len(meta["len"])) if bool(meta["exact"][i])][:6]
    items = [("sharegpt_val", i) for i in ex]
    worst_in, worst_out = 0.0, 0.0
    for it in items:
        bt = e3.make_batch([it], ["final"], SC); i = it[1]
        outs = unroll(m, bt, 3, noise=False)                       # fp32 here
        f, tk, _, _ = sim.seq_data(meta, fin, i); L = len(tk)
        Kp, Vp, out_all = sim.prefix(m, f[:L - 1], tk[1:L])
        # step-1 output must equal simulator's teacher-forced prefix output (same math, different path)
        d1 = (outs[0][0, :L - 1] - out_all).abs().max().item()
        # step 2 input at j == simulator depth-2 input for start j-1 (= out_all[j-1]) -> exact by construction; check explicitly
        in2 = torch.cat([bt["feats"]["final"][:, :1], outs[0][:, :-1]], 1)[0]
        for j in (5, 17, 40):
            if j >= L - 3: continue
            worst_in = max(worst_in, (in2[j] - out_all[j - 1]).abs().max().item())
        # exact output check with the simulator's step(): step-2 output at j=1 (start 0; context = position 0 only, identical in both)
        js0 = torch.tensor([0], device=dev)
        o2, _, _ = sim.step(m, Kp, Vp, js0, out_all[js0], tk[js0 + 2], js0 + 1, [], [])   # tok input at position 1 = tok[2]
        d2 = (o2[0] - outs[1][0, 1]).abs().max().item()
        # step-3 output at j=2 vs simulator depth-3 for start 0, drafting with TEACHER tokens (tok[2], tok[3]) instead of top-1
        o2b, k2, v2 = sim.step(m, Kp, Vp, js0, out_all[js0], tk[js0 + 2], js0 + 1, [], [])
        _, k1, v1 = sim.step(m, Kp, Vp, js0, out_all[js0], tk[js0 + 2], js0 + 1, [], [])
        o3, _, _ = sim.step(m, Kp, Vp, js0, o2b, tk[js0 + 3], js0 + 2, [k2], [v2])
        d3 = (o3[0] - outs[2][0, 2]).abs().max().item()
        # general position j: context approximation only -> report relative difference vs. simulator depth 2, start j-1
        j = 20; jj = torch.tensor([j - 1], device=dev)
        og, _, _ = sim.step(m, Kp, Vp, jj, out_all[jj], tk[jj + 2], jj + 1, [], [])
        dg = ((og[0] - outs[1][0, j]).norm() / og[0].norm()).item()
        scale = out_all.abs().mean().item()
        worst_out = max(worst_out, d2, d3)
        print(f"  seq {i}: step1 vs sim prefix max|d|={d1:.2e}; step2 out@j=1 vs sim depth2 start0 max|d|={d2:.2e}; "
              f"step3 out@j=2 vs sim depth3 start0 max|d|={d3:.2e}; (context approx, j=20 step2) rel diff={dg:.3e} (output scale {scale:.3f})", flush=True)
    print(f"[unit-check] step-2 input at j vs sim depth-2 input for start j-1: max|d|={worst_in:.2e}; exact-context output diffs worst={worst_out:.2e}", flush=True)
    ok = worst_in < 1e-5 and worst_out < 1e-3
    # loss terms vs eagle_terms
    bt = e3.make_batch(items, ["final"], SC); mk = bt["mask"]; pr = unroll(m, bt, 1, noise=False)[0][mk]; tg = bt["tgt"][mk].float()
    tprob = F.linear(tg, lm).float().softmax(-1)
    ft, sf, _ = eagle_terms(pr[:, None], tg, tprob, lm, torch.zeros(len(tg), dtype=torch.long, device=dev))
    f2, s2 = pos_losses(pr, tg, lm)
    print(f"[unit-check] loss terms: feat eagle_terms={ft.item():.6f} mine={f2.mean().item():.6f}; soft {sf.item():.6f} vs {s2.mean().item():.6f}", flush=True)
    ok &= abs(ft.item() - f2.mean().item()) < 1e-5 and abs(sf.item() - s2.mean().item()) < 1e-4
    print("[unit-check]", "PASS" if ok else "FAIL", flush=True)
    return ok


# ---------------------------------------------------------------- E10 weight unit check
@torch.no_grad()
def weight_unit_check(a):
    """(1) weight none and miss alpha=0 reproduce the E7 loss exactly (same batch, noise off, both micro-batched);
    (2) miss/focal weights match a direct computation; normalised weights have mean 1 over the batch (also under micro-batching)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    m = new_head(e3.load_sd()); 
    if a.init: m.load_state_dict(torch.load(os.path.join(CACHE, "ckpt", a.init)), strict=False)
    m.eval(); ex = [i for i in range(len(e3.split("sharegpt_val").meta["len"])) if bool(e3.split("sharegpt_val").meta["exact"][i])][:12]
    batch = [("sharegpt_val", i) for i in ex]; N = nresp(batch); ok = True
    def e7_loss():   # the original E7 inline computation, micro-batched
        tot = 0.0
        for mb in micro_split(batch, a.micro):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = unroll(m, bt, U, noise=False)
                tot += float(sum((V_W * (lambda t: t[0] + (P_W / V_W) * t[1])(pos_losses(o[mk], tgt, lm))).sum() for o in outs) / N)
        return tot
    base = e7_loss(); print(f"[wunit] N={N} micro-batches={len(micro_split(batch, a.micro))}  E7 loss={base:.8f}")
    for nm, kw in [("none", dict(weight="none")), ("miss a=0", dict(weight="miss", alpha=0.0)), ("focal g=0", dict(weight="focal", gamma=0.0))]:
        v, _, mw = weighted_batch_loss(m, batch, lm, N, kw["weight"], kw.get("alpha", 1.0), kw.get("gamma", 1.0), a.micro, noise=False, backward=False)
        d = abs(v - base); print(f"[wunit] {nm}: loss={v:.8f} |diff vs E7|={d:.2e} raw mean w by step={np.round(mw,4).tolist()}"); ok &= d < 1e-6 * max(1, abs(base))
    # weights vs direct computation + mean-1 normalisation
    for kw in [dict(weight="miss", alpha=3.0), dict(weight="focal", gamma=2.0)]:
        acc = np.zeros(U); mins = [1e9] * U; maxs = [-1e9] * U; sums = np.zeros(U)
        for mb in micro_split(batch, a.micro):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = unroll(m, bt, U, noise=False)
                for k, o in enumerate(outs):
                    w = pos_weights(o[mk], tgt, lm, kw["weight"], kw.get("alpha", 1.0), kw.get("gamma", 1.0)); sums[k] += w.sum().item()
                    lab = F.linear(tgt.float(), lm.float()).argmax(-1) if False else F.linear(tgt, lm).float().argmax(-1)
                    lg = F.linear(o[mk], lm).float()
                    if kw["weight"] == "miss": ref = torch.tensor([1.0 + kw["alpha"] * (int(lab[i]) not in lg[i].topk(2).indices.tolist()) for i in range(len(lab))], device=dev)
                    else: ref = (1 - torch.softmax(lg[:, :], -1)[torch.arange(len(lab)), lab]) ** kw["gamma"]
                    acc[k] = max(acc[k], (w - ref).abs().max().item()); mins[k] = min(mins[k], w.min().item()); maxs[k] = max(maxs[k], w.max().item())
        mean_raw = sums / N; print(f"[wunit] {kw}: max|w - direct|={acc.max():.2e}; raw mean by step={np.round(mean_raw,4).tolist()}; raw min/max={np.round(mins,3).tolist()}/{np.round(maxs,3).tolist()}; normalised mean = 1 by construction (sum/N / mean = 1)")
        ok &= acc.max() < 1e-4 and abs(sums[0] / N / mean_raw[0] - 1) < 1e-9
    print("[wunit]", "PASS" if ok else "FAIL"); return ok


# ---------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="T1"); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None); ap.add_argument("--unit-check", action="store_true"); ap.add_argument("--winshare", action="store_true")
    ap.add_argument("--tag", default=None); ap.add_argument("--micro", type=int, default=MICRO)
    ap.add_argument("--splits", default="sharegpt_train", help="E9: comma list of training splits (exact sequences only)")
    ap.add_argument("--ckname", default=None, help="E9: comma list of output names -> cache/ckpt/e9_<name>.pt; also selects among trained checkpoints only (step 0 excluded)")
    ap.add_argument("--exclude-json", default=None, help="E9: json {split: [seq idx]} to drop from training")
    ap.add_argument("--init", default=None, help="E10: start from this checkpoint (cache/ckpt/<name>.pt) instead of B0")
    ap.add_argument("--weight", default="none", choices=["none", "miss", "focal"], help="E10 token-level boosting weights")
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--ckprefix", default="e9", help="checkpoint file prefix for --ckname"); ap.add_argument("--tree-val", action="store_true", help="E10: also record val tree tau at each validation")
    ap.add_argument("--wunit-check", action="store_true")
    ap.add_argument("--ws-heads", default="MCLA,MCLB"); ap.add_argument("--ws-out", default="e7_winshare.json")
    a = ap.parse_args()
    if a.unit_check: sys.exit(0 if unit_check() else 1)
    if a.wunit_check: sys.exit(0 if weight_unit_check(a) else 1)
    if a.winshare: return winshare(a.ws_heads.split(","), a.ws_out)
    torch.backends.cuda.matmul.allow_tf32 = False
    arm, mcl = a.arm, a.arm == "MCL2"; tag = a.tag or f"e7_{arm}_lr{a.lr:g}_s{a.seed}"
    torch.manual_seed(a.seed); t0 = time.time()
    sd = e3.load_sd(); lm16 = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev); lm = lm16
    heads = [new_head(sd)]
    if a.init:
        r_ = heads[0].load_state_dict(torch.load(os.path.join(CACHE, "ckpt", a.init)), strict=False); assert r_.unexpected_keys == [] and r_.missing_keys == ["embed"], r_
    if mcl:
        hb = new_head(sd)
        with torch.no_grad():
            for n, p in hb.named_parameters(): p.add_(torch.randn_like(p) * (1e-4 * p.std()))
        heads.append(hb)
    items = []
    for sn in a.splits.split(","):
        meta = e3.split(sn).meta; exc = set(json.load(open(a.exclude_json)).get(sn, [])) if a.exclude_json else set()
        items += [(sn, i) for i in range(len(meta["len"])) if bool(meta["exact"][i]) and i not in exc]
    print(f"[{tag}] train seqs (exact)={len(items)} heads={len(heads)} lr={a.lr} seed={a.seed}", flush=True)
    plans = [b for p in e3.epoch_plans(items, a.seed, EPOCHS) for b in p]
    spe = len(plans) // EPOCHS; total = len(plans)
    if a.max_steps: total = min(total, a.max_steps)
    ev_every = max(1, round(spe / 4)); warm = max(1, int(0.03 * total))
    params = [p for h in heads for p in h.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1.0))
    val = Val(lm); mode = "tree" if mcl else "chain"
    def evaluate():
        for h in heads: h.eval()
        r = dict(sel=val.tau(heads, mode))
        if a.tree_val: r["tree"] = val.tau(heads, "tree")
        if mcl: r["chainA"] = val.tau([heads[0]], "chain"); r["chainB"] = val.tau([heads[1]], "chain")
        return r
    curve = [dict(step=0, epoch=0.0, **evaluate())]
    print(f"[{tag}] steps/epoch={spe} total={total} eval_every={ev_every} warm={warm}; step0 (B0) val {mode} tau = {curve[0]['sel']:.4f}", flush=True)
    best = (curve[0]["sel"], 0); best_sd = [trainable_sd(h) for h in heads]   # step 0 == B0 (+ tiny noise for B)
    if a.ckname: best = (-1e9, -1)                                              # E9: select among trained checkpoints only; step 0 reported separately
    wins = np.zeros((2, U)); wcnt = np.zeros(U); wins_log = []; log = []
    for step in range(total):
        for h in heads: h.train()
        batch = plans[step]; N = nresp(batch); opt.zero_grad(set_to_none=True); lsum = np.zeros(len(heads)); parts = np.zeros((len(heads), U))
        wmode = (not mcl) and a.weight != "none"
        if wmode:   # E10 weighted TTT (two-pass; handles micro-batching itself)
            _, pw, mw = weighted_batch_loss(heads[0], batch, lm, N, a.weight, a.alpha, a.gamma, a.micro); parts[0] += pw
            wstat = mw
        for mb in ([] if wmode else micro_split(batch, a.micro)):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                L = []   # L[h][k] per-position loss [Nm]
                for h in heads:
                    outs = unroll(h, bt, U, noise=True)
                    L.append([V_W * (lambda ft_sf: ft_sf[0] + (P_W / V_W) * ft_sf[1])(pos_losses(o[mk], tgt, lm)) for o in outs])
                if not mcl and a.weight == "none": loss = sum(l.sum() for l in L[0]) / N
                else:
                    tot = 0.0
                    for k in range(U):
                        la, lb = L[0][k], L[1][k]
                        aw = (la.detach() <= lb.detach()).float()                     # 1 where head A wins
                        wA, wB = aw * (1 - EPS) + (1 - aw) * EPS, (1 - aw) * (1 - EPS) + aw * EPS
                        tot = tot + ((wA * la).sum() + (wB * lb).sum()) / N
                        wins[0, k] += aw.sum().item(); wins[1, k] += (1 - aw).sum().item(); wcnt[k] += len(aw)
                    loss = tot
            if not torch.isfinite(loss): raise SystemExit(f"non-finite loss at step {step}")
            loss.backward()
            for hi_, ls in enumerate(L):
                for k in range(U): parts[hi_, k] += ls[k].detach().sum().item() / N
        gn = torch.nn.utils.clip_grad_norm_(params, 0.5)
        if not torch.isfinite(gn): raise SystemExit(f"non-finite grad at step {step}")
        opt.step(); sched.step()
        if (step + 1) % 10 == 0 or step + 1 == total:
            r = dict(step=step + 1, gn=round(float(gn), 3), per_head_step_loss=parts.round(4).tolist(), n=N, t=round(time.time() - t0))
            if wmode: r["raw_w_mean_by_step"] = np.round(wstat, 4).tolist()
            if mcl: r["winA_share_by_step"] = (wins[0] / np.maximum(wcnt, 1)).round(3).tolist(); r["winA_overall"] = round(float(wins[0].sum() / max(wcnt.sum(), 1)), 3)
            log.append(r); print(r, flush=True)
            if mcl and (r["winA_overall"] > .95 or r["winA_overall"] < .05): print("  !! COLLAPSE: one head wins >95%", flush=True)
        if (step + 1) % ev_every == 0 or step + 1 == total:
            r = dict(step=step + 1, epoch=round((step + 1) / spe, 3), **evaluate())
            if mcl: r["winA_share_cum"] = (wins[0] / np.maximum(wcnt, 1)).round(3).tolist()
            curve.append(r); print("[val]", r, flush=True)
            if a.ckname: torch.cuda.empty_cache()
            if r["sel"] > best[0]:
                best = (r["sel"], step + 1); best_sd = [trainable_sd(h) for h in heads]
                if a.ckname:   # E9: persist every selected checkpoint immediately (survives a later crash)
                    for nm_, s_ in zip(a.ckname.split(","), best_sd): torch.save(s_, os.path.join(CACHE, "ckpt", f"{a.ckprefix}_{nm_}.pt"))
    all_below = bool(a.ckname) and all(c["sel"] < curve[0]["sel"] for c in curve[1:])
    if a.ckname: print(f"[{tag}] best trained step {best[1]} val {best[0]:.4f} vs step0 {curve[0]['sel']:.4f}; all trained checkpoints below step 0: {all_below}", flush=True)
    names = ["T1" if arm == "T1" and a.seed == 0 else ("T1s" if arm == "T1" else None)] if not mcl else ["MCLA", "MCLB"]
    ck = []
    for nm, s in zip(names, best_sd):
        pth = os.path.join(CACHE, "ckpt", f"{tag}_{nm}.pt" if nm is None else f"e7_{nm}_lr{a.lr:g}.pt")
        if a.ckname: pth = os.path.join(CACHE, "ckpt", f"{a.ckprefix}_{a.ckname.split(',')[len(ck)]}.pt")
        torch.save(s, pth); ck.append(pth)
    out = dict(weight=a.weight, alpha=a.alpha, gamma=a.gamma, init=a.init, tag=tag, arm=arm, lr=a.lr, seed=a.seed, steps=total, steps_per_epoch=spe, best_step=best[1], best_val=best[0], val_mode=mode,
               curve=curve, log=log, ckpts=ck, splits=a.splits, n_train_seqs=len(items), all_trained_below_step0=all_below, wall=time.time() - t0, B0_val=curve[0]["sel"])
    if mcl: out["win_final"] = (wins[0] / np.maximum(wcnt, 1)).tolist(); out["win_overall"] = float(wins[0].sum() / wcnt.sum())
    json.dump(out, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
    print(f"[{tag}] done. best step {best[1]} val {best[0]:.4f} (B0 {curve[0]['sel']:.4f}) wall={out['wall']:.0f}s ckpts={ck}", flush=True)


# ---------------------------------------------------------------- MCL win shares at evaluation
@torch.no_grad()
def winshare(heads=("MCLA", "MCLB"), outname="e7_winshare.json"):
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.load(os.path.join(CACHE, "lm_head.pt")).to(dev)
    A, B = sim.build_head(heads[0]), sim.build_head(heads[1]); res = {}
    sets = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp", "sharegpt_val"]
    for s in sets:
        meta = e3.split(s).meta; items = [(s, i) for i in range(len(meta["len"])) if bool(meta["exact"][i])]
        wa = np.zeros(U); n = np.zeros(U); lA = np.zeros(U); lB = np.zeros(U)
        for mb in micro_split(items, 8192):
            bt = e3.make_batch(mb, ["final"], SC); mk = bt["mask"]; tgt = bt["tgt"][mk]
            oa, ob = unroll(A, bt, U, noise=False), unroll(B, bt, U, noise=False)
            for k in range(U):
                fa, sa = pos_losses(oa[k][mk], tgt, lm); fb, sb = pos_losses(ob[k][mk], tgt, lm)
                la, lb = V_W * fa + P_W * sa, V_W * fb + P_W * sb
                wa[k] += (la <= lb).sum().item(); n[k] += len(la); lA[k] += la.sum().item(); lB[k] += lb.sum().item()
        res[s] = dict(winA=(wa / n).tolist(), lossA=(lA / n).tolist(), lossB=(lB / n).tolist(), n=n.tolist())
        print(s, {k: np.round(v, 4).tolist() for k, v in res[s].items()}, flush=True)
    json.dump(res, open(os.path.join(RES, outname), "w"), indent=1)


if __name__ == "__main__":
    main()
