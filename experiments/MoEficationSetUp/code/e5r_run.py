"""E5r: early-stopped D1b* and specialists (see experiment5.md, 'Revision E5r').

  python code/e5r_run.py --arm D1b --lr 1e-5        (one lr per call; saves best-val ckpt + curve)
  python code/e5r_run.py --arm INIT                 (picks D1b* over lrs, INIT in {B0, D1b*}; evaluates D1b* on all sets)
  python code/e5r_run.py --arm SP --K 4             (needs INIT; specialists for both lrs, early stop on cluster val, prune)
Training: AdamW, 3% warmup then constant lr, <=2 epochs (of the pool), eval every 0.25 epoch on val (sharegpt_val, or
the cluster's val members), best val cov@1 kept (steps>0 only; ties -> earlier).
"""
import argparse, importlib, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
r5 = importlib.import_module("e5_run")
e2, run, RES, CK = r5.e2, r5.run, r5.RES, r5.CK
BS, LRS = 512, (1e-5, 3e-5)
ac = e2.ac


def cov(model, d):
    top, t1 = r5.eval_cand(model, d)
    lab = d["label"].numpy()
    hit = top == lab[:, None]
    return dict(cov1=float(hit[:, :1].any(1).mean()), cov2=float(hit[:, :2].any(1).mean()), t1=float(t1.mean()))


def train_es(init_sd, dev, pool, val, lr, seed, name, max_epochs=2):
    m = e2.public_dense().cuda(); m.load_state_dict(init_sd)
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    spe = max(1, len(pool) // BS); total = max_epochs * spe; q = max(1, spe // 4)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 1.0))
    g = torch.Generator(device="cuda").manual_seed(seed)
    step_fn = e2.dense_step(m)
    curve = [dict(step=0, epoch=0.0, **cov(m, val))]
    best, best_sd = None, None
    perm, pos = None, 0
    for step in range(1, total + 1):
        m.train()
        if perm is None or pos + BS > len(perm):
            perm, pos = pool[torch.randperm(len(pool), device="cuda", generator=g)], 0
        idx = perm[pos:pos + BS]; pos += BS
        x, tgt, y = dev["ffn_in"][idx].float(), dev["tgt"][idx], dev["label"][idx]
        with ac():
            with torch.no_grad():
                tprob = F.linear(tgt, e2.lm_head).float().softmax(-1)
        loss, _ = step_fn(x, tgt, y, tprob)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss step {step} {name}")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5); opt.step(); sched.step()
        if step % q == 0 or step == total:
            c = dict(step=step, epoch=round(step / spe, 3), **cov(m, val)); curve.append(c)
            print(name, f"lr={lr}", c, flush=True)
            if best is None or c["cov1"] > best["cov1"]:
                best = c; best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return curve, best, best_sd, dict(spe=spe, total=total, quarter=q)


def eval_all(name, model):
    out = {}
    for sn, d in SETS.items():
        top, t1 = r5.eval_cand(model, d); lab = d["label"].numpy()
        np.savez(os.path.join(RES, f"e5r_{name}_{sn}.npz"), top=top, t1=t1, label=lab.astype(np.int32), pid=d["pid"].numpy())
        hit = top == lab[:, None]
        out[sn] = {str(N): float(hit[:, :N].any(1).mean()) for N in (1, 2, 4)}; out[sn]["t1"] = float(t1.mean())
    print(name, {s: round(v["2"], 4) for s, v in out.items()}, flush=True)
    return out


def sub(d, mask):
    return {k: v[mask] for k, v in d.items()}


def main():
    global SETS
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["D1b", "INIT", "SP"])
    ap.add_argument("--lr", type=float); ap.add_argument("--K", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    val = run.load_split("sharegpt_val")
    pj = lambda n: os.path.join(RES, n)
    if a.arm == "D1b":
        dev, _ = r5.load_train(False)
        n = dev["label"].shape[0]
        sd0 = e2.public_dense().state_dict()
        curve, best, bsd, info = train_es(sd0, dev, torch.arange(n, device="cuda"), val, a.lr, 0, "D1b")
        torch.save(bsd, os.path.join(CK, f"e5r_D1b_lr{a.lr:g}.pt"))
        json.dump(dict(lr=a.lr, curve=curve, best=best, info=info, wall_s=round(time.time() - t0)), open(pj(f"e5r_D1b_lr{a.lr:g}.json"), "w"), indent=1)
        return
    SETS = r5.load_sets()
    if a.arm == "INIT":
        runs = [json.load(open(pj(f"e5r_D1b_lr{lr:g}.json"))) for lr in LRS]
        b = max(runs, key=lambda j: j["best"]["cov1"])
        b0_val = float(np.mean(np.load(pj("e5_B0_sharegpt_val.npz"))["top"][:, 0] == np.load(pj("e5_B0_sharegpt_val.npz"))["label"]))
        init = "D1b*" if b["best"]["cov1"] > b0_val else "B0"
        m = e2.public_dense().cuda(); m.load_state_dict(torch.load(os.path.join(CK, f"e5r_D1b_lr{b['lr']:g}.pt")))
        res = eval_all("D1bstar", m)
        json.dump(dict(best_lr=b["lr"], best=b["best"], b0_val_cov1=b0_val, INIT=init, steps=b["best"]["step"], results=res,
                       wall_s=round(time.time() - t0)), open(pj("e5r_INIT.json"), "w"), indent=1)
        print("D1b* lr", b["lr"], b["best"], "B0 val", b0_val, "INIT =", init)
        return
    K = a.K
    ij = json.load(open(pj("e5r_INIT.json")))
    sd_init = (torch.load(os.path.join(CK, f"e5r_D1b_lr{ij['best_lr']:g}.pt")) if ij["INIT"] == "D1b*" else e2.public_dense().state_dict())
    cz = np.load(pj(f"e5_cluster_K{K}.npz"))
    ev = (np.load(pj("e5_emb_sharegpt_val.npy")) - cz["mu"]) / cz["sd"]
    vcl = np.linalg.norm(ev[:, None] - cz["centroids"][None], axis=-1).argmin(1)
    dev, pid = r5.load_train(False)
    pos_cl = torch.from_numpy(cz["labels"]).cuda()[pid.long().cuda()]
    vpos_cl = vcl[val["pid"].numpy()]
    out = dict(K=K, INIT=ij["INIT"], init_lr=ij["best_lr"], clusters=[], val_cluster_sizes=np.bincount(vcl, minlength=K).tolist())
    for k in range(K):
        pool = (pos_cl == k).nonzero().squeeze(1)
        vk = sub(val, torch.from_numpy(vpos_cl == k))
        best_over, rec = None, dict(k=k + 1, n_train_pos=len(pool), n_val_pos=len(vk["label"]), n_val_prompts=int((vcl == k).sum()), curves={})
        for lr in LRS:
            curve, best, bsd, info = train_es(sd_init, dev, pool, vk, lr, k, f"K{K}_SP{k+1}")
            rec["curves"][f"{lr:g}"] = curve
            if best_over is None or best["cov1"] > best_over[0]["cov1"]:
                best_over = (best, bsd, lr, info)
        init_cov = rec["curves"][f"{LRS[0]:g}"][0]
        best, bsd, lr, info = best_over
        rec.update(init_val=init_cov, best=best, best_lr=lr, info=info, survives=bool(best["cov1"] > init_cov["cov1"]))
        print(f"K{K}_SP{k+1}: init val cov1 {init_cov['cov1']:.4f} best {best['cov1']:.4f} lr {lr:g} step {best['step']} survives={rec['survives']}", flush=True)
        if rec["survives"]:
            m = e2.public_dense().cuda(); m.load_state_dict(bsd)
            rec["results"] = eval_all(f"K{K}_SP{k+1}", m)
            torch.save(bsd, os.path.join(CK, f"e5r_K{K}_SP{k+1}.pt"))
        out["clusters"].append(rec)
    out["wall_s"] = round(time.time() - t0)
    json.dump(out, open(pj(f"e5r_SP_K{K}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
