"""E5: generalist + unsupervised specialists on broad (ShareGPT) data.

    python code/e5_run.py --arm B0
    python code/e5_run.py --arm D1b | D1b-long            (dense, from B0, sharegpt_train; S / 2S steps)
    python code/e5_run.py --arm cluster                   (request embeddings for all sets, k-means K=4 and 8)
    python code/e5_run.py --arm SP --K 4                  (needs D1b + cluster; specialists, S*n_k/n steps each)
Every candidate is evaluated on sharegpt_val + 8 eval sets; per-position top-8 ids and T1 loss are saved to
results/e5_<cand>_<set>.npz so all routing readouts are computed offline (e5_report.py).
Embedding: mean ffn_in over the first 16 response positions of a prompt, then z-scored per dimension with
train mean/std (k-means in that space, euclidean).
"""
import argparse, importlib, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
e2 = importlib.import_module("e2_run")
run = e2.run
RES, CK = e2.RES, e2.CK
EVALS = ["mtbench", "humaneval", "alpaca", "cnndm", "nq", "gsm_test", "spider", "mbpp"]
SETS = ["sharegpt_val"] + EVALS
M_EMB = 16
EPOCHS, BS = e2.EPOCHS, e2.BS
lm_head = e2.lm_head


@torch.no_grad()
def eval_cand(model, d, bs=1024):
    model.eval()
    tops, t1s = [], []
    for s in range(0, d["label"].shape[0], bs):
        x = d["ffn_in"][s:s + bs].cuda().float(); tgt = d["tgt"][s:s + bs].cuda(); y = d["label"][s:s + bs].cuda().long()
        with e2.ac():
            tprob = F.linear(tgt, lm_head).float().softmax(-1)
            out, _ = model(x)
            feat, soft, _, _ = e2.terms(out, tgt, tprob, y)
            tops.append(F.linear(out, lm_head).float()[:, 0].topk(8, -1).indices.int().cpu())
        t1s.append(e2.t1_of(feat, soft)[:, 0].float().cpu())
    return torch.cat(tops).numpy(), torch.cat(t1s).numpy()


def eval_all(name, model, sets):
    out = {}
    for sn, d in sets.items():
        top, t1 = eval_cand(model, d)
        lab = d["label"].numpy()
        np.savez(os.path.join(RES, f"e5_{name}_{sn}.npz"), top=top, t1=t1, label=lab.astype(np.int32), pid=d["pid"].numpy())
        hit = top == lab[:, None]
        out[sn] = {str(N): float(hit[:, :N].any(1).mean()) for N in (1, 2, 4)}
        out[sn]["t1"] = float(t1.mean())
        print(name, sn, {k: round(v, 4) for k, v in out[sn].items()}, flush=True)
    return out


def load_sets():
    return {n: run.load_split(n) for n in SETS}


def train_dense(name, X_, total, pool, init_sd=None, seed=0, log=None):
    m = e2.public_dense().cuda()
    if init_sd is not None:
        m.load_state_dict(init_sd)
    torch.manual_seed(seed)
    e2.fit([dict(params=list(m.parameters()))], e2.dense_step(m), X_, pool, total, seed, log, name, None)
    return m


def load_train(smoke):
    d = run.load_split("sharegpt_train")
    dev = {k: v.cuda() for k, v in d.items() if k in ("ffn_in", "tgt", "label")}
    dev["label"] = dev["label"].long()
    return dev, d["pid"]


def request_embeddings(d, m=M_EMB):
    pid = d["pid"].numpy()
    u, start, cnt = np.unique(pid, return_index=True, return_counts=True)
    emb = np.zeros((len(u), d["ffn_in"].shape[1]), np.float32)
    for i, (s, c) in enumerate(zip(start, cnt)):
        emb[i] = d["ffn_in"][s:s + min(m, c)].float().mean(0).numpy()
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["B0", "D1b", "D1b-long", "cluster", "SP"])
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    pre = "smoke_" if args.smoke else ""
    t0 = time.time()
    log, notes = [], {}
    ckp = lambda n: os.path.join(CK, f"e5_{pre}{n}.pt")
    S_FULL = EPOCHS * (528827 // BS)
    S = 40 if args.smoke else S_FULL
    notes["S"] = S

    if args.arm == "B0":
        sets = load_sets()
        res = eval_all("B0", e2.public_dense().cuda(), sets)
        json.dump(dict(arm="B0", steps=0, wall_s=round(time.time() - t0), results=res), open(f"{RES}/e5_B0.json", "w"), indent=1)
        return

    if args.arm in ("D1b", "D1b-long"):
        dev, _ = load_train(args.smoke)
        n = dev["label"].shape[0]
        S_FULL = EPOCHS * (n // BS); S = 40 if args.smoke else S_FULL
        total = S if args.arm == "D1b" else 2 * S
        print("positions", n, "S", S, "total", total, flush=True)
        m = train_dense(args.arm, dev, total, torch.arange(n, device="cuda"), log=log)
        torch.save(m.state_dict(), ckp(args.arm))
        del dev; torch.cuda.empty_cache()
        res = eval_all(pre + args.arm, m, load_sets())
        json.dump(dict(arm=args.arm, steps=total, S=S, wall_s=round(time.time() - t0), log=log, results=res),
                  open(f"{RES}/e5_{pre}{args.arm}.json", "w"), indent=1)
        return

    if args.arm == "cluster":
        from sklearn.cluster import KMeans
        tr = run.load_split("sharegpt_train")
        emb_tr = request_embeddings(tr)
        np.save(f"{RES}/e5_emb_sharegpt_train.npy", emb_tr)
        for sn in SETS:
            np.save(f"{RES}/e5_emb_{sn}.npy", request_embeddings(run.load_split(sn)) if sn != "sharegpt_train" else emb_tr)
        mu, sd = emb_tr.mean(0), emb_tr.std(0) + 1e-6
        Z = (emb_tr - mu) / sd
        for K in (4, 8):
            km = KMeans(n_clusters=K, random_state=0, n_init=10).fit(Z)
            cen = km.cluster_centers_
            lab = km.labels_
            dist = np.linalg.norm(Z - cen[lab], axis=1)
            thr_all = float(np.percentile(dist, 95))
            info = [dict(k=k, n=int((lab == k).sum()), p95=float(np.percentile(dist[lab == k], 95))) for k in range(K)]
            print("K", K, "inertia", km.inertia_, "ood_thr(95% of all train dists)", thr_all, info, flush=True)
            np.savez(f"{RES}/e5_cluster_K{K}.npz", centroids=cen, mu=mu, sd=sd, labels=lab, dist=dist, thr=thr_all,
                     sizes=np.array([i["n"] for i in info]), p95=np.array([i["p95"] for i in info]))
        return

    if args.arm == "SP":
        K = args.K
        cz = np.load(f"{RES}/e5_cluster_K{K}.npz")
        lab = torch.from_numpy(cz["labels"]).cuda()
        n_req = len(lab)
        dev, pid = load_train(args.smoke)
        n = dev["label"].shape[0]
        S_FULL = EPOCHS * (n // BS); S = 40 if args.smoke else S_FULL
        pos_cl = lab[torch.from_numpy(pid.numpy()).cuda().long()]
        init = torch.load(ckp("D1b"))
        steps = [max(1, round(S * int((lab == k).sum()) / n_req)) for k in range(K)]
        print("S", S, "steps per specialist", steps, "sum", sum(steps), flush=True)
        notes["steps"] = steps
        sets = load_sets(); res = {}
        for k in range(K):
            pool = (pos_cl == k).nonzero().squeeze(1)
            print(f"SP K{K}_{k+1}: {len(pool)} positions, {steps[k]} steps", flush=True)
            tk = time.time()
            m = train_dense(f"K{K}_SP{k+1}", dev, steps[k], pool, init_sd=init, seed=k, log=log)
            notes[f"wall_sp{k+1}"] = round(time.time() - tk)
            res[f"SP{k+1}"] = eval_all(f"{pre}K{K}_SP{k+1}", m, sets)
            torch.save(m.state_dict(), ckp(f"K{K}_SP{k+1}"))
        json.dump(dict(arm=f"SP_K{K}", steps=steps, S=S, wall_s=round(time.time() - t0), notes=notes, log=log, results=res),
                  open(f"{RES}/e5_{pre}SP_K{K}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
