"""E9: choose depth gate g in {1,2,3} per pair on the fixed 100-prompt sharegpt_val subset. python code/e9_select.py -> results/e9_select.json"""
import os, sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6_sim as sim, e8_train as e8
torch.backends.cuda.matmul.allow_tf32 = False
lm = torch.load(os.path.join(e8.CACHE, "lm_head.pt")).to("cuda").float(); val = e8.Val(lm)
H = {n: sim.build_head(n) for n in ("T1k12", "T1sk12", "MCLAk12", "MCLBk12")}
res = {"own": {n: val.tau_g([H[n]], 1) for n in H}}; print("own-tree val tau:", res["own"], flush=True)
for a, b in [("T1k12", "MCLAk12"), ("MCLAk12", "MCLBk12")]:
    r = {}
    for g in (1, 2, 3): r[g] = val.tau_g([H[a], H[b]], g); print(f"{a}+{b} g={g}: val tree tau {r[g]:.4f}", flush=True)
    r["best_g"] = max((1, 2, 3), key=lambda g: r[g]); res[f"{a}+{b}"] = r
json.dump(res, open(os.path.join(e8.RES, "e9_select.json"), "w"), indent=1)
