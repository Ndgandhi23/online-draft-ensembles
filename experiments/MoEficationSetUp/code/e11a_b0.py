"""E11a add-on: score the B0 EAGLE-1 head (original, no tuning) on the same E11a test requests (same order as e11a_main.npz). Saves results/e11a_<tag>_B0.npz."""
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e3_views as e3, e6_sim as sim
from e11a_train import exact_items, score_item, get_lm
TEST = {"math": ["gsm_test"], "sql": ["spider"], "code": ["code_test11", "humaneval", "mbpp"], "sum": ["cnndm"], "qa": ["nq"], "ml": ["ml_test11"], "chat": ["mtbench", "alpaca"]}
tag = sys.argv[1] if len(sys.argv) > 1 else "main"
head = sim.build_head("B0"); lm = get_lm().float(); tr, ch, reg = [], [], []
for ri, (r, sps) in enumerate(TEST.items()):
    for sp in sps:
        for it in exact_items(sp):
            a, b, n = score_item(head, lm, it, 1, True); tr.append(a); ch.append(b); reg.append(ri)
np.savez(os.path.join(e3.RES, f"e11a_{tag}_B0.npz"), tree=np.array(tr), chain=np.array(ch), regime_idx=np.array(reg))
print("B0 done", len(tr), np.nanmean(tr), np.nanmean(ch))
