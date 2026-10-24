"""E10: choose alpha (miss) and gamma (focal) and then the family on VAL tree tau (tree tau of the early-stopping-selected checkpoint,
i.e. the one that was saved, selected by val chain tau). python code/e10_select.py -> results/e10_select.json"""
import os, json
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
def load(n): return json.load(open(os.path.join(RES, f"e10_{n}.json")))
def at_best(j):
    c = [x for x in j["curve"] if x["step"] == j["best_step"]][0]; return c["sel"], c["tree"]
arms = ["T1long", "missA1", "missA3", "focalG1", "focalG2"]; r = {}
for n in arms:
    j = load(n); ch, tr = at_best(j); r[n] = dict(best_step=j["best_step"], val_chain=ch, val_tree=tr, max_tree_any_step=max(x["tree"] for x in j["curve"][1:]))
miss = max(["missA1", "missA3"], key=lambda n: r[n]["val_tree"]); foc = max(["focalG1", "focalG2"], key=lambda n: r[n]["val_tree"])
fam = max([miss, foc], key=lambda n: r[n]["val_tree"])
r["selected"] = dict(miss=miss, focal=foc, family=fam)
for n in arms: print(n, r[n])
print("selected:", r["selected"]); json.dump(r, open(os.path.join(RES, "e10_select.json"), "w"), indent=1)
