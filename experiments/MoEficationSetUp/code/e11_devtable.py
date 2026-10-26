import json, glob, os, sys
for f in sorted(glob.glob("results/e11b_dev_*.json")):
    d = json.load(open(f))
    for k, v in d["arms"].items():
        mi, h = v.get('MI_regime_expert'), v.get('H_regime')
        print(f"{os.path.basename(f)[9:-5]:18s} {k:12s} tau_tree={v['tau_tree']:.4f} chain={v['tau_chain']:.4f} nexp={v.get('n_experts_final')} MI/H={'' if mi is None else round(mi/h,3)} wall={v['wall']:.0f}")
