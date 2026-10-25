"""Homogenization (Ganesh et al. 2026, arXiv 2610.09824) and churn metrics for online draft heads.

Reads the per-position scalars saved each round by measure_round.py and reports, per round:

  conformity    mean over positions of the variance across heads of each head's score
                (score = 1 - TV(q_k, p), the expected acceptance of one drafted token).
                Ganesh Def 3.2: homogenization = this shrinks over rounds.
  disagree      mean pairwise top-1 disagreement between heads (coarser conformity).
  polarization  distance of the heads' mean score from the nearer end of [0, 1], averaged over
                positions (Def 3.3: shrinks = drift to an extreme). For Ens-EAGLE also
                1 - max Hedge weight (0 = all weight on one head).
  inertia       |change in the round's mean score| from round t to t+1 (Def 3.4: shrinks).
  neg_flip      per head, share of positions whose top-1 was right before the round's update and
                wrong after it (churn). 'set' versions use "some head is right".
  pos_flip      the reverse (wrong -> right).

Caveat: 'before' and 'after' are scored on the round's own chunk, which the update has just
trained on, so these are in-sample flips: a lower bound on churn on unseen text.

Usage: python analyze.py   (writes per-round CSVs and summary.md next to this file)
"""

import csv
import glob
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = "/Users/neilgandhi/Documents/Research/student-multiplicity/qian2026-spec-decoding/results"
RUNS = {
    # name: (dir, number of heads, has Hedge weights, description)
    "v2_independent": (f"{RAW}/v2-five-students/raw/run_switch_v2A_fix", 5, False,
                       "5 heads, one learning rate, no interaction (fixed code)"),
    "ens_eagle_upstream": (f"{RAW}/v1-three-heads/raw/run_switch_upstreamgrid", 3, True,
                           "Ens-EAGLE, 3 learning rates 5e-4/1e-3/1e-1, Hedge-weighted merge (released code)"),
    "ens_eagle_b10": (f"{RAW}/v1-three-heads/raw/run_switch_b10", 3, True,
                      "Ens-EAGLE, paper config B.10 (released code); only some rounds kept per-position data"),
}
SWITCH = 50


def round_metrics(z, n):
    s = np.stack([z[f"one_minus_tv_set{k+1}"] for k in range(n)])      # [n, P]
    a = np.stack([z[f"acc_top1_set{k+1}"] for k in range(n)]) > 0.5     # [n, P]
    b = np.stack([z[f"acc_top1_post{k+1}"] for k in range(n)]) > 0.5
    m = s.mean(0)
    out = {
        "positions": s.shape[1],
        "mean_score": float(m.mean()),
        "conformity_var": float(s.var(0).mean()),
        "polarization_dist": float(np.minimum(m, 1 - m).mean()),
        "acc_mean": float(a.mean()),
        "acc_set_any": float(a.any(0).mean()),
        "neg_flip_mean": float((a & ~b).mean(1).mean()),
        "pos_flip_mean": float((~a & b).mean(1).mean()),
        "neg_flip_set": float((a.any(0) & ~b.any(0)).mean()),
        "pos_flip_set": float((~a.any(0) & b.any(0)).mean()),
    }
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # top-1 tokens are not saved, so disagreement uses the stored pairwise-mean ambiguity when present
    if "ambiguity_pairmean_set" in z.files:
        out["disagree"] = float(z["ambiguity_pairmean_set"].mean())
    else:
        # ambiguity_set = some pair disagrees; for 3 heads that's the closest stored quantity
        out["disagree_anypair"] = float(z["ambiguity_set"].mean())
    out["pairs"] = len(pairs)
    return out


def hedge_weights(run_dir):
    with open(os.path.join(run_dir, "rounds.csv")) as f:
        rows = list(csv.DictReader(f))
    return {int(r["round"]): [float(r[f"w{k}"]) for k in (1, 2, 3)] for r in rows if "w1" in r}


def main():
    summary = ["# Homogenization and churn in online draft heads", "",
               "Metrics from Ganesh et al. 2026 (arXiv 2610.09824) plus churn; see `analyze.py` for definitions. "
               f"Stream: GSM8K rounds 0–{SWITCH-1}, Spider from round {SWITCH}.", ""]
    for name, (d, n, hedge, desc) in RUNS.items():
        files = sorted(glob.glob(f"{d}/measure/tokens/round_*_scalars.npz"))
        weights = hedge_weights(d) if hedge else {}
        rows = []
        for f in files:
            t = int(re.search(r"round_(\d+)", f).group(1))
            r = {"round": t, **round_metrics(np.load(f), n)}
            if t in weights:
                r["hedge_1_minus_maxw"] = 1 - max(weights[t])
            rows.append(r)
        for i in range(1, len(rows)):
            if rows[i]["round"] == rows[i - 1]["round"] + 1:
                rows[i]["inertia_dmean"] = abs(rows[i]["mean_score"] - rows[i - 1]["mean_score"])
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "round", k))
        with open(os.path.join(HERE, f"rounds_{name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

        def block(lo, hi, k):
            v = [r[k] for r in rows if lo <= r["round"] <= hi and k in r]
            return f"{np.mean(v):.4f}" if v else "–"

        summary += [f"## {name}", "", f"{desc}. {len(rows)} rounds with per-position data.", "",
                    "| rounds | mean score | conformity (var) | disagree | polarization | inertia | neg flip / head | neg flip / set | pos flip / head |"
                    + (" 1 − max Hedge w |" if hedge else ""),
                    "|---|---|---|---|---|---|---|---|---|" + ("---|" if hedge else "")]
        dkey = "disagree" if n == 5 else "disagree_anypair"
        for lo, hi in [(1, 9), (10, 24), (25, 49), (50, 54), (55, 74), (75, 99)]:
            if not any(lo <= r["round"] <= hi for r in rows):
                continue
            summary.append(f"| {lo}–{hi} | " + " | ".join(block(lo, hi, k) for k in
                           ["mean_score", "conformity_var", dkey, "polarization_dist", "inertia_dmean",
                            "neg_flip_mean", "neg_flip_set", "pos_flip_mean"]
                           + (["hedge_1_minus_maxw"] if hedge else [])) + " |")
        summary.append("")
    with open(os.path.join(HERE, "summary.md"), "w") as f:
        f.write("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
