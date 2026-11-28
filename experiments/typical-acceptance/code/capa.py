"""Chance-adjusted agreement (CAPA, Goel et al. 2025, arXiv 2502.04313) for the typical-acceptance sweep (CPU only).

Replaces raw flip rates, which don't adjust for accuracy: two models that are each right 10% of the time agree on
at least 80% of problems by chance. For a pair of models j, l over the same problems:
  kappa = (c_obs - c_exp) / (1 - c_exp)
  correctness:  c_obs = share of problems both right or both wrong; c_exp = a_j a_l + (1 - a_j)(1 - a_l)
                (error consistency, Geirhos et al. 2020; what CAPA reduces to with 0/1 outputs)
  answer (GSM8K only, CAPA's "different mistakes" point): c_obs = share with the same extracted final answer
                (two different wrong numbers count as disagreement); c_exp = a_j a_l (open-ended answers: chance
                of the same wrong number taken as 0, so this is an upper bound on chance-adjusted agreement)
kappa = 0: no more alike than independent models of the same accuracy; 1: identical right/wrong pattern.
No probabilities are used (we keep only final answers), so this is the discrete version of CAPA.

Groups (3 members each, kappa = mean over the 3 pairs), per run x prompt set, on the problems every file shares:
  seed heads @ greedy / eps*      h1-h3, same decoding setting
  start vs seed heads @ setting   mean kappa of start with h1, h2, h3
  seed heads @ lossless sample    h1-h3 at the same sampling seed (EAGLE tree rejection sampling, T = 0.7), mean over seeds
  sampling seeds, one head        one head across sampling seeds 0-2, mean over h1-h3 (spec sampling)
  sampling seeds, target alone    Vicuna-7B alone, 3 seeds (sample_seeds.py)
Lossless sampling is a check: every head's output distribution is the target's, so the two "sampling seeds" rows
should match, and seed heads at the same sampling seed should agree no more than chance beyond the shared seed.
95% bootstrap CIs over problems. Metrics: GSM8K correct, code EvalPlus base tests.
Usage: python capa.py --dir results/raw --out results/capa.md
"""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

SETTINGS = ["greedy", "eps0.25", "eps0.09", "eps0.03", "eps0.01"]
HEADS = ["h1", "h2", "h3"]
SEEDS = [0, 1, 2]
SEED_FILE = {"probe": "probe_gsm8k", "gsm8k_test500": "gsm8k_test500", "humaneval": "humaneval",
             "mbppplus": "mbppplus"}
PAT = re.compile(r"(set(?:_g_mixed4|_g_hard)?)_(probe|gsm8k_test500|humaneval|mbppplus)_(\S+)\.scores\.jsonl$")


def load(fn, metric):
    """id -> head -> (correct, answer)."""
    D = defaultdict(dict)
    for l in open(fn):
        s = json.loads(l)
        if s.get("rep", 0) == 0 and metric in s:
            D[s["id"]][s["head"]] = (int(s[metric]), s.get("answer"))
    return D


def kappa_pair(cj, cl, aj=None, al=None):
    """cj, cl: (B, n) 0/1 arrays (B bootstrap rows). Returns correctness kappa and, if answers given, answer kappa."""
    pj, pl = cj.mean(1), cl.mean(1)
    obs = (cj == cl).mean(1)
    exp = pj * pl + (1 - pj) * (1 - pl)
    k = np.where(exp < 1, (obs - exp) / np.maximum(1 - exp, 1e-12), np.nan)
    if aj is None:
        return k, None
    obs_a = (aj == al).mean(1)
    exp_a = pj * pl
    return k, np.where(exp_a < 1, (obs_a - exp_a) / np.maximum(1 - exp_a, 1e-12), np.nan)


def group_kappa(members, pairs, idx):
    """members: list of (correct (n,), answer codes (n,) or None); pairs: index pairs; idx: (B, n) resample."""
    ks, ka = [], []
    for j, l in pairs:
        cj, cl = members[j][0][idx], members[l][0][idx]
        aj = members[j][1][idx] if members[j][1] is not None else None
        al = members[l][1][idx] if members[l][1] is not None else None
        k, a = kappa_pair(cj, cl, aj, al)
        ks.append(k)
        if a is not None:
            ka.append(a)
    return np.mean(ks, 0), (np.mean(ka, 0) if ka else None)


def fmt(v):
    if v is None:
        return "–"
    m, lo, hi = v[0], np.nanpercentile(v[1:], 2.5), np.nanpercentile(v[1:], 97.5)
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/raw")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    files = defaultdict(dict)
    for fn in sorted(glob.glob(os.path.join(args.dir, "set*.scores.jsonl"))):
        m = PAT.match(os.path.basename(fn))
        if m:
            files[(m.group(1), m.group(2))][m.group(3)] = fn

    rows = ["| Run | Prompts | n | Group | Accuracy (%) | Kappa, correctness | Kappa, answer (GSM8K) | "
            "Disagreement vs resampling |",
            "|---|---|---|---|---|---|---|---|"]
    for (run, ps), by in sorted(files.items()):
        metric = "correct" if ps in ("probe", "gsm8k_test500") else "base_pass"
        gsm = metric == "correct"
        src = {st: load(by[st], metric) for st in SETTINGS if st in by}
        samp = {k: load(by[f"sample_seed{k}"], metric) for k in SEEDS if f"sample_seed{k}" in by}
        tfn = os.path.join(args.dir, f"target_{SEED_FILE[ps]}_sample.scores.jsonl")
        tgt = load(tfn, metric) if os.path.exists(tfn) else {}

        need = [(D, ["start"] + HEADS) for D in list(src.values()) + list(samp.values())]
        if tgt:
            need.append((tgt, [f"seed{k}" for k in SEEDS]))
        ids = sorted(i for i in need[0][0] if all(i in D and all(h in D[i] for h in hs) for D, hs in need))
        if not ids:
            continue
        n = len(ids)
        idx = np.vstack([np.arange(n), rng.integers(0, n, (args.boot, n))])

        codes = {}

        def member(D, h):
            c = np.array([D[i][h][0] for i in ids])
            if not gsm:
                return c, None
            a = np.array([codes.setdefault(str(D[i][h][1]), len(codes)) if D[i][h][1] is not None else -1 - j
                          for j, i in enumerate(ids)])   # missing answer never matches
            return c, a

        P3 = [(0, 1), (0, 2), (1, 2)]
        k_tgt = group_kappa([member(tgt, f"seed{k}") for k in SEEDS], P3, idx)[0] if tgt else None

        def add(label, members, pairs):
            acc = np.mean([m[0].mean() for m in members])
            k, a = group_kappa(members, pairs, idx)
            # disagreement relative to resampling the target: (1 - kappa) / (1 - kappa_target), same bootstrap rows
            rel = fmt((1 - k) / np.maximum(1 - k_tgt, 1e-12)) if k_tgt is not None else "–"
            rows.append(f"| {run} | {ps} | {n} | {label} | {100 * acc:.1f} | {fmt(k)} | {fmt(a) if gsm else '–'} | {rel} |")

        for st, D in src.items():
            add(f"seed heads @ {st}", [member(D, h) for h in HEADS], P3)
            add(f"start vs seed heads @ {st}", [member(D, h) for h in ["start"] + HEADS], [(0, 1), (0, 2), (0, 3)])
        if len(samp) == 3:
            # seed heads at the same sampling seed: pool the 3 seeds' pairs
            mem = [member(samp[k], h) for k in SEEDS for h in HEADS]
            add("seed heads @ lossless sample (same sampling seed)", mem,
                [(3 * k + a, 3 * k + b) for k in range(3) for a, b in P3])
            mem = [member(samp[k], h) for h in HEADS for k in SEEDS]
            add("sampling seeds, one head (lossless spec sampling)", mem,
                [(3 * h + a, 3 * h + b) for h in range(3) for a, b in P3])
        if tgt:
            add("sampling seeds, target alone", [member(tgt, f"seed{k}") for k in SEEDS], P3)

    L = ["# Chance-adjusted agreement (CAPA) across seed heads, settings and sampling seeds", "",
         "Kappa = (observed agreement − chance agreement) / (1 − chance agreement); 0 = no more alike than independent "
         "models of the same accuracy, 1 = identical. Correctness kappa is error consistency (discrete CAPA). Answer "
         "kappa (GSM8K) counts two different wrong numbers as disagreement and takes chance agreement on a wrong number "
         "as 0. Mean over the 3 pairs in each group; 95% bootstrap CI over problems. Disagreement vs resampling = "
         "(1 − kappa) / (1 − kappa of the target alone across sampling seeds), correctness kappa: below 1 means the group "
         "changes answers less than resampling the target. See capa.py for definitions.", ""]
    text = "\n".join(L + rows) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
