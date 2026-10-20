# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A research repo (not a software package) for a paper on **jointly trained draft ensembles for speculative decoding** ("Rashomon drafts"): train K draft heads so that together they cover the target model's tokens, and compare against one strong draft, independently trained drafts, and SpecInfer-style boosting at equal tree size and training compute. `README.md` has the pitch and status; `proposal/proposal.md` (also `.tex`/`.pdf`) is the formal proposal.

There is no build, lint, or test setup. Code is a handful of Python scripts plus a SLURM script.

## Local Python environment

Use the `ai-tools` conda environment (`C:\Users\DaGuest\miniconda3\envs\ai-tools`, Python 3.11) for all local work. Do not create venvs or use other environments. Installing libraries into `ai-tools` is fine (`python -m pip install ...` with that env's python). Local GPU is an RTX 5070 with 12 GB VRAM, so keep usage low.

## Working style: Opus manages, Sonnet agents implement

Use Sonnet agents (Agent tool, `model: "sonnet"`) for any implementation work: writing or editing code, running experiments, data caching. The main Opus session acts as a sequential planner and manager: break the work into ordered steps, delegate each step with a self-contained brief, check the results, and decide the next step. Keep the main session out of hands-on coding unless the change is trivial. Use the sequential-thinking MCP server for planning when it is connected.

## Layout

- `notes/` — `CHECKLIST.md` (the gated list of everything the paper needs; offline gates O1–O3 decide whether online work is worth doing), `THE-GAP.md`, `WHAT-WE-LEARNED.md`.
- `prior-art/` — literature landscape and the novelty `verdict.md`. SpecInfer (arXiv 2305.09781) already did prompt-level boosting, so claims must be framed as token-level / soft-weighted / equal-compute, not "first".
- `experiments/v2-data-order/` — **snapshot** (taken 2026-09-26) of results and analysis scripts from the sibling repo `../student-multiplicity/onlinespec-rashomon-experiment/` (five heads differing only by data order). The analysis scripts expect that original repo's paths; don't expect them to run from here unchanged. Treat `results/` as read-only data.
- `experiments/joint-coverage/` — offline joint training of 3 EAGLE-1 heads with a set-coverage loss term. `code/train_joint.py` is the canonical copy; `code/summarize.py` pulls logs and prints the results table; `results/jobs.txt` records submitted SLURM job IDs.
- `experiments/MoEficationSetUp/` — v3 proof of concept: forced routing diversity inside one MoE-fied EAGLE FFN. `experiment1.md` is the design; `roadmap.md` is the handoff (refinements for the local 12 GB GPU, status, measurements, next steps) and is the first file to read; `code/` has `01_cache.py`, `moe.py`, `02_run.py`, `03_report.py`. This one runs locally (not on Amarel); `cache/` is gitignored and holds the 13.5 GB teacher download.
- `lectures/` is gitignored.

## Running experiments (remote, not local)

Training does not run on this machine. `train_joint.py` imports `measure_round.py` and upstream EAGLE from the `onlinespec-rashomon-experiment` repo on the Amarel cluster, so it must be synced there and run on a GPU node (needs ≥36 GiB GPU memory; the slurm script asserts this):

```bash
rsync -a code/train_joint.py amarel:onlinespec-rashomon-experiment/implementation/rashomon/
rsync -a code/run_joint_amarel.slurm amarel:onlinespec-rashomon-experiment/infra/
ssh amarel 'cd ~/onlinespec-rashomon-experiment && sbatch --exclude=gpuk007 --export=ALL,LAM=0.1,LR=5e-5 infra/run_joint_amarel.slurm'
```

`LAM` and `LR` are required; add `SMOKE=1` for a tiny end-to-end check. Outputs land in `/scratch/ndg53/onlinespec-rashomon/joint/lam<λ>_lr<lr>/`. Then, from `experiments/joint-coverage/`:

```bash
python code/summarize.py            # rsync log.jsonl files from Amarel, print table
python code/summarize.py --no-pull  # summarize what's already in results/
```

## Key technical details

- Target is frozen Vicuna-7B-v1.3; drafts are EAGLE-1 heads warm-started from the `gsm_shift` checkpoint (with the pairing fix). Data are target-greedy GSM8K responses, split by chunk: 0–79 train, 80–89 val, 90–99 test. Choose λ and learning rate on val; score test once per run.
- Per-head loss is upstream EAGLE's (feature SmoothL1 + 0.1 × soft CE). The set-level coverage term is `λ · mean −log(1 − ∏ₖ(1 − qₖ(y*)))`. λ = 0 is the v2 baseline (heads differ only by data order).
- Alignment follows upstream `train.py` with `EAGLE_SHIFT=1`: head is fed (h_j, x_{j+1}) and predicts h_{j+1}.
- Past bug to avoid: clamping before negating made the coverage term NaN with zero gradient, so λ > 0 silently trained like λ = 0. Training now stops on non-finite loss; keep that check, and verify new loss terms against a direct computation.
- `experiments/joint-coverage/README.md` has a dated status log; append to it when launching or fixing runs.
