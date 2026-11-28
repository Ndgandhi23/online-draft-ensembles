# Experiments

| Family | Question and results | Status |
| --- | --- | --- |
| [Data-order diversity](v2-data-order/README.md) | Five otherwise identical online heads develop different behavior; domain-switch causality remains confounded. | Complete historical snapshot |
| [Joint coverage](joint-coverage/README.md) | Train three heads with a coverage loss and variants (margin, reweight, residual, MCL) against independent controls. Scored the way a tree uses them, three heads beat their best head's top-3 in 13 of 15 runs by 0.7–1.7 points, one seed, at 3× the compute. | Complete; equal-compute single head untested |
| [MoE and specialization: E01–E12](MoEficationSetUp/README.md) | Capacity, input views, expert banks, depth, data scale and uncertainty. Most diversity avenues close; single-draft depth training remains useful. | Complete legacy studies |
| [Online training](online-training/README.md) | Rollout, replay, optimizer/loss/locality/batch, budgets, live transfer and training, modern pair, feedback and plasticity. | Closed development screens and diagnostics |

Each study README separates intuition, design, evidence and disposition. Historical source snapshots and frozen manifests are retained. Model checkpoints (`*.pt`) are not on main; they're on the `origin/Dan` branch. Missing results are marked explicitly; cached-chain tau and estimated speedups are distinguished from measured live throughput. Old-pair migration is complete; modern studies retain their native experiment folders. The research loop is stopped after final audits.
