# Online-training experiments

Start here for the experiment map. Each linked folder describes its intuition, design, observed results and disposition. All cached-chain results are development diagnostics; live throughput requires charged serving, collection, update and deployment work.

| Experiment | Status |
| --- | --- |
| [Recursive rollout and reach weighting](rollout-study/README.md) | Complete; stop reach expansion, retain uniform. |
| [Context-budgeted replay](replay_study/README.md) | Complete; drop age-weighting expansion. |
| [Adapter module locality](locality_study/README.md) | Complete; close quality scaling, retain modest cost tradeoff. |
| [Update-dose and learning-rate curve](budget_study/README.md) | Complete; follow-up normalized budget screen retained separately. |
| [Normalized update budget and drift](normalized_study/README.md) | Complete; close KL-controller exploration. |
| [Verified target-state collector](trace_eagle/README.md) | Complete; collector used in integrated online study. |
| [Integrated verified-state online adaptation](live_online_trace/README.md) | Complete; useful infrastructure, no net adaptation win. |
| [Adam state and warmup](optimizer_study/README.md) | Complete; stop factorial scaling. |
| [Feature and token-loss mix](loss_study/README.md) | Complete development ablation; retain mixture 0.1 baseline. |
| [Delayed gradient accumulation](batch_study/README.md) | Complete; drop expansion. |
| [Greedy boundary losses](boundary_study/README.md) | Complete; drop all boundary-loss candidates. |
| [Rooted accepted-path context audit](rooted_rollout/README.md) | Complete; close expansion. |
| [Separate draft-output calibration](output_study/README.md) | Complete; selected output candidate closed after fresh confirmation. |
| [Output calibration dose extension](output_study/budget_extension_seed0_v1/README.md) | Complete; advanced to fresh confirmation. |
| [Fresh output confirmation](output_study/fresh_confirmation_v1/README.md) | Complete; drop selected output candidate. |
| [Live decoding correctness and export](live-correctness/README.md) | Complete diagnostics; fp16 disagreement retained. |
| [Frozen and adapted checkpoint transfer](live-transfer/README.md) | Complete; no clear inference improvement. |
| [True live extra-teacher online baseline](live-online/README.md) | Complete; negative cost result for this baseline/horizon. |
| [Modern Qwen3/EAGLE3 compatibility and training](modern_pair/README.md) | Complete; modern compatibility and plasticity established in development. |
| [Modern-pair plasticity baseline](modern_pair/plasticity_64/README.md) | Complete; full training improves verification efficiency, with charged-cost tradeoffs. |
| [Modern plasticity components](modern_pair/plasticity_components/README.md) | Complete; body-only retains 99.79% of full quality, but no joint-gate winner. |
| [Verified feedback and update selection](verified_feedback/README.md) | Closed; first-repeat gate failed, second timing repeat incomplete. |
| [Modern verified-state collection](modern_trace/README.md) | Revised-gate validation passed; modest paired preparation-cost reduction on two frozen probes; zero optimizer steps, no trained online speedup claim. |

## Shared provenance and code

[Design](DESIGN.md), [initial results](RESULTS.md) and the [research ledger](RESEARCH_LOG.md) retain the development history. Historical old-pair code and tests are grouped in the [shared runtime](runtime/README.md); artifacts live beside each study README. The [path map](PATH_MAP.json) preserves old-to-new locations and SHA256 values. Use the reproduction helper for old commands and manifest paths.

Modern studies keep their native code and artifacts together in `modern_pair/` and `modern_trace/`. Their frozen source and imported dependencies remain unchanged. The interrupted verified-feedback study is closed; all old-pair flat source and artifact migrations are complete. Its partial raw results and missing terminal checks remain explicitly documented. All modern studies retain their native paths. The research loop stopped after these audits; no further experiments are running.
