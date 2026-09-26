# Sweep 3 (disprove): arXiv recency + framework code + grey literature

Date: 2026-09-25. Agent scope: arXiv API (export.arxiv.org, one query at a time, 3.5 s apart), GitHub (clone plus `gh search`), WebSearch. OpenAlex, S2 and OpenReview were not used.

**Claim under attack:** no work trains several separate draft models or draft heads jointly with a loss defined over all of them (a coverage loss −log(1 − Π_k(1 − q_k(y*))), a WTA / MCL / oracle / min-over-drafts loss, or a cross-draft diversity / negative-correlation loss) for speculative decoding or any other draft-then-verify setup.

**Verdict from this agent: no DIRECT hits and no CLOSE hits.** The claim survives this sweep. Details and caveats follow.

---

## 1. arXiv recency window (submittedDate 2026-06-01 to 2026-09-25)

Method: `search_query=(<q>) AND submittedDate:[202606010000 TO 202609252359]`, sorted by submittedDate descending, max 200 results per query. Every title and abstract was cached locally (550 unique records). A regex screen ran over all abstracts (divers|coverage|ensemble|winner|oracle|multiple choice|complementar|cooperat|co-train|jointly|set-level|at least one|multiple/parallel draft|decorrelat|negative correlation|specializ). The 282 records mentioning speculative/drafter/draft head/MTP/draft-and-verify were all screened by title, plus by abstract where plausible.

Bug note: in the first pass, the date filter bound only to the last OR term (operator precedence), so the results were out of window. I fixed this by wrapping each query in parentheses and reran everything. The log below is the corrected run. Three earlier AND-only queries were correctly dated: `"speculative decoding" AND diversity` (22), `... AND ("multiple drafters"|"multiple draft models"|"multiple drafts"|"draft ensemble")` (7), `... AND (joint|jointly) AND draft` (14). None of them surfaced a hit.

### Query log (corrected, in window)
| # | query | total | new |
|---|---|---|---|
| 1 | abs:"speculative decoding" | 158 | 158 |
| 2 | "speculative sampling" / "speculative inference" / "speculative generation" | 12 | 9 |
| 3 | drafter / drafters | 65 | 12 |
| 4 | "draft model(s)" | 52 | 8 |
| 5 | "draft head(s)" / "drafting heads" / "decoding heads" | 17 | 13 |
| 6 | "multi-token prediction" | 36 | 28 |
| 7 | draft-then-verify / draft-and-verify | 6 | 0 |
| 8 | ti:speculative | 161 | 31 |
| 9 | "multiple choice learning" | 0 | 0 |
| 10 | winner-take(s)-all | 18 | 18 (all off-topic: forecasting, neuro, finance) |
| 11 | "multiple hypotheses" AND token/language/decoding | 2 | 2 |
| 12 | "oracle loss" / min-of-k / best-of-k loss / hindsight loss | 39 | 39 (math noise) |
| 13 | "negative correlation (learning)" | 73 | 73 (noise) |
| 14 | (speculative/draft/drafter) AND ensemble | 4 | 4 |
| 15 | (speculative/drafter/multi-token) AND (coverage/complementary) | 22 | 5 |
| 16 | (speculative/drafter) AND (MoE / mixture-of-drafters / multiple / heterogeneous drafters) | 15 | 2 |
| 17 | (speculative/drafter/draft heads) AND specializ* | 19 | 7 |
| 18 | (MTP / future tokens / parallel decoding) AND (diverse / multiple heads) | 12 | 6 |
| 19 | (speculative/drafter) AND acceptance rate/length AND loss/objective/training | 26 | 0 |
| 20 | (draft tree / token tree / tree drafting) AND training/loss | 3 | 0 |
| 21 | Medusa / EAGLE / Hydra | 83 | 69 (mostly astrophysics noise) |
| 22 | (speculative/drafter) AND multi-candidate / candidate set / top-k | 20 | 4 |
| 23 | (speculative/drafter/draft) AND set-level / "at least one" / "any of" / union | 58 | 34 (noise) |
| 24 | (speculative/drafter) AND multiple/parallel/several heads / head ensemble | 0 | 0 |
| 25 | (speculative/drafter) AND co-training / cooperative / collaborative / jointly trained | 21 | 4 |
| 26 | (speculative/drafter) AND mutual / decorrelated / orthogonal / repulsive | 12 | 1 |
| 27 | draft AND verify AND (ASR / translation / recommendation / generative retrieval) | 11 | 4 |
| 28 | au:Letzelter (LoRA-MCL / rMCL author) | 2 | 2 (off-topic) |
| 29 | winner-takes-all / multi-hypothesis / hypotheses heads | 34 | 16 (vision/robotics) |
| 30 | (LM/LLM/token) AND multiple/several heads AND diverse/plausible | 0 | 0 |
| 31 | (drafts/drafter) AND lower bound / "probability that at least" / coverage probability | 1 | 0 relevant |
| 32 | (speculative/drafter) AND set of drafts / draft set / multiple proposals / proposal set | 0 | 0 |

Saturation: queries 19–32 returned no new in-scope records.

### Known-item validation (recency)
- D²SD 2606.04446: re-found (q "joint* AND draft", q1)
- DBLast 2608.05448: re-found (q1 / q3)
- LiLiCorr 2608.20530: re-found (q "joint* AND draft", q3)
- Acceptance-Aware Training 2609.24150: re-found
- JetSpec 2606.18394: re-found
- CONDOR 2609.06324: **not** re-found by the SD vocabulary. It is a diffusion-LM paper ("one-step block generation"), and its abstract never says speculative/draft. Checked by id_list. Its WTA wording is "supervised only through the sample that fits the ground truth best, so different noise can specialize". That sits outside SD vocabulary, and WTA queries 10 and 29 did not catch it either, because it never uses the phrase "winner-takes-all". This is a known vocabulary gap for WTA-in-disguise papers.

### In-window candidates opened (all NO)
| id | title | why NO |
|---|---|---|
| 2607.25852 | AngelSpec | Trains two "complementary" drafters (MTP on chat data, DFly on code/math) **separately**, each with its own per-drafter loss (KL / LK / e2e acceptance Π α). No cross-drafter term. Specialization comes from the data split. Grepped the HTML for joint/diversity/oracle/coverage |
| 2606.07710 | WhiFlash | Routes between separately trained EAGLE-3 and DFlash. "Oracle-Token/Prompt/Task" is only a hindsight upper bound for evaluation; the learned part is a router, not the drafters |
| 2609.14717 | Carryover Drafting | Single drafter. "coverage" means Recall@16 within one drafter's top-k |
| 2608.30135 | Verification-Aware Training | Single drafter plus a jointly trained verification-classifier head |
| 2608.24411 | ResiSpec | Multi-candidate verification rule, no training of multiple drafts |
| 2609.21858 | Watermarkable multi-draft sampling | Verification algorithm only |
| 2609.24197 | H-Spec | "complementary modules" are inside one drafter |
| 2608.13524 / 2608.02123 / 2607.08642 / 2609.22098 / 2607.06763 / 2606.03819 | DARTree / PCTree / DominoTree / TreeSpark / Weaver / TreeFlash | Tree construction from one drafter, mostly training-free |
| 2606.10820 | K-Forcing | Noise-driven joint k-token sampler trained by self-forcing distillation (no WTA) |
| 2609.07108, 2609.16648 | online draft co-training, GrowMTP | "co-training" means drafter trained alongside RL policy, single drafter |
| 2608.09703 | Matryoshka LM suites | Nested models trained jointly with distillation to each sub-model. No coverage/WTA/diversity; draft is one sub-model |
| 2606.04581 / 2608.29618 | Multi-SPIN | Multi-device edge systems, no training |
| 2607.29279 | ParaASR | ASR MTP branches, one per future position, staged alignment |
| 2606.26424 | Linking WTA back to GMMs | WTA for trajectory forecasting, not draft-verify |

---

## 2. Code (GitHub)

Cloned with `--depth 1` into `scratchpad/repos/`: sgl-project/SpecForge, vllm-project/speculators, NVIDIA/Model-Optimizer (modelopt/torch/speculative: eagle, medusa, dflash, dspark, domino, lilicorr plugins; NeMo speculative training delegates here), NVIDIA/Megatron-LM (MTP), snowflakedb/ArcticTraining (mlp_speculator, arctic_lstm_speculator), snowflakedb/ArcticInference, FasterDecoding/Medusa, zankner/Hydra, SafeAILab/EAGLE, haiduo/Jakiro, AMD-AGI/Gumiho, AMD-AGI/PARD, apple/ml-recurrent-drafter, plus the small repos jsrowan/MultiDraftSpeculativeDecoding, tanish-malekar/Multi-Draft-Speculative-Decoding, furiosa-ai/TABED and sudsho/speculative-decoding-medusa.

Greps over `*.py`, excluding tests:
- `winner|\bwta\b|oracle_loss|min_loss|coverage_loss|1 - torch.prod|cumprod|decorrelat|diversity|negative.correlation|multiple.choice|mcl_loss|any_of|at_least_one|hindsight`
- `logsumexp|.amin(|torch.min(|.min(dim|argmin|torch.prod(|.prod(dim|log1p(-|ensemble|num_drafters|draft_models|multi_draft`

Findings:
- Every `cumprod` hit is the **within-chain** accepted-prefix product (e.g. `SpecForge/specforge/algorithms/common/dflash_family_model.py:131,193,209,519`; `speculators/src/speculators/losses/utils.py:103`; `Model-Optimizer/.../hf_dflash.py:193`; `.../hf_lilicorr.py:364,581`). None of them is a product across drafts.
- Every `logsumexp` hit is a vocabulary normalizer (`SpecForge/.../eagle3/model.py:607,649`, `domino_loss_triton.py`, `hf_lilicorr.py:343`).
- `min_loss_tokens` is a data filter. "winner" in `speculators/losses/fused.py:57` is a kernel-benchmark comment.
- Medusa-style losses (ModelOpt `hf_medusa.py:138-153`, Arctic `mlp_speculator/train.py:317-327`, `arctic_lstm_speculator/train.py:221-231`) are all a plain `sum` of per-offset cross-entropies.
- The multi-draft repos: jsrowan (inference-time multi-draft coupling, VAE compression demo), tanish-malekar (task-specific drafters KL-distilled **separately**, plus a domain classifier), TABED (training-free test-time ensemble). None has a joint loss.

`gh search repos` (24 queries: "multi-drafter", "diverse drafters", "draft ensemble", "mixture of drafters", "parallel drafters", …) and `gh search code` (25 queries: "wta_loss" with draft/vocab/lm_head, "diversity_loss" with medusa/drafter, "coverage_loss" draft, "mcl_loss" speculative, "multi_drafter", "drafter_ensemble", "draft_ensemble", …) turned up only off-topic repos (WTA in trajectory/world-model code, rMCL audio) and comeusr/diversed. DIVERSED is ensemble **verification** (draft+target mix), not multiple drafts. Code search works: sanity queries `medusa_heads` and `wta_loss` return results.

**Code result: no framework or fork implements a loss that combines several same-position drafts or heads.**

---

## 3. Grey literature

WebSearch covered:
- engineering blogs: Together ATLAS, Fireworks docs, Baseten EAGLE-3 training, Snowflake Arctic speculator posts, NVIDIA technical blog
- MLSys 2026 virtual site: SpecDiff-2, PRISM, DAS, ReSpec, Sparse Self-SD, "Performance or Illusion?"
- proceedings.mlr.press and neurips.cc 2025
- the hemingkx/SpeculativeDecodingPapers list (updated 2026-06-27)

Items surfaced, all NO:
- MetaSD (known)
- Ens-Eagle: part of OnlineSPEC 2603.12617 (known). It is an online ensemble weighting of EAGLE heads, not a joint training loss
- HedgeSpec: regret-minimizing selection over a fixed pool of drafters
- Online Speculative Decoding (ICML'24): multiple drafts updated per query domain, separately
- Halfway SD: joint drafter-**target** LK training
- DIVERSED: ensemble verification
- PRISM: different parameters per step, not per candidate
- Amphista: bi-directional heads, one per position
- Multilingual specialized drafters: trained separately
- In-batch Ensemble Drafting / TABED: training-free
- LoRA-MCL (known): WTA over LoRA heads for diverse generation, no verifier

---

## Summary

- DIRECT: 0. CLOSE: 0.
- AngelSpec 2607.25852 is the nearest in-window item: two deliberately complementary drafters with a per-token hindsight "oracle" used in WhiFlash. Training is still separate, and specialization comes from the data split.
- Known items re-found: D²SD, DBLast, LiLiCorr, AAT, JetSpec. CONDOR was missed by the SD vocabulary; it is findable only by id or by WTA paraphrase.
- Counts: 32 corrected arXiv queries (+3 early AND-only), 550 unique in-window records, 282 SD-relevant screened, about 20 opened. 19 repos cloned and grepped. About 50 gh search calls, about 15 web searches.

### Gaps
- The arXiv `abs:` search is phrase-literal. Papers that describe WTA without the words (like CONDOR) can slip through, as can a coverage loss written only as an equation.
- Full text was not grepped for all 282 SD papers, only abstracts plus about 20 opened HTMLs.
- OpenReview (ICLR 2027 submissions, due around early October) is unavailable, and so are paywalled MLSys/OSDI full texts.
- Private or industrial speculator code (Together ATLAS, Fireworks, Cerebras) is closed source.
