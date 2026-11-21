# Future work and limitations in the in-scope papers (2026-10-25)

Every future-work item and stated limitation in the in-scope online draft-training papers (`README.md`, `merged.md`). The fulltext notes don't record these fields, so each paper was read again:

- arXiv HTML, latest version on 2026-10-25, fetched 5 s apart;
- MTP-RL from the ACL Anthology PDF (2026.findings-acl.1871);
- the grey sources from their blog or doc page.

For each paper I read the conclusion, limitations, discussion and appendix sections, and searched the full text for "future", "leave/left", "limitation", "open question", "not evaluated" and similar.

Scope note: `README.md` says "21 papers", but its table and `merged.md` list 20 in-scope papers (MTP-RL included). OCC, Draft-OPD and PPOW are out. All 20 are covered below.

Type key:

- **FW**: future work, stated as a next step.
- **LIM**: limitation, stated as a weakness of the paper's own method or study.

Criticisms of other methods are not included.

---

## Serving-time papers

### OSD (2310.07177)

- **§4.2.1 Algorithm (Discussion)**: "Determining the optimal eviction/retention strategy is a subject for future exploration."
  - FW. Which replay data to keep is left open; OSD keeps the whole buffer and drops it after each update.
- **§4.3 Draft Model Customization and Routing**: "We leave it as feature work [sic] to identify the optimal routing queries and number or size of these customized draft models."
  - FW. How many per-topic drafts to use, how large, and how to route queries to them is left open.
- **§5.1 Offline Evaluation**: "The optimal distance measurement or sampling method varies depending on the task and model, and we leave it to future work to find the best combination."
  - FW. The choice of distillation loss (FKL, RKL, JSD) and sampling is left open.
- **§5.3 Real Workloads & Customized Draft Model**: "We do think there is the trade-off between the number of draft models and the memory consumption and leave it to future research to decide the optimal number of draft models and the best classification strategy."
  - FW. More drafts cost memory, and the right number and routing classifier are left open.

### Domain draft models: best practices (2503.07807, borderline)

- None stated. §4 and §5 report that offline beats online by 11–25%, as a finding, not as a weakness of the study.

### OmniDraft (2507.02659)

- **§4.4 Limitations**: "1) Although we are training on incoming data for online adaptation of the drafter, since it is limited to a single iteration of the data stream, there is still potential for instability on new unseen data."
  - LIM. One pass over the stream may leave the drafter unstable on new data.
- **§4.4**: "2) We currently use the full n-gram cache per task per target model, however, should memory become a bottleneck, it would require optimized cache eviction policy to cater to edge devices."
  - LIM. The n-gram cache grows without bound, so memory-limited devices would need an eviction policy.
- **§4.4**: "3) Special tokens that do not have direct mapping currently would require some additional effort to handle. Consequently, this would make it less seamless to integrate multi-modal tasks."
  - LIM. Cross-vocabulary mapping breaks on special tokens, which blocks multimodal use.
- **§4.4**: "As part of our future plan of action, although cross-vocabulary speculative decoding already implicitly includes the adaptive proposal length due to n-gram merge, we are working towards incorporating an explicit adaptive head in the cross-vocabulary setting."
  - FW. They plan an explicit draft-length head for the cross-vocabulary setting.

### DVI (2510.05421)

- **App. A, Hardware**: "Due to compute and time constraints, we did not replicate all experiments on different GPUs."
  - LIM. Most results come from one H100. A subset was repeated on an A40.

### TIDE (2602.05145)

- **§VI-A Draft Architecture Dependence**: "Extending TIDE to support alternative draft architectures would require rethinking how training signals are collected and what intermediate representations are reused, which we leave as future work."
  - FW + LIM. The training-signal pipeline only works for EAGLE-3, which reads target hidden states.
- **§VI-B Adaptation Latency Under Rapid Distribution Shifts**: "If the workload shifts faster than this adaptation cycle, the temporal locality window may close before the updated draft model is deployed."
  - LIM. Under abrupt shifts the updated draft arrives too late. The fallback turns speculation off.
- **§VI-B**: "A more fundamental solution would be to maintain a pool of domain-specialized draft model checkpoints, allowing the system to switch to a previously trained checkpoint upon detecting a familiar distribution rather than retraining from scratch."
  - FW. Keep one draft per domain and switch to it when a known domain comes back.
- **§VI-C Catastrophic Forgetting Under Recurring Workloads**: "We have not evaluated how such degradation accumulates over repeated workload transitions, leaving long-term behavior under recurring workloads as an open question."
  - LIM. Forgetting across repeated domain switches was never measured.
- **§VI-C**: "We leave the design of such a multi-draft-model management strategy as future work."
  - FW. Routing requests among several online drafts is left open.
- **§VII Conclusion**: "Future work includes extending TIDE with a pool of domain-specialized draft model checkpoints to mitigate catastrophic forgetting under recurring workloads, and generalizing the training signal extraction pipeline to draft architectures beyond EAGLE-3."
  - FW. Restates the two items above.

### Aurora (2602.06932, v5)

- **§6, "Performance with different batch size."**: "at batch size 32, verification overhead dominates and speculative decoding is slightly slower than the baseline."
  - LIM. On Qwen3-Coder-Next, the gain disappears at large batch.
- **§6, same paragraph**: "Future work includes making speculative decoding faster for hybrid models, potentially by using multistep kernels [31]."
  - FW. Speculation on hybrid (linear-attention) targets needs faster kernels.

### OnlineSPEC / Ens-EAGLE (2603.12617, v2)

- **§3.1, after Corollary 1**: "While such convexity-based conditions may not strictly hold for neural network optimization, the resulting analysis still provides valuable justifications for the key factors governing the acceleration rate."
  - LIM. The regret guarantees, including the ensemble's Corollary 3, assume convex losses, which networks don't satisfy.
- **App. C.2 Bandit Online Learning**: "Specifically, one can maintain a pool of candidate draft models (or hyperparameter configurations) and use bandit algorithms such as UCB or EXP3 to adaptively select the best-performing option at each step based on the observed acceptance rates. … We leave this extension as future work."
  - FW. Select among a pool of drafts with bandit feedback, instead of full-information updates.
- **App. C.3 Combining Optimistic Online Learning and Ensemble Learning**: "Such a combination would enable the draft model to both exploit temporal locality via optimism and hedge against abrupt distribution shifts via ensemble, potentially leading to further performance improvements. Nevertheless, incorporating both techniques into the Online Spec framework may bring additional algorithm complexity, we leave this extension as future work."
  - FW. Combine Opt-Hydra's optimism with Ens-EAGLE's Hedge ensemble, Sword++-style.
- **App. C.4 Speculative Decoding in On-Policy Reinforcement Learning**: "Our Online Spec framework is naturally suited to address this challenge, as it enables the draft model to continuously adapt to the evolving target policy through interactive feedback."
  - FW (implied, untested). The framework is said to suit RL rollouts but has no experiment there.
- **App. E Limitation**: "Our experiments train initial draft models from scratch on offline data, rather than directly adopting publicly released checkpoints."
  - LIM. Gains are shown only from weak, from-scratch drafts, not from released EAGLE checkpoints.
- **App. C.1** (candidate length) is presented as a corollary with a proof, not as future work. It is not counted.

### Test-Time Speculation, TTS (2605.09329)

- **App. C.2 Limitations And Future Work**: "First, the gradient update to adapt the speculator is currently implemented as a sequence of standard pytorch kernels. Fusing these into a custom kernel would reduce the latency of each update, and improve throughput across all strides."
  - LIM + FW. The per-round update is slow; a fused kernel would help.
- **App. C.2**: "Second, the update stride is currently fixed and and applied statically across all speculation rounds. We could, however, adapt the stride online based on the observed acceptance length … Both these optimizations are orthogonal to the main contributions of this paper, and therefore we defer them to future work."
  - LIM + FW. The update frequency is fixed and could adapt to acceptance length.

### EvoSpec (2605.27390)

- **§6 Limitations**: "EvoSpec relies on CPU retrieval, offline indices, and sufficient CPU–GPU overlap; limited overlap may reduce latency gains, although asynchronous retrieval does not block verification."
  - LIM. The vocabulary-retrieval part depends on CPU headroom.
- **§6**: "Evaluation covers two model families, selected domains, and 144 English trajectories exceeding 50 turns, but not multilingual or substantially longer conversations."
  - LIM. Narrow evaluation: no multilingual or very long conversations.

### AdaFlash (2607.19223)

- **App. B.2 Additional Experimental Results**: "We attribute this to an engineering limitation: SGLang's current support for the Gated DeltaNet architecture does not yet allow a fully efficient implementation of variable-length verification scheduling, so the adaptive length head incurs additional overhead under high-concurrency serving on this model."
  - LIM. On the linear-attention target, the length head costs time at high concurrency.
- **App. B.2**: "In the future, we plan to adapt AdaFlash to the OpenPangu-2.0-Flash model (openPangu Team, 2026)."
  - FW. Port to one more target model.

## Online during RL

### FastGRPO (2509.21792)

- None stated. Its "limitation" sentences describe plain SD under high concurrency, which the method addresses.

### ReSpec (2510.26475)

- None stated.

### TLT (2511.16665)

- **§7 Discussion, "More Application Scenarios"**: "(1) Uniformly long responses … (2) Multi-turn rollouts with tool-calling RL … (3) Online serving and edge deployment … Extending our approach to these settings is an exciting direction for future work."
  - FW. Use the adaptive drafter beyond long-tail RL: all-long rollouts, tool-calling RL, and serving.
- **§7, "Can We Break RL Synchronization?"**: "Even under such settings, the heavy-tail rollout problem remains, and our speculative decoding approach can be combined with limited asynchronous RL to further accelerate training without introducing additional loss or policy staleness."
  - FW (stated as possible, untested). Pairing with partly asynchronous RL is not done; full asynchrony "risks altering the underlying RL algorithm".

### NeMo RL SD (2604.26779)

- None stated. §3.1 says the findings "carry over directly to the native MTP path", but this is a claim, and the MTP path is not evaluated.

### Bebop (2606.12370)

- **§9 Conclusion, "Limitations."**: "Our theoretical analysis of the entropy-acceptance relationship relies on modeling assumptions (uniform vs. probability-proportional mismatch) that are heuristically motivated by gradient structures rather than formally proven; tightening these assumptions remains an open question."
  - LIM. The entropy–acceptance theory rests on unproven assumptions.
- **§9, "Limitations."**: "when RL exploration drives the policy entropy significantly beyond this range, the draft head encounters out-of-distribution target distributions for which the mismatch ratio δ is no longer bounded … In such cases, MTP co-training with TV loss during RL is recommended to extend the draft head's effective coverage to the new entropy regime."
  - LIM + FW. "No online updates needed" only holds while policy entropy stays within the SFT range. Outside it, they recommend online TV co-training.

### SPARK (2608.04962)

- **Limitations**: "Other RL domains, such as code generation, agentic tasks or open-ended dialogue, may show different patterns of draft misses and remain to be evaluated."
  - LIM. The evaluation covers math only.
- **Limitations**: "other drafters, such as Medusa-style heads, separate small models or retrieval-based methods, could also be combined with SPARK but are not tested here."
  - LIM. Tested only with EAGLE-3-style and DFlash-style drafters.
- **Limitations**: "Larger models, other model families and other group-based RL algorithms are left to future work."
  - FW. Scale (at most 14B), model families and RL algorithms beyond GRPO are untested.

### Intern-S2-Preview (2608.13505)

- None stated for the draft component (§4.3.3). The report's only future-work line is about the model as a whole: "Intern-S2-Preview remains a preview system; future work should improve reliability over longer scientific workflows, expand domain-specific memories and task environments, strengthen verifiers, and deepen integration with specialized scientific tools." (§6)

### Online Draft Co-Training (2609.07108)

- **§5 Conclusion**: "Future work includes tailoring speculative decoding to sparse MoE and linear-attention models, where its current benefits are limited."
  - FW + LIM. Co-trained drafts help less on MoE and linear-attention targets.

### GrowMTP (2609.16648)

- **App. J Limitations, "Run length and compute allocation."**: "Net savings depend on the run length and the rollout share of total compute."
  - LIM. A head grown from scratch pays off only in long RL runs.
- **App. J, "Distribution specialization."**: "The grown head is tailored to the rollout distribution of the current RL run. … Its reuse across unrelated tasks therefore requires separate evaluation, while broad deployment remains a distinct setting from the acceleration studied within a single ongoing RL run."
  - LIM. The head specializes: a math head drops to τ 1.45 on code (App. D.3), so it is not a general-purpose draft.
- **App. J, "Evaluation scope."**: "Our measurements cover 4B–7B models on mathematical and code reasoning with a single node of eight GPUs. Larger models, multi-node systems, and asynchronous RL may have different compute and communication costs, so their speedups require direct measurement."
  - LIM. Small models, one node, synchronous RL only.
- **App. J**: "The projections in Appendix D.2 illustrate scaling under assumptions, rather than measured performance."
  - LIM. The 2.17× scaling figures are extrapolations.

### MTP-RL (ACL Findings 2026)

- **Conclusion**: "our future work will explore integrating this approach with various sparse attention mechanisms to push the limits of rollout acceleration in RL."
  - FW. Combine MTP-RL with sparse attention.
- **Limitations**: "While we adopt a lightweight approach to train the MTP module from scratch, it nonetheless introduces non-negligible engineering complexity and computational overhead."
  - LIM. Training MTP from scratch adds engineering work and compute.
- **Limitations**: "although our experiments are conducted with a batch size of 256, the achievable speedup still differs from that observed under smaller batch sizes (e.g., batch size = 1), where SD yields substantially higher acceleration. Consequently, it remains an important problem to realize comparable speedups in large-batch settings."
  - LIM + FW. Speedups shrink at RL's large batch sizes.

## Grey sources

### ATLAS (Together blog)

- None stated. The blog's "limitations" are those of static speculators, which ATLAS is built to address.

### MiniMax Forge (blog)

- None stated. The page gives one sentence on MTP.

### slime / miles "Online SFT for the Draft Model" tutorial

- **"Implementation Results", 3. Training time**: "Because we additionally train the MTP layer, training time increases slightly. However, the time saved on faster rollouts more than offsets this overhead, leading to a clear net speedup."
  - LIM (minor). Online MTP training adds training time.

### veRL MTP docs

- **§4 Performance Notes**: "Enabling MTP improves the rollout acceptance rate by around 14%. However, on H20 GPUs, overall throughput does not increase and even decreases slightly." and "After enabling MTP speculative decoding, the Rollout throughput decreases by approximately 50%."
  - LIM. On H20, MTP rollout lowers throughput (mimo-7B on SGLang). The docs recommend leaving it off: "Do not enable MTP acceleration during the inference phase for now".
- **§4**: "Future planning: Further optimization of the speculative logic in the Rollout phase will be conducted to improve throughput performance."
  - FW. Speculation in rollout still needs work to pay off.

### NeMo RL Eagle3 docs

- **Online Draft Training, Note**: "Online draft training currently requires the Megatron backend and does not support sequence packing yet."
  - LIM. Online draft training runs only on the Megatron backend and without sequence packing.

---

## Synthesis

"Done later" counts only in-scope papers dated after the one that names the item (arXiv month as date), using `edges.csv`, `edges-fwd.csv`, `architectures.csv` and the notes. "Ours" refers to `paper/PROBLEM.md` and `experiments/online-set/README.md`.

### 1. Multi-draft or ensemble online training

- **Named by**:
  - OSD: number and size of drafts, routing, classifier (§4.3, §5.3).
  - TIDE: pool of domain checkpoints and multi-draft management (§VI-B, §VI-C, §VII).
  - OnlineSPEC: bandit selection over a draft pool (C.2), optimism plus ensemble (C.3).
- **Done later?** No. No later in-scope paper keeps a pool of online drafts, routes among them, or picks one with a bandit.
  - Ens-EAGLE (2603) is the only online ensemble, and it serves the Hedge-weighted parameter average.
  - ATLAS (Oct 2025) pairs one static and one adaptive speculator; its design is not disclosed.
  - The multi-draft selectors (TAPS, MetaSD, …) select among fixed offline drafts and are out of scope.
- **Overlap with us: direct.** This is our project.
  - Our results bear on these proposals: Hedge collapses to one head, the set beats its own head by only 0.2–0.4 pts, merging costs nothing, and `routed` doesn't help (one seed).
  - TIDE's specific case, a domain that comes back, is untested. Our switch stream goes GSM8K → Spider and never returns.

### 2. Forgetting or continual learning

- **Named by**:
  - TIDE: forgetting over repeated transitions is "an open question" (§VI-C).
  - OmniDraft: a single pass over the stream may be unstable (§4.4).
  - OSD: replay retention and eviction (§4.2.1).
  - GrowMTP: distribution specialization (App. J, D.3).
- **Done later?** No. No in-scope paper measures forgetting across repeated domain switches.
  - GrowMTP measures how a frozen head does across domains, which is specialization, not forgetting over time.
  - "Churn" (positions an update breaks) appears in none of the 20 papers or the grey sources.
- **Overlap with us: high.** We measure forgetting (GSM8K probe after the switch) and churn (negative flips per update).
  - Both are small, and the set and a single head show the same amounts.
  - We cover one transition; TIDE's open question is about several.

### 3. RL integration

- **Named by**:
  - OnlineSPEC: the framework "naturally suited" to RL, untested (C.4).
  - TLT: tool-calling RL, serving, and partly asynchronous RL (§7).
  - Bebop: online TV co-training once entropy leaves the SFT range (§9).
  - SPARK: other RL domains, algorithms and scales.
  - MTP-RL: large-batch speedups.
- **Done later?**
  - Online drafts during RL in general: yes, by many later papers (NeMo, Co-Training, GrowMTP, SPARK). None of them uses OnlineSPEC's online-learning framework or an ensemble.
  - Bebop's recommendation: largely done by GrowMTP (2609), which trains the head online during RL with a TV-based acceptance loss and uses Bebop as a baseline. It ties an offline-trained head (τ 2.92 vs 2.91).
  - TLT's asynchronous RL: partly. NeMo says SD "composes with asynchronous execution", and Bebop reports 1.8× in async RL, but both keep the draft frozen in their main runs.
  - Tool-calling RL and large-batch speedups: open.
- **Overlap with us: low.** Our streams are serving-time replay, not RL.

### 4. Theory

- **Named by**: OnlineSPEC (convexity assumption, §3.1) and Bebop (heuristic entropy–acceptance assumptions, §9).
- **Done later?** No.
- **Overlap with us: medium.** Hedge's guarantee in OnlineSPEC's Corollary 3 is the justification for the heads we see collapse.
  - Even with convexity, Hedge only tracks the best single head, so collapsing to one head doesn't contradict the theory.
  - Our tension with it is empirical: upstream, the head Hedge served was the best head in only 42 of 99 rounds.

### 5. Systems or cost

- **Named by**:
  - TTS: fused update kernel, adaptive stride.
  - Aurora: hybrid models; slower at batch 32.
  - Co-Training: MoE and linear-attention targets.
  - AdaFlash: Gated DeltaNet overhead; OpenPangu port.
  - EvoSpec: CPU retrieval.
  - OmniDraft: cache eviction, special tokens.
  - MTP-RL: overhead, large batch.
  - GrowMTP: amortization.
  - TIDE: adaptation latency.
  - veRL: throughput loss on H20.
  - slime: added training time.
  - NeMo docs: Megatron only, no sequence packing.
- **Done later?**
  - Hybrid and linear-attention targets: no. Aurora (2602) names it; AdaFlash (2607) and Co-Training (2609) still report overhead or limited gains there.
  - OmniDraft's explicit adaptive-length head: done in a different setting. AdaFlash (2607) adds a length head for DFlash, not cross-vocabulary.
  - Fused kernels, adaptive stride and large-batch speedups: open.
- **Overlap with us: low.** The one link is that an ensemble multiplies training cost. Our equal-compute `single3x` arm addresses that.

### 6. Loss design and training signal

- **Named by**:
  - OSD: best distance and sampling combination (§5.1).
  - TIDE: signals tied to EAGLE-3 (§VI-A).
  - Bebop: TV loss for co-training (§9).
  - OnlineSPEC: optimism plus ensemble as an update rule (C.3).
- **Done later?** Partly, piecemeal, with no consensus.
  - 2503.07807: FKL vs RKL, and offline beats online.
  - DVI: KL then RL.
  - Aurora: discarded tokens help only marginally.
  - AdaFlash: CE plus clipped RKL adds about 0.2 τ over FKL.
  - Bebop: TV beats CE/KL.
  - GrowMTP: acceptance loss.
  - TIDE's call for architectures beyond EAGLE-3 is still open.
- **Overlap with us: medium.**
  - No in-scope paper trains a neural draft as a complement to a lookup drafter, or for set coverage. TLT has an n-gram fallback and OmniDraft an n-gram cache, but both train the neural draft on all tokens.
  - The closest is SPARK, which corrects the draft at the positions it misses during verification, within one prompt group. It does not train against another drafter.

### 7. Non-stationarity or shift

- **Named by**:
  - TIDE: abrupt shifts outrun the adaptation cycle (§VI-B).
  - OnlineSPEC: the ensemble is meant to "hedge against abrupt distribution shifts" (C.3).
  - Bebop: entropy moving beyond the SFT range.
  - OmniDraft: instability on new data.
  - GrowMTP: specialization.
- **Done later?** Partly.
  - TTS (2605) adapts within a request, every speculation round, which addresses TIDE's latency problem. It resets between requests, so nothing carries over.
  - No in-scope paper tests an online ensemble on interleaved or abrupt shifts, except OnlineSPEC itself.
- **Overlap with us: high.** Our switch and mixed streams test this directly. OnlineSPEC's answer to shift (heads at geometric learning rates with Hedge) is what we find collapsing: slowly with fixed code, by round 2 with the released code.

### 8. Evaluation scope

- **Named by**:
  - OnlineSPEC: from-scratch drafts, not public checkpoints (App. E).
  - TIDE: EAGLE-3 only.
  - EvoSpec: two families, English only.
  - SPARK: math only, at most 14B.
  - GrowMTP: 4–7B, one node, synchronous RL.
  - DVI: one GPU type.
- **Done later?** Partly.
  - OnlineSPEC's from-scratch caveat: later papers start from released checkpoints (TTS, AdaFlash, Co-Training), but none of them with an ensemble.
  - Scale, multi-node and non-math RL: still open.
- **Overlap with us: high on OnlineSPEC App. E.**
  - Our mixed-stream arms start from the released `yuhuili/EAGLE-Vicuna-7B-v1.3` head, which tests Ens-EAGLE-style training from a public checkpoint.
  - Our switch stream starts from our own warm-up.
  - Our own caveats are the same kind: one seed, replay rather than live tree decoding, Vicuna-7B only.

### Gaps nobody names

No paper or grey source names churn, coverage of a set of drafts, or how heads in an ensemble interact (collapse, homogenization) as a limitation or a next step. The nearest are TIDE's forgetting question and the draft pools proposed by OSD, TIDE and OnlineSPEC C.2. Our claims don't overlap any stated future work beyond those three.
