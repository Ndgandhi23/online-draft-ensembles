# Grey-source mentions in B3 papers (TLT, TTS, NeMo RL SD, OCC, Bebop)

Body-text mentions only; reference-list entries are given only to identify the source. "None" means there is no body-text mention in that paper.

## MTP-RL (ACL Findings 2026)
- None of the five papers mention it (no "ACL"/"Findings" hits in body or references).

## MiniMax Forge
- Bebop, §1: "To tackle the entropy bound challenge and ensure the speedup of MTP, recent works (Chen et al., 2026b; Li et al., 2025; MiniMax, 2026b) have proposed online MTP training during RL to mitigate this degradation, yet this approach introduces significant memory and latency overhead and yields limited improvements in many RL tasks."
- Bebop, §2.3: "The asynchronous RL or partial rollout frameworks are commonly adopted to mitigate the bubble overhead caused by long-tail trajectories during rollout (Fu et al., 2025; Wang et al., 2025; THUDM, 2025; Qin et al., 2025; MiniMax, 2026b)."
- Bebop, §2.4: "Recent work (MiniMax, 2026b; Chen et al., 2026b; Li et al., 2025) primarily attributes this degradation to distribution mismatch."
- Bebop, §8: "recent MTP methods instead update draft heads online to address draft–target mismatch (Chen et al., 2026b; Iso et al., 2026; MiniMax, 2026b; Li et al., 2025)."
- Reference: MiniMax [2026b], "Forge: Scalable agent rl framework and algorithm", MiniMax News, https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm.
- NeMo RL SD (§5) cites MiniMax-M1 and MiniMax-M2 (not Forge) only as "Frontier model reports show that RL post-training typically combines several of these levers".

## slime "Power Up Speculative Decoding in RL" tutorial
- The two papers attribute it to different authors (cross-check):
  - OCC cites it as "Zhao (2024)": C. Zhao, "Power up speculative decoding in reinforcement learning", https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/rlhf/slime/spec/readme-en.md.
  - Bebop cites it as "Li et al. [2025]": Jiajun Li, Yuzhen Zhou, Mao Cheng, Ruiguo Yang, same URL, dated 2025.
- OCC, §1: "Widely adopted RL frameworks (e.g., veRL Sheng et al. (2025), slime Zhu et al. (2025)) explicitly report the degradation and recommend gradient detachment veRL Team (2026); Zhao (2024)."
- OCC, §2 (Joint MTP-RL Training): "The RL training frameworks, such as veRL ... and slime ..., document that backpropagates MTP gradients to the main model causes severe degradation and recommend gradient detachment as the stable default veRL Team (2026); Zhao (2024)."
- OCC, §4.1 (Training data): "Building upon the experimental frameworks established in previous attempts veRL Team (2026); Zhao (2024), we utilize DAPO-Math-17k". §4.1 (RL algorithms): "We use DAPO ... as the primary RL algorithm, aligning with the previous attempts from veRL ... and slime".
- Bebop §1, §2.4, §8: cited as "Li et al., 2025" among works doing online MTP training during RL that attribute degradation to mismatch (quotes under MiniMax Forge above).

## veRL MTP docs
- OCC cites "veRL Team (2026)", "Multi-token prediction in verl", https://verl.readthedocs.io/en/latest/advance/mtp.html (accessed 2026-02-15). Body text is in §1, §2, and §4.1 (quotes above): the docs "explicitly report the degradation and recommend gradient detachment".
- NeMo RL SD, §5, mentions veRL only as a framework ("Open RL post-training stacks now include NeMo-Aligner, OpenRLHF, veRL, and slime"), citing the veRL GitHub repo, not the MTP docs.
- TLT builds on VeRL (§6.1) but does not mention its MTP docs.

## NeMo RL Eagle3 docs
- None of the five papers mention them. The NeMo RL paper (2604.26779) describes its own EAGLE-3 integration (§2.3, §3.1, §3.3) without citing docs. Bebop cites that paper as "Iso et al., 2026" among online draft-update methods (§8), even though its main experiments keep the draft frozen.

## Together ATLAS
- TTS, §7: "Prior works OSD (Liu et al., 2023) and ATLAS (ang et al., 2025) explore the online adaptation of the speculator. Both fine-tune the draft against a buffer of accumulated sequences across users, relying on the assumption that the request stream decomposes into clear separable domains."
- TTS, App. D: "ATLAS ... pairs a heavyweight static speculator (Together-AI's proprietary Turbo Speculator) with a lightweight adaptive speculator that is updated on production traffic. A confidence-aware controller chooses which to trust at each step. However, the light-weight speculator is still adapted across requests over accumulated sequences."
- TTS, App. D: "ATLAS evaluates within session-bounded contexts such as code-editing sessions, rather than interleaved heterogeneous production traffic." Also: "ATLAS relies on Together-AI's proprietary Turbo speculator."
- TTS, App. D, Table 9 marks ATLAS: adapts within a single generation ✗; no assumption on stream structure ✗; immediately addresses AL degradation ✗; compatible with DFlash/EAGLE-3 ✗; single-speculator deployment ✓; no proprietary dependencies ✗; production-grade serving ✓.
- Reference: "ang et al. (2025)" (first author's name garbled, "J. ang"; co-authors include T. Dao, P. Liang, C. Zhang, B. Athiwaratkun), "ATLAS: adaptive-learning speculator system", Together AI Blog, https://www.together.ai/blog/adaptive-learning-speculator-system-atlas.
- No other B3 paper mentions ATLAS.

## Other related grey/industry mentions seen (for the lead)
- OCC §1/§2: GLM-5 "explicitly detaches MTP during RL"; Nemotron-3 Super "adopts a healing approach where MTP is fine-tuned after RL with the main model frozen"; Composer-2 "employs detached cross-entropy training for MTP".
- Bebop §8: Xiao et al. (2026), the MiMo-V2-Flash tech report, also notes the linear entropy vs MTP-acceptance relationship.
