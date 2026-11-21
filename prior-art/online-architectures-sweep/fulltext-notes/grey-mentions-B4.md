# Together ATLAS: what 2603.12617 (OnlineSPEC) and 2605.09329 (TTS) say

Neither paper runs ATLAS experimentally. Both cite the Together AI blog (https://www.together.ai/blog/adaptive-learning-speculator-system-atlas). OnlineSPEC cites it as "Wang et al., 2025"; TTS's citation renders as "ang et al., 2025" (garbled author key in the HTML).

## 2603.12617 OnlineSPEC

- [App. A.1 Generation-Refinement Framework] "ATLAS (Wang et al., 2025) further adapts to evolving workload distributions by learning from both historical patterns and live traffic, employing a dual-speculator architecture coordinated by a confidence-aware controller."
- [App. A.1] "Although previous advances that explore interactive feedback have achieved notable empirical improvements (Liu et al., 2024b; Wang et al., 2025; Bhansali & Heck, 2025; Wang et al., 2026), they still have several limitations. First, they rely on ad hoc algorithmic designs without principled theoretical foundations ... and ATLAS emphasizes system-level traffic adaptation."
- [§2/§3 area, Fig. 2: 3D visualization of generation-refinement methods along draft level (ensemble), token level (context), and interactive feedback] ATLAS appears as a labeled point; its exact position is not recoverable from the text extraction.
- Not among the experimental contenders (§ Contenders lists vanilla SD, OSD, Hydra, EAGLE, EAGLE-3, Lookahead Reasoning and OSD combinations).

## 2605.09329 TTS (Test-Time Speculation)

- [§7 Related Works] "Prior works OSD (Liu et al., 2023) and ATLAS (ang et al., 2025) explore the online adaptation of the speculator. Both fine-tune the draft against a buffer of accumulated sequences across users, relying on the assumption that the request stream decomposes into clear separable domains. ... Fundamentally, neither method immediately addresses the degradation of acceptance length in long generations, typical of production workloads."
- [App. D Related Work] "ATLAS (ang et al., 2025) extends this paradigm to a production serving system. Rather than routing between domain-specialized speculators, ATLAS pairs a heavyweight static speculator (Together-AI's proprietary Turbo Speculator) with a lightweight adaptive speculator that is updated on production traffic. A confidence-aware controller chooses which to trust at each step. However, the light-weight speculator is still adapted across requests over accumulated sequences. ... both these methods are positioned for cross-request, cross-user adaptation, accumulating learning over long periods."
- [App. D] "ATLAS evaluates within session-bounded contexts such as code-editing sessions, rather than interleaved heterogeneous production traffic. ... neither method demonstrate compatibility with public state-of-the-art speculators such as EAGLE-3 or DFlash; OSD relies on an auxiliary draft model, while ATLAS relies on Together-AI's proprietary Turbo speculator."
- [App. D, Table 9 "Comparison of online speculator adaptation methods"] ATLAS column: Adapts within a single generation ✗; No assumption on request stream structure ✗; Immediately addresses acceptance-length degradation ✗; Compatible with DFlash/EAGLE-3 ✗; Single-speculator deployment (no specialized routing) ✓; No proprietary dependencies ✗; Production-grade serving integration ✓ (OSD ✗, TTS ✓).

## Takeaway for ATLAS (secondhand only)
Both describe ATLAS as a two-speculator system: a static heavyweight (proprietary Turbo) speculator plus a lightweight speculator updated on live traffic, with a confidence-aware controller choosing between them per step. That makes it an online, two-member draft ensemble (one frozen, one online). Neither paper gives architecture, loss or update cadence beyond "adapted across requests over accumulated sequences".
