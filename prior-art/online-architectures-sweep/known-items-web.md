# Known-item check: web search leg

47 web searches (cap 50), plus one survey hop (2609.25463, Table 7, read in full text). Topic order: T4, T1, T2, T3.

| Topic | Known item | Re-found? | Query that found it | Note |
|---|---|---|---|---|
| T4 | OnlineSPEC / Ens-EAGLE 2603.12617 | yes | T4 q1 | The exact names "OnlineSPEC Ens-EAGLE" returned nothing (q2). The paper's title words work: "online learning", "verification feedback". Ens-EAGLE appears only in the ICML slides. |
| T4 | OSD multi-draft variant 2310.07177 | yes | T4 q1 | |
| T1 | OSD 2310.07177 | yes | T4 q1, T1 q8 | |
| T1 | Aurora 2602.06932 | yes | T1 q4 | |
| T1 | TIDE 2602.05145 | yes | T1 q8 | |
| T2 | ReSpec 2510.26475 | yes | T1 q15, survey hop | |
| T2 | Online Draft Co-Training 2609.07108 | yes | T2 q3 | |
| T2 | FastGRPO | yes, ID = **2509.21792** | T2 q1 | ICLR 2026 |
| T3 | DVI 2510.05421 | yes | T1 q8 | |
| T3 | Draft-OPD 2605.29343 | yes | T3 q1 | |
| T3 | OmniDraft 2507.02659 | yes | T4 q5 | |
| other | EvoSpec 2605.27390 | yes | T1 q11 | |
| other | DAS 2511.13841 | yes | T2 q7, survey hop | **Scope flag:** the survey describes its drafter as a suffix tree with no training, so it may belong under "exclude". |
| other | RCSD | **no** | T1 q12 | Vocabulary gap: the acronym alone matched nothing. Needs the title or the expansion. |
| other | SpecActor 2511.16193 | not queried | | Out of web budget; the API legs should cover it. |

## Things the paper databases may miss (industry and systems)

- **Together ATLAS** (Oct 2025 blog, NeurIPS 2025 talk; no arXiv paper). A static speculator plus a lightweight adaptive one updated from live traffic, with a controller choosing between them at each step. This is effectively a two-member online ensemble (T4), and it is also used on RL rollouts. The architecture and loss are not disclosed.
- **NVIDIA NeMo RL** has an online Eagle3 draft mode (`policy.draft.enabled`): the draft is trained alongside the policy and both are refit into vLLM. Paper: 2604.26779.
- **slime, miles and vime** (THUDM, RadixArk, vLLM) support online SFT of MTP layers during RL (`--enable-mtp-training`). The 25%+ speedup claim comes from third-party pages, not the official repos.
- **MTP-RL** is in ACL Findings 2026 only; no arXiv ID was found.
- **Vocabulary trap:** "online training" in vLLM speculators and SpecForge means the target's hidden states are generated on the fly during offline training. It is not serving-time adaptation.
- SpecRoll 2608.04962 was renamed **SPARK** in v2.
- Negative evidence: Breaking Entropy Bounds 2606.12370 argues that online MTP updates during RL are unnecessary if the MTP is trained before RL with an e2e TV loss.
