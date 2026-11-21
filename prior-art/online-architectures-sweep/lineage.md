# Citation graph of online draft-training papers (round 2, backward)

Built 2026-10-25 from reference lists and related-work sections in arXiv HTML full text. 20 papers read. Edges are in `edges.csv` and candidates in `candidates-refs.csv`. Backward hops only: a paper with no incoming edge here may still be cited by papers outside this set. The forward agents cover that.

## Hubs (incoming edges from the papers read)

| Paper | Cited by | How |
|---|---|---|
| OSD 2310.07177 | 12 | baseline for OnlineSPEC, EvoSpec and TLT; critiqued by Aurora ("effectively open-loop") and TTS; related work for the rest |
| ReSpec 2510.26475 | 6 | the anchor for RL-rollout papers |
| FastGRPO 2509.21792 | 4 | RL-rollout papers; DAS critiques its memory cost |
| NeMo RL SD 2604.26779 | 3 | baseline for EfficientRollout |
| slime SD-in-RL tutorial (not on arXiv) | 3 | MTP / RL papers |

## Lineages

1. **Serving lineage, rooted at OSD.** OmniDraft, DVI, OnlineSPEC, Aurora, TIDE, EvoSpec, TTS and Draft-OPD all cite OSD. Apart from that, they rarely cite each other:
   - OnlineSPEC cites DVI, Aurora and ATLAS.
   - Aurora cites OnlineSPEC.
   - TIDE cites OmniDraft, OnlineSPEC and TTS.
2. **RL-rollout lineage, two roots.**
   - ReSpec cites OSD.
   - FastGRPO cites nothing in scope. It does not cite OSD.
   - TLT cites only OSD.
   - The later RL papers (Co-Training, NeMo RL, Bebop, EfficientRollout, SpecActor) cite ReSpec and/or FastGRPO. Only SpecActor and EfficientRollout cite TLT.
3. **MTP-in-RL sub-lineage.** MTP-RL, OCC and Bebop, plus grey literature (veRL MTP docs, the slime tutorial, MiniMax Forge). OCC cites no paper in scope. Bebop cites ReSpec, NeMo RL and Draft-OPD, but not OCC or MTP-RL. Co-Training is the only paper that cites all three MTP works.
4. **Bridges.**
   - OnlineSPEC is the only serving paper that cites RL work (ReSpec, in App. C.4).
   - Aurora frames serving as asynchronous RL and cites DAS.
   - No RL-side paper cites any serving paper except OSD.

## Architecture lineage (from full text, see `seed-notes.md`)

- **EAGLE family dominates after 2025:**
  - EAGLE-3: ReSpec, Aurora, TIDE, NeMo RL, Co-Training, TTS, Draft-OPD.
  - EAGLE: FastGRPO, TLT.
  - EAGLE-2: EvoSpec.
  - EAGLE, EAGLE-3 and Hydra: OnlineSPEC.
  - HASS: RCSD.
- **Separate small LM:** only OSD and OmniDraft.
- **Self-speculative with LoRA:** DVI.
- **MTP heads:** OCC, Bebop, MTP-RL.
- **Block-parallel drafts** (DFlash, DSpark) appear in 2026: Co-Training, TTS, Draft-OPD.
- **Online ensemble:** OnlineSPEC's Ens-EAGLE is still the only online-trained draft ensemble found. Its nearest relatives:
  - OSD's per-domain drafts with a router.
  - ATLAS's static + adaptive dual speculator (blog only).
  - TTS argues against multi-draft routing (App. D).

## Isolated or near-isolated

- **RCSD 2610.29527** has no edges in either direction. It cites no online-drafting paper, not even OSD. The full text shows offline DPO/GRPO training despite the title.
- **FastGRPO** cites nothing in scope. **OCC** cites only grey docs.
- **No incoming edges from the set:** Co-Training 2609.07108, TIDE 2602.05145, SpecActor 2511.16193, EvoSpec 2605.27390, RCSD. The EvoSpec and RCSD arXiv IDs came from the cached `../online-problems-check/raw/s2.json`. No reference list contains them.
- **Co-Training** cites the RL and MTP papers but no serving paper, not even OSD.

## Unaware of each other despite overlapping methods

- **Separate KL terms for accepted and rejected tokens:**
  - Aurora: forward KL on accepted tokens plus "Discard Sampling" KL on rejected branches.
  - Draft-OPD: forward KL on accepted, reverse KL on rejected.
  - DVI: accepted plus first-reject positions.
  - RCSD: accepted/rejected preference pairs.

  None of these four cites another.
- **Aurora and TIDE:** both Feb 2026, both EAGLE-3 in SGLang with a separate asynchronous training server and hot-swapped weights. Neither cites the other.
- **Online LoRA on the draft:** EvoSpec and DVI. EvoSpec cites only OSD.
- **On-policy distillation of the draft:** Draft-OPD, OmniDraft (on-policy, GKD-style) and TTS. Draft-OPD cites none of the others.
- **RL rollouts:** TLT, ReSpec and FastGRPO all train an EAGLE-family draft during RL, at nearly the same time. None cites another.
- **Counter-evidence nobody in the serving lineage cites:**
  - Bebop: "updating the MTP heads during RL is unnecessary" (§5.2).
  - NeMo RL: online updates give "limited additional gains when the draft is already well initialized" (§3.3).
  - Aurora's own finding that rejected-token training adds "only incremental" gains (§5.1).

## Saturation

- **Hop 1** (from the 14 seeds) added TLT, TTS, NeMo RL, OCC, Bebop, MTP-RL and ATLAS. FastGRPO's ID came from DAS.
- **Hop 2** (reading FastGRPO, TLT, TTS, OCC, Bebop, NeMo RL, EfficientRollout, EvoSpec and RCSD) added only grey literature: MiniMax Forge, veRL docs, the slime tutorial. None of these can be followed further.
- No arXiv paper in scope remained unread, so the backward snowball stopped there.
