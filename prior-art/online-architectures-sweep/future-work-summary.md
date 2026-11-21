# Future work in online draft training: summary (2026-10-25)

Short version of `future-work.md`, which has every item with its verbatim quote and section. It covers 20 papers and 5 grey sources. These state no future work: FastGRPO, ReSpec, NeMo RL, 2503.07807, ATLAS, Forge.

## By paper

### Serving side

| Paper | Future work and limitations |
|---|---|
| OSD | Replay-buffer retention and eviction; best number and size of per-topic drafts, and routing; best loss and sampling combination |
| OmniDraft | One pass over the stream may be unstable on new data; cache eviction; special tokens and multimodal; an explicit adaptive-length head |
| DVI | Results on other GPU types |
| TIDE | Drafts other than EAGLE-3; shifts faster than the retraining cycle; a pool of domain checkpoints to switch back to; forgetting over repeated switches ("an open question") |
| Aurora | Faster SD for hybrid models; slower than no SD at batch 32 |
| OnlineSPEC | Theory assumes convexity; bandit selection over a draft pool (App. C.2); optimism combined with the ensemble (C.3); RL (C.4); drafts trained from scratch, not public checkpoints (App. E) |
| TTS | Fused update kernel; adaptive update stride |
| EvoSpec | Depends on CPU retrieval; English only, two model families |
| AdaFlash | Gated DeltaNet overhead; port to OpenPangu |

### RL side

| Paper | Future work and limitations |
|---|---|
| TLT | Uniformly long responses; tool-calling RL; serving and edge; asynchronous RL |
| Bebop | Heuristic theory assumptions; co-train the draft once entropy leaves the SFT range |
| SPARK | Other RL domains; other drafters (Medusa, small LMs, retrieval); larger models |
| Co-Training | MoE and linear-attention targets |
| GrowMTP | Savings depend on run length; the head specializes to the current run; 4–7B on one node only |
| MTP-RL | Sparse attention; engineering overhead; smaller gains at large batch |
| slime, veRL, NeMo docs | Training overhead; throughput drop on H20; Megatron only |

## What it adds up to

1. **Pools of online drafts: proposed three times, never built.** OSD (routing and number of drafts), TIDE (checkpoint pool) and OnlineSPEC (bandit selection, C.2) all name it. Ens-EAGLE's parameter average is still the only online ensemble. This is our project, and our results so far are relevant but negative: Hedge collapses to one head, a set adds 0.2–0.4 pts, merging costs nothing, and `routed` doesn't help (one seed).
2. **Forgetting over repeated switches: open.** TIDE calls it "an open question", and nobody has measured it since. We haven't either: our stream goes GSM8K → Spider once and never comes back. A GSM8K → Spider → GSM8K stream would answer it cheaply.
3. **Starting from public checkpoints: OnlineSPEC's own stated limitation.** Its drafts were weak (AvgLen 1.14–1.48). Our mixed-stream arms start from the released `yuhuili/EAGLE-Vicuna-7B-v1.3` head, so they test this directly.
4. **RL integration: the most followed-up theme.** GrowMTP largely does what Bebop proposed, and ties an offline head (τ 2.92 vs 2.91). Not our area.
5. **Systems, loss and scale: mostly engineering.** There is no agreement on which loss to use.

## Gaps nobody names

No paper names churn, set coverage, collapse of ensemble heads, or training a draft to complement a lookup drafter. Those are open but unasked for, so we would have to motivate them ourselves.

## Cheapest next step

The repeated-switch stream (point 2). It answers a question another paper explicitly leaves open, and it reuses the online-set code.
