# Pinned EAGLE3 training interface audit

Source: Tencent/AngelSlim commit dd0a81aba80298c5b042c2e3fe5398d6cd724459.
The frozen Qwen3-1.7B/EAGLE3 pair passed target-equivalent live decoding.

The official train model is `Eagle3LlamaForCausalLM`: fc maps concatenated three
teacher-layer outputs (6144) to draft width2048; `midlayer` consumes separately
normalized token embedding and draft features; a final RMSNorm and independent
32000-row draft LM head produce token logits. There is no feature regression.
Teacher model, token embedding, draft LM head and final norm stay frozen in the
proposed restricted rank8LoRA baseline, adapting fc/q/k/v/o/gate/up/down only.
This is an adapter baseline, not full-parameter official training.

Default target auxiliary layers are zero-based decoder outputs1/13/24, standard
HuggingFace hidden-state tuple positions2/14/25. The custom inference Qwen3 target
returns those three selected raw states, plus final normalized state if requested;
its tuple must not be indexed as a full29-element HuggingFace tuple. Validate
against full standard tuple semantics before learning.

Official token objective: ignore a position if its full-teacher argmax is outside
the fixed32000-token draft support. Select teacher logits with boolean `t2d`, then
softmax and renormalize within that support. This is conditional distillation;
gathering full-vocabulary probabilities without renormalizing is different.
`d2t` stores target-ID minus draft-ID, not direct IDs; inference adds arange.
The baseline already validated unique offsets and t2d membership.

Training-time testing carries official `cache_hidden` through `encode_layers`,
shifts input tokens/target logits/masks left between depths, and weights summed
soft CE by0.8^depth. Each depth averages over full batch×sequence, including zeros
at masked positions, rather than dividing by active responses. No feature loss
or old EAGLE1 unroll approximation should be substituted.

The shipped online preparation left-shifts tokens and teacher logits once while
leaving its assistant-position mask initially unchanged, and pads terminal logits
with zeros. The approved live guard instead explicitly aligns known response
labels: at depthd, draft positionj predicts actual tokenj+d+2; only
P<=j+d+2<L contributes, multiplied by vocabulary membership. Terminal padding is
always excluded. This difference is documented and must not be called bit-exact
shipped masking. Tests must check every depth and final positions, as well as
renormalization/order of reduced-vocabulary logits.

Before an optimizer step: verify selected teacher layers, live greedy response
labels, exact checkpoint key/shape mapping and inference/train forward parity.
After one step: require finite LoRA gradients, immutable teacher weights/mapping,
merged export parity and next-request target-equivalent generation. Charge extra
teacher forward, optimizer and merged deployment; no larger run is authorized.
