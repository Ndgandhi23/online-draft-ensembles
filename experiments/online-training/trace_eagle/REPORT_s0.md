# Verified target-feature collector feasibility

Pinned official EAGLE1 commit4a9cf3a1f6cd4a294e6d30a4e7c77cba246d7ca5,
T1k12 draft, float32 target split over physical GPUs1/4. Two synthetic prompts,
32useful response tokens each. No online weight update in this test.

Both full raw decoder outputs exactly match unchanged official eagenerate
(33/35emitted response tokens before useful capping). All normalized teacher
features match a separate full target-forward reference at rtol/atol2e-4;
maximum absolute differences1.3441e-4 and7.6294e-5. Greedy LM labels match all
64actual useful response tokens exactly. Each prompt naturally includes one
cycle with zero accepted draft extensions; the verified root still contributes
one correct target feature. Actual raw cap overshoot is sliced jointly across
IDs/features/provenance. EOS slicing is unit-tested, not observed in this pilot.

Collector retains prefill normalized target features plus exactly the accepted
prefix of target tree-verification outputs. Pending correction is NOT emitted
or assigned an invented feature. Its tensor belongs to raw_position=raw_length,
even on a useful-prefix view. Cycle records retain raw overshoot metadata; the
useful view slices IDs,features,availability and per-position provenance jointly.
All returned raw positions are available,including requiredh throughL-2.

Usage:
```
collect = build_collector(pinned_upstream)
trace = collect(server, prompt_ids, max_new_tokens=limit-1)
useful = trace.useful_prefix(prompt_length, limit, server.tokenizer.eos_token_id)
batch = useful.training_batch(prompt_length)
```
Training clones outside inference_mode; maskj in[P-2,L-2) aligns targeth[j+1]
with actual tokenx[j+2]. Missing required features raise, rather than silently
training on incomplete/unverified states. The upstream files/helpers and prior
runners are untouched. capture_only.diff shows capture/return insertions in a
private copied loop; source hashes are enforced.

Measured collector host scopes were15.3/3.0ms and training materialization.34/.20ms.
Official/traced decode wall times were.827/.841s and.753/.756s. These are single
ordered pairs,not a speed comparison. Capture scopes are included in traced
walltime and must not be charged twice; event durations can include host gaps.
The extra full teacher forward (76.7/74.8ms) is validation ONLY and supplies no
collector/training features. No free-overhead,serving-speed or novel-method claim.
Four tests pass: prefix/root gathering,cap/EOS alignment,invalid-path rejection,
and capture-only source transformation. Raw trace tensors/provenance and timings
are saved under pilot_s0/.
