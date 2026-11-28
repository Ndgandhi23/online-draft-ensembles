# Update-dose curve, stage 1

Seed0,60requests per schedule,exact cached depth6 greedy chain at up to32starts.
StrictCUDA flags and duplicatedbaseline exact trace/adapterhash check passed.
All arms use the same current contexts and persistent Adam, B1,horizon3.

|Schedule|LR|Updates/request|Mean prequential tau|Training+cached prep seconds|
|---|---:|---:|---:|---:|
|math_code_return|0|0|3.545167|0.000|
|math_code_return|0.0001|1|3.554762|3.586|
|math_code_return|0.0001|2|3.585714|7.112|
|math_code_return|0.0001|4|3.599107|12.842|
|math_code_return|0.0003|1|3.609509|3.288|
|math_code_return|0.0003|2|3.615991|7.189|
|math_code_return|0.0003|4|3.537824|12.700|
|math_sql_return|0|0|3.441521|0.000|
|math_sql_return|0.0001|1|3.487472|3.967|
|math_sql_return|0.0001|2|3.510460|7.054|
|math_sql_return|0.0001|4|3.535882|13.229|
|math_sql_return|0.0003|1|3.523004|3.567|
|math_sql_return|0.0003|2|3.555335|6.930|
|math_sql_return|0.0003|4|3.491811|12.547|

At lr3e-4,two updates achieve the highest mean on both schedules; four
updates regress versus two. On math/code,four high-rate updates fall below
frozen despite paying the largest update cost. One high-rate update exceeds
four low-rate updates on math/code at about one quarter of measured training
time. SQL retains a larger two-update gain; a universal one-update conclusion
is not supported by this one-seed screen. Learning rate and dose interact,
so these observations motivate a response curve, not a causal admission rule.

Timers include cached teacher-anchor/token batch preparation and H2D transfer
plus fresh unroll,teacher LM projection/soft targets,backward,clip and Adam.
Live teacher feature inference is absent. The model projects LM logits for all
sequence positions in this implementation. Do not compare these times or tau
to other runners with different projections/start selection. No serving-speed
or payback claim follows. Costs include the final request updates, whose
benefit can only appear after the measured stream (or in final dev diagnostics).

Validation: positive identical starts, exact prefix-count tau reconstruction,
0/60/120/240steps as prescribed, and exact first20math-request scores/losses/
gradnorms across the two independently initialized schedule runs. Prompt/source/
metadata hashes,per-request arrays,final LoRA/Adam states and strict flags are
retained. This is repeated exploratory development with shared math prompts,
not sealed confirmation. No equivalence or best-head claim is established.
