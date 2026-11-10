# Locality stage 1 results

Single seed31,60requests/schedule,up to16cached exact chain starts per request.
Persistent Adam, horizon3, same current contexts and120updates per adapted arm.

|Group|LR|Blocked tau|Alternating tau|Params|
|---|---:|---:|---:|---:|
|frozen|0|3.489468|3.716551|0|
|all8|0.0001|3.504051|3.709259|722944|
|fc|0.0001|3.501968|3.698843|98304|
|ffn|0.0001|3.512384|3.726968|362496|
|attention|0.0001|3.512384|3.741551|262144|
|all8|0.0003|3.512384|3.714468|722944|
|fc|0.0003|3.506134|3.682176|98304|
|ffn|0.0003|3.483218|3.689468|362496|
|attention|0.0003|3.504051|3.717593|262144|

No group reaches the .03tau improvement gate versus all8 in both schedules.
FFN rank8 at lr1e-4 is +.008333 blocked and +.017708 alternating with lower
sequential-order warm median update times; parent approved paired timing then
a three-seed120request extension with FFN rank16 parameter-matched comparator.
This is exploratory development, not sealed confirmation or live throughput.
Two schedules share prompt records. Per-request starts/accepted prefixes and
final adapters/optimizer states are retained in pilot_s31/.
No parameter-matching claim applies to stage1 rank8 subset comparisons.
