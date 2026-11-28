# Normalized learning-rate budget screen

Seed0,same60requests/32starts as the frozen dose-curve manifest,strictCUDA
determinism and exact duplicatedbaseline checks passed. All arms rerun; fixed
controls reproduce prior scores/loss/gradient-norm traces exactly.

|Schedule|Nominal eta|Steps|Step lr|Tau|Mean output drift KL|LoRA pathL2|
|---|---:|---:|---:|---:|---:|---:|
|math_code_return|0.0003|1|0.0003|3.609509|0.002971|4.478|
|math_code_return|0.0003|2|0.00015|3.600961|0.004429|5.339|
|math_code_return|0.0003|4|7.5e-05|3.590402|0.007959|6.608|
|math_code_return|0.0006|1|0.0006|3.579961|0.017536|8.720|
|math_code_return|0.0006|2|0.0003|3.615991|0.022519|10.305|
|math_code_return|0.0006|4|0.00015|3.600756|0.039328|12.864|
|math_sql_return|0.0003|1|0.0003|3.523004|0.003203|4.596|
|math_sql_return|0.0003|2|0.00015|3.524889|0.004832|5.420|
|math_sql_return|0.0003|4|7.5e-05|3.534691|0.009263|6.673|
|math_sql_return|0.0006|1|0.0006|3.516115|0.017195|8.864|
|math_sql_return|0.0006|2|0.0003|3.555335|0.025381|10.430|
|math_sql_return|0.0006|4|0.00015|3.541260|0.043285|12.946|
|math_code_return|0.0012|4|0.0003|3.537824|0.168434|24.894|
|math_sql_return|0.0012|4|0.0003|3.491811|0.178603|24.908|

Scaling four steps down recovers much of the original bad-four-step quality
but does not beat the best two-step/lr3e-4 arm in either schedule. Equal nominal
rate sums do not equal actual function drift or optimizer trajectory: Adam
moments advance more times per request, while repeated gradients see changing
parameters. LoRA path/displacement norms are fixed-coordinate diagnostics, not
model-invariant measures or physical energy.

The BAD4 control has mean output KL .1684/.1786 versus best-two-step .02252/
 .02538 on math/code and math/SQL. Yet current training teacher-fit KL improves
more in BAD4: current fit alone fails to establish future benefit.

Fixed lag1,57within-segment request pairs: previous-request paired output-drift
difference versus NEXT-request PRE-update tau difference, BAD4 minus best2,
has Pearson/Spearman +.039/+.074 on math/code and -.246/-.291 on math/SQL.
Other matched-eta contrasts are similarly weak/inconsistent. Therefore these
data do not establish a reliable request-level monotone drift rule or justify
a KL-cap controller. Serial history and request difficulty remain confounders.
Rawpairs and all59-lag sensitivity are in lag_associations.json; two analysis
tests verify tied ranks and next-request alignment.

Extra pre/post diagnostics cost roughly3.6–4.6seconds per60requests, separately
from update/preparation time. This observer cost is substantial (about as much
as a one-step arm), so no cost-efficient trust-region implementation is shown.
Source-specific timing includes cachedteacherprep andnotlive teacherfeature
inference; no serving-speed,throughput,payback or confirmation claim follows.

Manifest note: inherited parent lrs field is unused provenance. Actual rates
are resolved by nominal_etas andeta/k and explicitly stored in each arm plus
validation.json. Frozen manifests/sources were not edited after execution.
