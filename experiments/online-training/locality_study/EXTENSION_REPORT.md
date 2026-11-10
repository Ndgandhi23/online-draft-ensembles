# Locality extension, three exploratory seeds

|Seed|Schedule|All8 r8 tau|FFN r8 delta|FFN r16 delta|
|---:|---|---:|---:|---:|
|31|math_code_return|3.505900|+0.005880|+0.008415|
|31|alternating|3.688301|-0.002940|+0.003113|
|47|math_code_return|3.533136|-0.019650|-0.010243|
|47|alternating|3.661572|-0.020490|-0.010055|
|73|math_code_return|3.408962|-0.003136|+0.001252|
|73|alternating|3.523750|+0.000135|-0.000075|

FFN rank8 does not show a stable quality advantage. Rank16 is a near-parameter
matched capacity comparator (+0.28% params), not a pure locality causal test:
rank changes optimization geometry and default LoRA alpha=r retains scale1.

Controlled AB/BA timing on fresh states found FFN/all8 median wall ratio .91937
(about8.1% lower), below the10% target. Sequential arm timings vary and are
not used to replace the controlled result. This is training time, not serving.

Important reproducibility limit: seeds and manifests were fixed, noise disabled,
and models evaluated without dropout, but strict deterministicCUDA algorithms
and CUBLAS_WORKSPACE_CONFIG were NOT enabled for these studies. Do not label
them fully deterministic. No silent rerun or stronger uncertainty claim is made.

All arms have identical positive start arrays and240updates on equal real
contexts per schedule/seed. Source/meta/prompt hashes and final LoRA/Adam states
are saved. These are repeated development observations over overlapping cached
schedules, not sealed confirmation. Paired block-bootstrap analysis is separate.

Independent paired block-bootstrap (block10, hierarchical resampling over only
three exploratory seeds; block5/20 sensitivity similar):

|Group|Schedule|Mean delta|95% exploratory interval|
|---|---|---:|---|
|ffn|math_code_return|-0.005635|[-0.022967, +0.011694]|
|ffn_matched|math_code_return|-0.000192|[-0.013735, +0.013701]|
|ffn|alternating|-0.007765|[-0.023814, +0.008028]|
|ffn_matched|alternating|-0.002339|[-0.016231, +0.012556]|

Intervals cover zero; no improvement is established. No equivalence/noninferiority
margin was prespecified, so these intervals also do not establish equal quality.
The parent decision is to close FFN scaling and retain only the controlled
~8% training-time observation as a conditional fact, not a general winner.
