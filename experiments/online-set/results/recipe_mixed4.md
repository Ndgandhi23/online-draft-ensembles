# Recipe on the 4-domain mixed stream (official ShareGPT head)

Probe top-3 per domain, mean over rounds 0–9 and 75–99. `labeled_mixed4` row = its all-rows head (old recipe: lr 3e-5, 5 epochs/round). Made with `code/recipe_eval.py`.

| run | gsm8k 0–9 | gsm8k 75–99 | spider 0–9 | spider 75–99 | cnndm 0–9 | cnndm 75–99 | wmt 0–9 | wmt 75–99 |
|---|---|---|---|---|---|---|---|---|
| no training | 0.942 | 0.942 | 0.917 | 0.917 | 0.889 | 0.889 | 0.858 | 0.858 |
| labeled_mixed4 (100 rounds) | 0.913 | 0.936 | 0.865 | 0.908 | 0.848 | 0.864 | 0.816 | 0.809 |
| single_lr3e-5_e1_mixed4 (100 rounds) | 0.899 | 0.919 | 0.834 | 0.910 | 0.856 | 0.861 | 0.829 | 0.813 |
| single_lr1e-5_e1_mixed4 (100 rounds) | 0.935 | 0.944 | 0.904 | 0.938 | 0.887 | 0.893 | 0.859 | 0.856 |
| single_lr3e-6_e1_mixed4 (100 rounds) | 0.942 | 0.950 | 0.924 | 0.949 | 0.892 | 0.900 | 0.863 | 0.869 |
| single_lr1e-6_e1_mixed4 (100 rounds) | 0.943 | 0.949 | 0.927 | 0.947 | 0.892 | 0.900 | 0.863 | 0.869 |
