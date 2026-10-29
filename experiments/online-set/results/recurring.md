## single_lr3e-6_e1_recurring (100 rounds)

| after round | block | gsm8k current | gsm8k pool | spider current | spider pool | cnndm current | cnndm pool | wmt current | wmt pool |
|---|---|---|---|---|---|---|---|---|---|
| init | – | 0.942 | 0.942 | 0.917 | 0.917 | 0.889 | 0.889 | 0.858 | 0.858 |
| 19 | gsm8k | 0.950 | 0.950 | 0.914 | 0.920 | 0.890 | 0.891 | 0.859 | 0.861 |
| 39 | spider | 0.948 | 0.951 | 0.946 | 0.951 | 0.889 | 0.891 | 0.862 | 0.863 |
| 59 | cnndm | 0.950 | 0.951 | 0.947 | 0.951 | 0.901 | 0.901 | 0.861 | 0.864 |
| 79 | wmt | 0.948 | 0.951 | 0.946 | 0.951 | 0.895 | 0.901 | 0.868 | 0.874 |
| 99 | gsm8k | 0.953 | 0.954 | 0.949 | 0.951 | 0.897 | 0.901 | 0.872 | 0.874 |

GSM8K return (rounds 80–99, mean): current 0.951, pool 0.952, gap +0.001; first round back (80): current 0.949, pool 0.951
Mean pool − current over all rounds: gsm8k +0.001, spider +0.004, cnndm +0.002, wmt +0.002

## single_lr1e-5_e1_recurring (100 rounds)

| after round | block | gsm8k current | gsm8k pool | spider current | spider pool | cnndm current | cnndm pool | wmt current | wmt pool |
|---|---|---|---|---|---|---|---|---|---|
| init | – | 0.942 | 0.942 | 0.917 | 0.917 | 0.889 | 0.889 | 0.858 | 0.858 |
| 19 | gsm8k | 0.944 | 0.948 | 0.908 | 0.918 | 0.884 | 0.889 | 0.849 | 0.859 |
| 39 | spider | 0.940 | 0.948 | 0.930 | 0.939 | 0.880 | 0.889 | 0.850 | 0.859 |
| 59 | cnndm | 0.943 | 0.948 | 0.935 | 0.939 | 0.899 | 0.899 | 0.850 | 0.859 |
| 79 | wmt | 0.940 | 0.948 | 0.936 | 0.939 | 0.886 | 0.899 | 0.858 | 0.860 |
| 99 | gsm8k | 0.949 | 0.950 | 0.940 | 0.943 | 0.892 | 0.899 | 0.862 | 0.863 |

GSM8K return (rounds 80–99, mean): current 0.947, pool 0.949, gap +0.002; first round back (80): current 0.947, pool 0.948
Mean pool − current over all rounds: gsm8k +0.004, spider +0.004, cnndm +0.005, wmt +0.006

## single_v2_recurring (100 rounds)

| after round | block | gsm8k current | gsm8k pool | spider current | spider pool | cnndm current | cnndm pool | wmt current | wmt pool |
|---|---|---|---|---|---|---|---|---|---|
| init | – | 0.942 | 0.942 | 0.917 | 0.917 | 0.889 | 0.889 | 0.858 | 0.858 |
| 19 | gsm8k | 0.944 | 0.944 | 0.864 | 0.917 | 0.843 | 0.889 | 0.811 | 0.858 |
| 39 | spider | 0.915 | 0.944 | 0.912 | 0.923 | 0.772 | 0.889 | 0.687 | 0.858 |
| 59 | cnndm | 0.932 | 0.944 | 0.910 | 0.927 | 0.874 | 0.889 | 0.798 | 0.858 |
| 79 | wmt | 0.910 | 0.944 | 0.875 | 0.927 | 0.821 | 0.889 | 0.774 | 0.858 |
| 99 | gsm8k | 0.947 | 0.949 | 0.892 | 0.927 | 0.848 | 0.889 | 0.814 | 0.858 |

GSM8K return (rounds 80–99, mean): current 0.943, pool 0.946, gap +0.003; first round back (80): current 0.936, pool 0.944
Mean pool − current over all rounds: gsm8k +0.011, spider +0.028, cnndm +0.047, wmt +0.067

