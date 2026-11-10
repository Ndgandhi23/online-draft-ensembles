# Optimizer persistence study, stage 1

Locked before GPU execution, 2026-11-10. This is an exploratory development study, with no sealed tests or claims of novelty.

Question: does retaining Adam moments across requests cause adaptation problems independently of the current-request data and learning-rate restart? Base is cached T1k12 EAGLE, one rank-8 LoRA, uniform recursive-feature TTT horizon 3. There is no replay or oracle boundary information.

For each stationary math, math/code/math domain-return, and request-alternating math/code stream, score each request with actual greedy six-depth chain tau before any update on that request. Compare a frozen base and a 2x2 factorial of persistent/reset-every-request Adam moments and constant/request-local linear warmup. Rank, adapter initialization, request order, full contexts, two optimizer updates per request, clipping 0.5, Adam betas (0.9,0.95), and no weight decay are matched. Warmup has multipliers 0.5 and 1 for the two updates. Resetting moments does not reset adapter parameters. No arm knows switch boundaries.

Stage 1: seed 0, 30 requests per stream, learning rates 1e-4 and 3e-4, all four active arms at each rate (equal tuning effort). Full contexts capped at 512 tokens, all response positions trained; exact greedy cached sequences only. Fixed data-order permutations use the seed. Dev is two exact short prompts each from math_dev11 and code_dev11; exclude any training prompt matching a dev prompt token hash. Lock and save IDs/hashes before updates. Starts for actual chain tau are at most 16 evenly spaced eligible starts, fixed for each sequence. Accuracy is depth-one greedy chain accuracy, secondary. Stream and dev data never exchange roles.

Primary diagnostic: paired request-average prequential chain tau minus the identical frozen model on each stream; also report segment means, final/current-domain development diagnostics, response/context tokens, optimizer steps, update time, scoring time, and analytic matmul training FLOP estimate. Fixed small dev panels are diagnostics and reused exploratorily. Report finite checks and source/checkpoint hashes. No inferential significance is claimed from one seed or overlapping within-sequence starts. Equal optimizer updates do not mean equal wall time. Loading, hashing, scoring, and training times are separately scoped.

Stage 2 (requires parent decision after stage 1): choose learning rate with symmetric tuning effort and extend to 120 requests with seeds 0/1/2. Do not run stage 2 automatically or select a winner from two-step smoke results.
