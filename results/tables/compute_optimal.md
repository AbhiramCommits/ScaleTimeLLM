| task | difficulty | model | strategy | budget | accuracy | ci_low | ci_high | mean_flops | n_problems |
|---|---|---|---|---|---|---|---|---|---|
| chartqa | easy | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.9874 | 0.9706 | 1 | 3.163e+11 | 238 |
| chartqa | hard | Qwen/Qwen2.5-0.5B-Instruct | step_search | 2 | 0.2154 | 0.1704 | 0.2637 | 2.242e+11 | 311 |
| chartqa | medium | Qwen/Qwen2.5-0.5B-Instruct | step_search | 2 | 0.4875 | 0.375 | 0.5875 | 2.305e+11 | 80 |
| gsm8k | easy | Qwen/Qwen2.5-0.5B-Instruct | weighted_vote | 4 | 0.9195 | 0.8686 | 0.9661 | 1.456e+12 | 118 |
| gsm8k | hard | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.2241 | 0.1207 | 0.3276 | 1.333e+12 | 58 |
| gsm8k | medium | Qwen/Qwen2.5-0.5B-Instruct | weighted_vote | 4 | 0.5409 | 0.4591 | 0.6164 | 1.69e+12 | 159 |
| humaneval | easy | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.9 | 0.825 | 0.9625 | 9.415e+11 | 80 |
| humaneval | hard | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.09091 | 0.01818 | 0.1636 | 1.339e+12 | 55 |
| humaneval | medium | Qwen/Qwen2.5-0.5B-Instruct | greedy | 1 | 0.5288 | 0.4036 | 0.6635 | 3.409e+11 | 52 |
