| task | model | strategy | budget | accuracy | ci_low | ci_high | tokens_per_correct | dollars_per_correct | mean_flops |
|---|---|---|---|---|---|---|---|---|---|
| chartqa | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.5427 | 0.4999 | 0.5874 | 186.5 | 3.253e-05 | 3.125e+11 |
| gsm8k | Qwen/Qwen2.5-1.5B-Instruct | weighted_vote | 16 | 0.8239 | 0.7886 | 0.858 | 7173 | 0.003257 | 1.823e+13 |
| humaneval | Qwen/Qwen2.5-1.5B-Instruct | greedy | 1 | 0.5488 | 0.4755 | 0.622 | 671.2 | 0.0002508 | 1.137e+12 |
