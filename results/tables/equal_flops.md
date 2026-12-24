| task | small_model | small_strategy | small_budget | small_accuracy | small_flops | big_model | big_strategy | big_accuracy | big_flops | equal_flops_ratio | delta_accuracy | delta_ci_low | delta_ci_high | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chartqa | Qwen/Qwen2.5-0.5B-Instruct | step_search | 4 | 0.3862 | 3.539e+11 | Qwen/Qwen2.5-1.5B-Instruct | greedy | 0.5427 | 3.125e+11 | 1.132 | -0.1565 | -0.2073 | -0.1057 | bigger_model_greedy |
| gsm8k | Qwen/Qwen2.5-0.5B-Instruct | step_search | 2 | 0.3409 | 1.087e+12 | Qwen/Qwen2.5-1.5B-Instruct | greedy | 0.7 | 1.166e+12 | 0.9319 | -0.3591 | -0.4114 | -0.3102 | bigger_model_greedy |
| humaneval | Qwen/Qwen2.5-0.5B-Instruct | step_search | 2 | 0.2744 | 9.266e+11 | Qwen/Qwen2.5-1.5B-Instruct | greedy | 0.5488 | 1.137e+12 | 0.8149 | -0.2744 | -0.3455 | -0.2033 | bigger_model_greedy |
