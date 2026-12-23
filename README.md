# ScaleTimeLLM

Is it better to sample a small model many times or to run a bigger model once?

ScaleTimeLLM runs Qwen2.5-0.5B and Qwen2.5-1.5B Instruct through seven decoding strategies and
measures accuracy, tokens, estimated FLOPs, latency and dollars per correct answer. The committed
sweep has 186 configurations and 91,512 graded answers, served by vLLM on one RTX 4090.

**Short answer: run the bigger model.** At about the same compute, one greedy answer from the 1.5B
model beats the best 0.5B sampling strategy on all three tasks.

| Task | Best 0.5B + sampling | 1.5B greedy | Difference (95% CI) | FLOPs, small / big |
|---|---|---|---|---|
| GSM8K | 0.341 (step search, N=2) | **0.700** | −0.359 [−0.411, −0.310] | 0.93 |
| HumanEval | 0.274 (step search, N=2) | **0.549** | −0.274 [−0.346, −0.203] | 0.81 |
| Chart tables | 0.386 (step search, N=4) | **0.543** | −0.157 [−0.207, −0.106] | 1.13 |

![Accuracy vs FLOPs](results/figures/accuracy_vs_flops.png)

## Results

### When does sampling help?

Accuracy at N=16 against one greedy answer from the same model:

| Task | Model | Greedy | Majority vote | Verifier-weighted vote | Best-of-N (verifier) | Step search | Any of 16 correct |
|---|---|---|---|---|---|---|---|
| GSM8K | 0.5B | 0.430 | 0.545 * | **0.559** * | 0.436 | 0.434 | 0.810 |
| GSM8K | 1.5B | 0.700 | 0.798 * | **0.824** * | 0.673 | 0.654 | 0.955 |
| HumanEval | 0.5B | **0.364** | 0.303 | 0.321 | 0.303 | 0.270 * | 0.587 |
| HumanEval | 1.5B | **0.549** | 0.516 | 0.508 | 0.425 * | 0.472 | 0.856 |
| Chart tables | 0.5B | 0.272 | 0.270 | 0.270 | 0.236 | **0.380** * | 0.488 |
| Chart tables | 1.5B | **0.543** | 0.543 | 0.533 | 0.480 * | 0.455 * | 0.732 |

\* different from greedy at p < 0.05 (paired permutation test over problems, Holm-corrected).

- **Voting helps on math** and needs N of 8 or more. At N=2 it is worse than greedy, because each
  sample is drawn at temperature 0.8.
- **Nothing beats greedy on code.** Several strategies are significantly worse.
- **The verifier is the bottleneck.** A correct answer is usually among the 16, but the verifier
  rarely finds it. The weighted vote is not significantly better than a plain majority vote
  (p = 0.09 for 1.5B).
- **The math winner does not transfer.** The weighted vote at N=16 averages 0.691 on GSM8K. On the
  chart tables it scores 0.401 against 0.408 for greedy.

### Cost and latency

Timed one configuration at a time, 64 problems in flight, RTX 4090 at $0.89 per hour. Latency is
for single requests.

| Model, strategy | Task | Correct of 164 | p50 latency | Output tokens/s | $ per 1,000 correct |
|---|---|---|---|---|---|
| 1.5B greedy | GSM8K | 109 | 0.96 s | 7,853 | $0.012 |
| 1.5B weighted vote, N=16 | GSM8K | 134 | 1.54 s | 15,302 | $0.080 |
| 0.5B greedy | GSM8K | 61 | 0.66 s | 9,454 | $0.022 |
| 0.5B weighted vote, N=16 | GSM8K | 89 | 1.24 s | 17,623 | $0.129 |
| 1.5B greedy | HumanEval | 90 | 0.80 s | 1,841 | $0.045 |

Estimated FLOPs (`2 × parameters × tokens`) match only 1–29% of the card's peak FP16 rate. Decoding
is limited by memory bandwidth and batch size, so FLOPs are useful for comparing
configurations and poor for predicting time.

All rows: [`results/tables/measured_cost.md`](results/tables/measured_cost.md).

### Verifier

A small byte-level transformer (one layer, 32 dimensions) trained on 12,000 graded GSM8K answers from
the 0.5B model and tested on 2,400 answers to 300 other problems.

| Objective | AUROC | Calibration error | Picks a correct answer (of 8) | Random pick |
|---|---|---|---|---|
| Correct / incorrect | 0.687 | 0.039 | 0.530 | 0.465 |
| Pairwise | 0.656 | 0.183 | 0.543 | 0.465 |

It reads only about the first 94 and last 95 bytes of an answer. A third variant, trained with TRL's
`RewardTrainer`, failed because its 192-token limit removed every training pair.

More tables and figures, including best budgets by difficulty: [`results/REPORT.md`](results/REPORT.md).

## How it works

```
YAML config → backend → task + grader → strategy (budget N) → one JSONL record per problem
            → bootstrap intervals, matched-FLOPs comparison, tables, figures
```

- **Strategies:** greedy, majority vote, best-of-N, verifier-weighted vote, step search, plus two
  references: an oracle that always picks a correct sample, and a length-based pick.
- **Backends:** a running vLLM server, in-process vLLM, Transformers, and `MockLM`, a simulator that
  only the tests and the smoke run use.
- **Statistics:** intervals resample problems, not single answers, so three seeds of one problem do not
  count as three problems.

## How to run

```bash
pip install -e ".[dev]"
make smoke      # simulated models, a few seconds on a CPU
make test
```

Real sweep, on a GPU with 24 GB (about two hours on an RTX 4090):

```bash
pip install -e ".[vllm]"
bash scripts/serve_models.sh     # two vLLM servers
PRICE=0.89 bash scripts/run_real.sh
python -m scaletimellm.cli report
```

## What is and isn't validated

| | Status |
|---|---|
| GSM8K and HumanEval accuracy | Real models, real benchmarks: 164 problems × 3 seeds |
| Chart questions | Generated text tables, **not** the ChartQA benchmark. No images and no vision model |
| Cost and latency | Measured for GSM8K and HumanEval at N = 1, 4, 16. Charts were not timed |
| Transformers backend at this scale | Not run |

## Limitations

- Two sizes of one model family. Larger models or a stronger verifier could change the answer.
- Differences under about 6 points on GSM8K, or 7–10 points on HumanEval, are too small for this sample
  size to detect.
- Matching FLOPs restricts the 0.5B model to N of about 2–4. It still loses at N=16, with several times
  the compute.
- Answers are cut at 400 tokens.
- FLOPs exclude the verifier and attention's quadratic term. `results/tables/headline_grid.md` also
  lists dollar figures from assumed API token prices; the table above uses measured GPU time.
- The code grader is a restricted subprocess, not a hardened sandbox.

## What I learned

- **A bigger model beat more samples.** At about the same compute, one greedy answer from the 1.5B model beat the best 0.5B
  sampling strategy on all three tasks.
- **A simulated result can hide the real one.** My mock sweep showed ties between the two models. The real models did not tie.
- **Finding the right answer is harder than producing it.** On GSM8K, the 1.5B model had a correct answer among 16 samples 95.5% of
  the time, but the best strategy reached only 82.4%.
- **What works for math doesn't transfer.** Voting helped on GSM8K, and nothing beat greedy decoding on code.
- **I have to check my data splits.** A dropped argument meant the verifier was being trained on test problems. I fixed it and
  trained it again on the training split.
- **FLOPs don't predict time.** The runs reached only 1% to 29% of the GPU's peak rate, because decoding is limited by memory
  bandwidth and batch size.

## License

MIT. See [LICENSE](LICENSE).
