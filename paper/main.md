# Sampling a Small Model or Running a Bigger One: A Small Study with Qwen2.5

**ScaleTimeLLM contributors**

## Abstract

We compare two ways to spend inference compute on small open language models: sampling a 0.5B model
several times, or running a 1.5B model once. We evaluate Qwen2.5-0.5B and 1.5B Instruct with greedy
decoding, majority voting, best-of-N, verifier-weighted voting and step search on GSM8K, HumanEval and
generated chart tables (186 configurations, 91,512 graded answers). At matched estimated FLOPs, greedy
decoding with the larger model is better on all three tasks, by 35.9, 27.4 and 15.7 points. Within one
model, voting improves GSM8K accuracy by up to 13.0 points at N=16, while no sampling strategy beats
greedy decoding on HumanEval. A correct answer is often among the samples, but our small learned
verifier (AUROC 0.687) rarely identifies it.

## 1. Setup

**Models.** Qwen2.5-0.5B-Instruct (494M parameters) and Qwen2.5-1.5B-Instruct (1.54B), served by vLLM
on one RTX 4090. Samples use temperature 0.8 and at most 400 new tokens.

**Tasks.** GSM8K with numeric matching, HumanEval with its unit tests, and generated chart tables in
text form. The chart task stands in for ChartQA; it has no images. Each cell has 164 problems for each
of three seeds. GSM8K problems are drawn per seed (440 distinct); HumanEval has 164 in total.

**Strategies.** Budgets are N = 1, 2, 4, 8, 16. Best-of-N, the weighted vote and step search use the
learned verifier. An oracle that picks a correct sample whenever one exists gives the upper bound.

**Verifier.** A one-layer byte-level transformer with 32 dimensions, trained on 12,000 graded GSM8K
answers from the 0.5B model. It sees roughly the first 94 and last 95 bytes of each answer.

**Compute.** FLOPs are estimated as `2 × parameters × (prompt + completion tokens)`. This leaves out
the verifier and attention's quadratic term.

**Statistics.** Intervals are 95% percentile bootstraps with 2,000 resamples over problems. Strategy
comparisons use a paired sign-flip permutation test over problems with Holm correction.

## 2. Results

### 2.1 Parameters against samples at equal compute

For each task we take the 0.5B configuration with the best accuracy among those within 25% of the
FLOPs of 1.5B greedy decoding.

| Task | 0.5B configuration | 0.5B | 1.5B greedy | FLOP ratio | Difference (95% CI) |
|---|---|---|---|---|---|
| GSM8K | step search, N=2 | 0.341 | 0.700 | 0.93 | −0.359 [−0.411, −0.310] |
| HumanEval | step search, N=2 | 0.274 | 0.549 | 0.81 | −0.274 [−0.346, −0.203] |
| Chart tables | step search, N=4 | 0.386 | 0.543 | 1.13 | −0.157 [−0.207, −0.106] |

The best 0.5B GSM8K result at any budget (weighted vote, N=16, 0.559) is still below 0.700.

![Equal-FLOPs comparison](../results/figures/equal_flops.png)

### 2.2 Sampling within one model

On GSM8K the weighted vote at N=16 improves on greedy by 13.0 points for 0.5B and 12.4 for 1.5B (both
p = 0.002). Plain majority voting gains 11.6 and 9.8; the gap between the two votes is not significant.
Voting over two samples is worse than greedy, because a single sample at temperature 0.8 is 8 points
less accurate than a greedy answer.

On HumanEval greedy decoding is best for both models. On the chart tables step search improves the
0.5B model by 11–12 points and hurts the 1.5B model by 7–9.

![Accuracy vs FLOPs](../results/figures/accuracy_vs_flops.png)

### 2.3 Verifier headroom

Best-of-N at N=8, averaged over the two models:

| Task | Learned verifier | Length rule | Oracle |
|---|---|---|---|
| GSM8K | 0.548 | 0.488 | 0.819 |
| HumanEval | 0.369 | 0.359 | 0.636 |
| Chart tables | 0.388 | 0.384 | 0.561 |

On held-out GSM8K answers the verifier has AUROC 0.687 and picks a correct answer from eight 53.0% of
the time, against 46.5% for a random pick. Away from GSM8K it is about as good as a length rule.

![Verifier headroom](../results/figures/verifier_headroom.png)

### 2.4 Transfer

The best GSM8K strategy (weighted vote, N=16) scores 0.401 on the chart tables, against 0.408 for greedy.

### 2.5 Measured cost

At $0.89 per GPU-hour and 64 concurrent problems, 1.5B greedy costs $0.012 per 1,000 correct GSM8K
answers. The 1.5B weighted vote at N=16 costs $0.080, and the 0.5B one $0.129. Estimated FLOPs
correspond to 1–29% of the card's peak FP16 rate.

## 3. Limitations

- Two sizes of one model family, and one small verifier trained on answers from the 0.5B model only.
- The chart task is synthetic text. It says nothing about vision-language models.
- With this many problems, differences below about 6 points on GSM8K and 7–10 on HumanEval cannot be
  detected.
- Cost and latency were measured for GSM8K and HumanEval at N = 1, 4 and 16 only.
- The verifier variant trained with TRL failed and is not reported.

## 4. Reproduction

`scripts/serve_models.sh`, then `scripts/run_real.sh`, then `python -m scaletimellm.cli report`.
Settings are in `configs/real.yaml` and `configs/real_cost.yaml`.

## References

1. Wang et al. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023.
2. Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
3. Chen et al. Evaluating Large Language Models Trained on Code. arXiv:2107.03374, 2021.
4. Masry et al. ChartQA. Findings of ACL 2022.
5. Lightman et al. Let's Verify Step by Step. ICLR 2024.
6. Qwen Team. Qwen2.5 Technical Report. 2024.
7. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.
