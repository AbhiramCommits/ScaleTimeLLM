# Progress

| Phase | Status |
|---|---|
| Run real models | Done: Qwen2.5-0.5B and 1.5B through vLLM |
| Re-run the sweep | Done: 186 configurations, 91,512 records. `MockLM` is now used only by the tests and the smoke run |
| Real cost and latency | Done for GSM8K and HumanEval at N = 1, 4, 16. The chart task was not timed |
| Statistical rigor | Done: bootstrap intervals and paired permutation tests over problems, Holm correction, detectable differences |
| README | Done |

## Notes

- Hardware: one RTX 4090 for 2.3 hours at $0.89 per hour, about $2.02.
- The simulated sweep had shown ties between the small and the large model. The real one does not.
- The full cost grid would have run past the time limit, so a smaller one was timed (`configs/real_cost.yaml`).
- The TRL verifier variant failed: its 192-token limit removed every training pair.
- The verifier's training text (53 MB) is not committed. `run_real.sh` regenerates it.

## Open

- Real ChartQA needs a vision-language model.
- A larger verifier, trained on answers from both models.
