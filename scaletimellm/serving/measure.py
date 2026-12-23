"""Time each strategy on a running vLLM server and price it by GPU hour.

Latency is measured one problem at a time; throughput with many problems in
flight. The server's prefix cache is emptied before every measurement so no
configuration benefits from prompts an earlier one already processed.
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from scaletimellm.config import ExperimentConfig, ModelConfig
from scaletimellm.experiments.run import load_problems, make_backend, make_strategy, make_task
from scaletimellm.strategies.resolve import build_verifier

COUNTERS = {
    "prompt_tokens": "vllm:prompt_tokens_total",
    "generation_tokens": "vllm:generation_tokens_total",
    "cached_prompt_tokens": "vllm:prefix_cache_hits_total",
}


def _reset_prefix_cache(base_url: str) -> None:
    request = urllib.request.Request(f"{base_url}/reset_prefix_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
    if body and json.loads(body).get("success") is False:
        raise RuntimeError(f"{base_url} did not reset its prefix cache")


def _counters(base_url: str) -> dict[str, float]:
    with urllib.request.urlopen(f"{base_url}/metrics", timeout=30) as response:
        lines = response.read().decode().splitlines()
    return {
        key: sum(float(line.rsplit(" ", 1)[1]) for line in lines if line.startswith(name + "{"))
        for key, name in COUNTERS.items()
    }


def measure_strategies(
    config: ExperimentConfig,
    *,
    gpu_name: str,
    gpu_price_per_hour: float,
    gpu_peak_tflops: float,
    latency_problems: int = 24,
    output_path: str | Path = "results/measured_cost.json",
) -> dict[str, Any]:
    """Measure every deployable strategy, budget, task and model in ``config``."""
    seed = config.seeds[0]
    strategies = [s for s in config.resolved_strategies() if not s.endswith(("_oracle", "_length"))]
    rows: list[dict[str, Any]] = []
    payload = {
        "gpu": gpu_name,
        "gpu_price_per_hour": gpu_price_per_hour,
        "gpu_peak_tflops_fp16": gpu_peak_tflops,
        "concurrency": config.backend.concurrency,
        "latency_problems": latency_problems,
        "seed": seed,
        "max_new_tokens": config.max_new_tokens,
        "rows": rows,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for model in config.resolved_models():
        backend = make_backend(config, model)
        for task_name in config.resolved_tasks():
            task = make_task(config, task_name)
            problems = load_problems(config, task, config.n_problems, seed)
            verifier = build_verifier(
                config.verifier, task=task, problem=problems[0], checkpoint=config.verifier_path
            )
            for strategy_name in strategies:
                for budget in [1] if strategy_name == "greedy" else config.budgets:

                    def solve(
                        problem: Any,
                        *,
                        task: Any = task,
                        backend: Any = backend,
                        verifier: Any = verifier,
                        strategy_name: str = strategy_name,
                        budget: int = budget,
                    ) -> Any:
                        strategy = make_strategy(
                            config, strategy_name, task, problem, shared_verifier=verifier
                        )
                        return strategy.solve(problem, backend, task, budget=budget, seed=seed)

                    row = _measure(config, model, problems, solve, latency_problems)
                    seconds = row["seconds"]
                    correct = row["correct"]
                    row = {
                        "model": model.name,
                        "task": task_name,
                        "strategy": strategy_name,
                        "budget": budget,
                        **row,
                        "usd_per_correct": (
                            seconds / 3600 * gpu_price_per_hour / correct if correct else None
                        ),
                        "estimated_tflops_per_s": row["estimated_flops"] / seconds / 1e12,
                        "fraction_of_peak": row["estimated_flops"]
                        / seconds
                        / (gpu_peak_tflops * 1e12),
                    }
                    rows.append(row)
                    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
                    print(
                        f"[measure] {model.name} {task_name} {strategy_name} b{budget}: "
                        f"p50={row['latency_p50_s']:.2f}s {row['output_tokens_per_s']:.0f} tok/s "
                        f"correct={correct}/{row['problems']}",
                        flush=True,
                    )
    return payload


def _measure(
    config: ExperimentConfig,
    model: ModelConfig,
    problems: list[Any],
    solve: Any,
    latency_problems: int,
) -> dict[str, Any]:
    if not model.base_url:
        raise ValueError("measuring needs the vllm_server backend")
    _reset_prefix_cache(model.base_url)
    latencies = [solve(problem).wall_time_s for problem in problems[:latency_problems]]

    _reset_prefix_cache(model.base_url)
    before = _counters(model.base_url)
    started = time.perf_counter()
    with ThreadPoolExecutor(config.backend.concurrency) as pool:
        results = list(pool.map(solve, problems))
    seconds = time.perf_counter() - started
    after = _counters(model.base_url)
    output_tokens = sum(result.completion_tokens for result in results)
    return {
        "problems": len(problems),
        "correct": sum(result.is_correct for result in results),
        "latency_p50_s": float(np.percentile(latencies, 50)),
        "latency_p95_s": float(np.percentile(latencies, 95)),
        "seconds": seconds,
        "output_tokens": output_tokens,
        "output_tokens_per_s": output_tokens / seconds,
        "problems_per_s": len(problems) / seconds,
        "estimated_flops": sum(result.flops for result in results),
        "server": {key: after[key] - before[key] for key in COUNTERS},
    }
