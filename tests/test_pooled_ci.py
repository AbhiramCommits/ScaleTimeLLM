"""The model-averaged accuracy gets its own bootstrap interval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scaletimellm.analysis.aggregate import add_pooled_ci, aggregate_cells
from scaletimellm.analysis.tables import aggregate_by_task_strategy_budget


def _records(rates: dict[str, float], problems: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            "task": "t", "model": model, "strategy": "greedy", "budget": 1, "backend": "b",
            "problem_id": str(problem), "seed": 0, "is_correct": float(rng.random() < rate),
            "total_tokens": 10, "flops": 1.0, "wall_time_s": 0.1, "n_samples": 1,
            "cost_usd": 0.01,
        }
        for model, rate in rates.items()
        for problem in range(problems)
    ]
    return pd.DataFrame(rows)


def test_pooled_interval_is_not_the_envelope_of_the_models():
    frame = _records({"weak": 0.2, "strong": 0.8})
    cells = add_pooled_ci(aggregate_cells(frame), frame)
    grid = aggregate_by_task_strategy_budget(cells).iloc[0]
    per_problem = frame.groupby("problem_id")["is_correct"].mean()
    half_width = 1.96 * per_problem.std(ddof=1) / np.sqrt(len(per_problem))

    assert grid["accuracy"] == per_problem.mean()
    assert abs((grid["ci_high"] - grid["ci_low"]) / 2 - half_width) < 0.01
    assert grid["ci_high"] - grid["ci_low"] < cells["ci_high"].max() - cells["ci_low"].min()
