"""Paired significance tests on frames with a known answer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scaletimellm.analysis.significance import holm, paired_comparison, strategy_significance


def _frame(accuracies: dict[tuple[str, int], float], n: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    difficulty = rng.random(n)
    return pd.DataFrame(
        {
            "model": "m",
            "task": "t",
            "strategy": strategy,
            "budget": budget,
            "problem_id": f"p{index}",
            "seed": 0,
            "is_correct": bool(difficulty[index] < accuracy),
        }
        for (strategy, budget), accuracy in accuracies.items()
        for index in range(n)
    )


def test_large_difference_is_significant_and_none_is_not() -> None:
    frame = _frame(
        {("greedy", 1): 0.4, ("self_consistency", 4): 0.6, ("best_of_n", 4): 0.4}
    )
    rows = {(r["strategy"], r["reference"]): r for r in strategy_significance(frame, n_boot=1000)}
    better = rows["self_consistency", "greedy"]
    assert better["significant"] and better["ci_low"] > 0
    same = rows["best_of_n", "greedy"]
    assert same["delta"] == 0 and not same["significant"]
    assert rows["best_of_n", "self_consistency"]["delta"] == pytest.approx(-better["delta"])


def test_seeds_of_one_problem_count_once() -> None:
    frame = _frame({("greedy", 1): 0.4, ("best_of_n", 4): 0.6}, n=50)
    repeated = pd.concat([frame.assign(seed=seed) for seed in range(4)])
    arguments = ({"strategy": "best_of_n"}, {"strategy": "greedy"})
    single = paired_comparison(frame, *arguments, n_boot=500)
    many = paired_comparison(repeated, *arguments, n_boot=500)
    assert many["n_problems"] == single["n_problems"] == 50
    assert many["ci_low"] == single["ci_low"]


def test_holm_matches_a_worked_example() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
