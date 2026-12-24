"""Paired tests between strategies, with a check on what the sample can detect.

Every strategy at a given budget answers the same problems, so differences are
paired. Seeds of one problem are averaged first and problems are resampled.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

Z_TWO_SIDED_5_PERCENT = 1.959964
Z_POWER_80_PERCENT = 0.841621


def paired_comparison(
    frame: pd.DataFrame,
    left: dict[str, Any],
    right: dict[str, Any],
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Accuracy of ``left`` minus ``right`` over the problems both answered."""

    def per_problem(spec: dict[str, Any]) -> pd.Series:
        subset = frame
        for column, value in spec.items():
            subset = subset[subset[column] == value]
        return subset.groupby(["problem_id", "seed"])["is_correct"].mean()

    joined = pd.concat([per_problem(left), per_problem(right)], axis=1, join="inner")
    deltas = (joined.iloc[:, 0] - joined.iloc[:, 1]).groupby("problem_id").mean().to_numpy()
    if deltas.size < 2:
        raise ValueError(f"fewer than two shared problems between {left} and {right}")
    delta = float(deltas.mean())
    rng = np.random.default_rng(seed)
    means = np.array(
        [deltas[rng.integers(0, deltas.size, deltas.size)].mean() for _ in range(n_boot)]
    )
    low, high = np.quantile(means, [0.025, 0.975])
    # Sign-flip permutation test: under no difference each paired delta is
    # as likely to be positive as negative.
    flips = np.array(
        [(deltas * rng.choice([-1.0, 1.0], deltas.size)).mean() for _ in range(n_boot)]
    )
    p_value = (np.count_nonzero(np.abs(flips) >= abs(delta) - 1e-12) + 1) / (n_boot + 1)
    standard_error = float(deltas.std(ddof=1) / np.sqrt(deltas.size))
    return {
        "delta": delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(p_value),
        "n_problems": int(deltas.size),
        "detectable_delta": (Z_TWO_SIDED_5_PERCENT + Z_POWER_80_PERCENT) * standard_error,
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(p_values)
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def strategy_significance(frame: pd.DataFrame, n_boot: int = 10_000) -> list[dict[str, Any]]:
    """Compare every strategy with greedy, and with self-consistency at equal budget.

    Oracle selection is left out because it reads the answer key. P-values are
    Holm-adjusted within each (model, task, reference) family.
    """
    rows: list[dict[str, Any]] = []
    deployable = frame[~frame["strategy"].str.endswith("_oracle")]
    for (model, task), group in deployable.groupby(["model", "task"]):
        cells = sorted(set(zip(group["strategy"], group["budget"], strict=True)))
        for reference in ("greedy", "self_consistency"):
            family = []
            for strategy, budget in cells:
                reference_budget = 1 if reference == "greedy" else budget
                skip = {"greedy", reference} if reference == "self_consistency" else {"greedy"}
                if strategy in skip or (reference, reference_budget) not in cells or budget == 1:
                    continue
                family.append(
                    {
                        "model": model,
                        "task": task,
                        "strategy": strategy,
                        "budget": int(budget),
                        "reference": reference,
                        **paired_comparison(
                            group,
                            {"strategy": strategy, "budget": budget},
                            {"strategy": reference, "budget": reference_budget},
                            n_boot=n_boot,
                        ),
                    }
                )
            for row, adjusted in zip(family, holm([r["p_value"] for r in family]), strict=True):
                row["p_holm"] = adjusted
                row["significant"] = adjusted < 0.05
            rows += family
    return rows
