"""The verifier must never train on the problems the sweep scores."""

from __future__ import annotations

from scaletimellm.config import load_config
from scaletimellm.experiments.run import make_task


def test_train_and_test_tasks_use_different_gsm8k_splits():
    config = load_config("configs/real.yaml")
    assert make_task(config, "gsm8k", split="train").split == "train"
    assert make_task(config, "gsm8k").split == "test"
