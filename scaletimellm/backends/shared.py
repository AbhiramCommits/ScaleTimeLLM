"""Reuse one pool of samples across sampling strategies and budgets."""

from __future__ import annotations

from typing import Any

from scaletimellm.backends.base import Generation, LMBackend


class SharedSamples(LMBackend):
    """Serve every budget from the first ``n`` of one pre-drawn sample pool.

    All sampling strategies ask for the same prompt with the same seed, so they
    can be compared on the same samples. :meth:`prime` draws the pool once at the
    largest budget; later requests read a prefix of it and are charged for that
    prefix only. Requests that were not primed go to the wrapped backend.
    """

    def __init__(self, inner: LMBackend) -> None:
        super().__init__(n_params=inner.n_params, seed=inner.seed)
        self.inner = inner
        self.name = inner.name
        self.pools: dict[tuple[str, float, int, int], list[Generation]] = {}

    def prime(
        self, prompts: list[str], n: int, temperature: float, max_new_tokens: int, seed: int
    ) -> None:
        """Draw ``n`` samples for every prompt that has no pool yet."""
        keys = {prompt: (prompt, temperature, max_new_tokens, seed) for prompt in prompts}
        missing = [prompt for prompt, key in keys.items() if key not in self.pools]
        pools = self.inner.generate(missing, n, temperature, max_new_tokens, seed)
        for prompt, pool in zip(missing, pools, strict=True):
            self.pools[keys[prompt]] = pool

    def generate(
        self,
        prompts: list[str],
        n: int = 1,
        temperature: float = 0.8,
        max_new_tokens: int = 128,
        seed: int | None = None,
    ) -> list[list[Generation]]:
        """Read primed samples, or generate when the pool is missing or too small."""
        seed = self.seed if seed is None else int(seed)
        pools = [self.pools.get((p, temperature, max_new_tokens, seed), []) for p in prompts]
        missing = [prompt for prompt, pool in zip(prompts, pools, strict=True) if len(pool) < n]
        drawn = iter(
            self.inner.generate(missing, n, temperature, max_new_tokens, seed) if missing else []
        )
        return [pool[:n] if len(pool) >= n else next(drawn) for pool in pools]

    def info(self) -> dict[str, Any]:
        """Metadata of the wrapped backend."""
        return self.inner.info()
