"""Client for a running ``vllm serve`` process.

Requests go through the chat endpoint, so instruct models see their own chat
template. Many threads can call :meth:`VLLMServerBackend.generate` at once; the
server batches whatever is in flight.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from scaletimellm.backends.base import Generation, LMBackend


class VLLMServerBackend(LMBackend):
    """OpenAI-compatible chat completions with exact per-sample token counts."""

    name = "vllm_server"

    def __init__(
        self,
        model_name: str,
        n_params: int,
        base_url: str,
        seed: int = 0,
        concurrency: int = 64,
        timeout_s: float = 600.0,
        **_: Any,
    ) -> None:
        super().__init__(n_params=n_params, seed=seed)
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.concurrency = max(1, int(concurrency))
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        served = [entry["id"] for entry in self._request("/v1/models")["data"]]
        if model_name not in served:
            raise RuntimeError(f"{self.base_url} serves {served}, not {model_name}")

    def _request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def generate(
        self,
        prompts: list[str],
        n: int = 1,
        temperature: float = 0.8,
        max_new_tokens: int = 128,
        seed: int | None = None,
    ) -> list[list[Generation]]:
        """Generate ``n`` samples per prompt, sending prompts concurrently."""
        if n <= 0:
            raise ValueError("n must be positive")
        seed = self.seed if seed is None else int(seed)

        def one(prompt: str) -> list[Generation]:
            return self._generate_one(prompt, n, temperature, max_new_tokens, seed)

        if len(prompts) <= 1:
            return [one(prompt) for prompt in prompts]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(prompts))) as pool:
            return list(pool.map(one, prompts))

    def _generate_one(
        self, prompt: str, n: int, temperature: float, max_new_tokens: int, seed: int
    ) -> list[Generation]:
        response = self._request(
            "/v1/chat/completions",
            {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "n": n,
                "temperature": temperature,
                "max_tokens": max_new_tokens,
                "seed": seed,
                "return_token_ids": True,
            },
        )
        prompt_tokens = int(response["usage"]["prompt_tokens"])
        generations = []
        for index, choice in enumerate(sorted(response["choices"], key=lambda c: c["index"])):
            completion_tokens = len(choice["token_ids"])
            with self._lock:
                self._record(prompt_tokens, completion_tokens)
            generations.append(
                Generation(
                    text=choice["message"]["content"] or "",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    sample_index=index,
                    seed=seed,
                    metadata={"finish_reason": choice["finish_reason"]},
                )
            )
        return generations

    def info(self) -> dict[str, Any]:
        """Serialisable backend metadata."""
        return {**super().info(), "model_name": self.model_name}
