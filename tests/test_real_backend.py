"""The vLLM client, sample sharing and real-data grading, without a GPU."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scaletimellm.backends.mock import MockLM
from scaletimellm.backends.shared import SharedSamples
from scaletimellm.backends.vllm_server import VLLMServerBackend
from scaletimellm.config import ExperimentConfig
from scaletimellm.experiments.run import load_problems, make_task
from scaletimellm.tasks.base import Problem
from scaletimellm.tasks.humaneval import HumanEvalTask

MODEL = "stub/model"


class _Stub(BaseHTTPRequestHandler):
    """Answers like vLLM; sample i has i + 1 tokens."""

    def log_message(self, *args: object) -> None:
        pass

    def _reply(self, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self._reply({"data": [{"id": MODEL}]})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = request["messages"][0]["content"]
        choices = [
            {
                "index": index,
                "message": {"content": f"{prompt} #{index}"},
                "finish_reason": "stop",
                "token_ids": list(range(index + 1)),
            }
            for index in range(request["n"])
        ]
        self._reply({"choices": choices[::-1], "usage": {"prompt_tokens": 7}})


@pytest.fixture
def server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_server_backend_counts_tokens_per_sample(server_url: str) -> None:
    backend = VLLMServerBackend(MODEL, n_params=10, base_url=server_url, concurrency=4)
    prompts = [f"p{index}" for index in range(9)]
    output = backend.generate(prompts, n=3)
    assert [[g.text for g in row] for row in output] == [
        [f"{prompt} #{index}" for index in range(3)] for prompt in prompts
    ]
    assert [g.completion_tokens for g in output[0]] == [1, 2, 3]
    assert backend.prompt_tokens == 9 * 3 * 7
    assert backend.completion_tokens == 9 * 6


def test_server_backend_rejects_a_different_model(server_url: str) -> None:
    with pytest.raises(RuntimeError, match="serves"):
        VLLMServerBackend("other/model", n_params=10, base_url=server_url)


def test_shared_samples_are_prefixes_and_match_direct_generation() -> None:
    prompt = "Question: Compute 12 + 5.\n\nAnswer:"
    inner = MockLM(n_params=1000, accuracy=0.5, seed=0)
    shared = SharedSamples(inner)
    shared.prime([prompt], 8, 0.8, 64, seed=3)
    calls = inner.num_calls
    four = shared.generate([prompt], n=4, max_new_tokens=64, seed=3)[0]
    two = shared.generate([prompt], n=2, max_new_tokens=64, seed=3)[0]
    assert inner.num_calls == calls
    assert [g.text for g in two] == [g.text for g in four[:2]]
    direct = MockLM(n_params=1000, accuracy=0.5, seed=0).generate(
        [prompt], n=4, max_new_tokens=64, seed=3
    )[0]
    assert [g.text for g in direct] == [g.text for g in four]
    # A different seed is not in the pool, so it reaches the model.
    shared.generate([prompt], n=1, max_new_tokens=64, seed=4)
    assert inner.num_calls > calls


def _humaneval_problem(monkeypatch: pytest.MonkeyPatch) -> tuple[HumanEvalTask, Problem]:
    row = {
        "prompt": "from typing import List\n\ndef double(x):\n    \"\"\"Return 2 * x.\"\"\"\n",
        "entry_point": "double",
        "test": "def check(candidate):\n    assert candidate(3) == 6\n",
    }
    monkeypatch.delenv("SCALETIMELLM_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: [row])
    task = HumanEvalTask()
    return task, task.load(1, seed=0)[0]


def test_real_humaneval_tests_are_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    task, problem = _humaneval_problem(monkeypatch)
    assert problem.metadata["source"] == "humaneval"
    assert task.grade(problem, "def double(x):\n    return 2 * x")
    assert not task.grade(problem, "def double(x):\n    return x")
    # The prompt's imports are restored when the model leaves them out.
    assert task.grade(problem, "def double(x) -> List[int]:\n    return 2 * x")


def test_real_data_requirement_rejects_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCALETIMELLM_OFFLINE", "1")
    config = ExperimentConfig(require_real_data=True)
    with pytest.raises(RuntimeError, match="fell back"):
        load_problems(config, make_task(config, "gsm8k"), 2, seed=0)


def test_unprimed_prompts_are_sent_to_the_backend_as_one_batch():
    from scaletimellm.backends.base import Generation, LMBackend
    from scaletimellm.backends.shared import SharedSamples

    class Recorder(LMBackend):
        name = "recorder"
        calls: list[list[str]] = []

        def generate(self, prompts, n=1, temperature=0.8, max_new_tokens=128, seed=None):
            self.calls.append(list(prompts))
            return [[Generation(f"{p}{i}", 1, 1) for i in range(n)] for p in prompts]

    shared = SharedSamples(Recorder(n_params=1))
    shared.prime(["b"], 2, 0.8, 16, 0)
    out = shared.generate(["a", "b", "c"], 2, 0.8, 16, 0)
    assert [[g.text for g in row] for row in out] == [["a0", "a1"], ["b0", "b1"], ["c0", "c1"]]
    assert Recorder.calls == [["b"], ["a", "c"]]
