"""Groq rate limits must be retried. Offline: Inspect's real Groq provider against a
local HTTP server that answers 429 a few times and then succeeds.

inspect_ai 0.3.283 does not retry Groq 429s itself (see agentcheck.run), so a run
used to fail as soon as the Groq SDK's own 2 retries ran out.
"""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("groq")

from inspect_ai import eval as inspect_eval
from inspect_ai.log import read_eval_log

from agentcheck.run import GROQ_SDK_MAX_RETRIES, main, provider_model_args
from agentcheck.tasks.inventory import inventory_lookup

MODEL = "groq/qwen/qwen3.8-27b"
RATE_LIMITED = {
    "error": {
        "message": "Rate limit reached for model `qwen/qwen3.8-27b` ... on output tokens per "
        "minute (OTPM): Limit 1000, Used 657, Requested 348. Please try again in 300ms.",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}
ANSWER = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "qwen/qwen3.8-27b",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ANSWER: 37"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class FakeGroq:
    """Answers the first `failures` requests with 429, then with a final answer."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.requests = 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("content-length", 0)))
                fake.requests += 1
                limited = fake.requests <= fake.failures
                data = json.dumps(RATE_LIMITED if limited else ANSWER).encode()
                self.send_response(429 if limited else 200)
                self.send_header("retry-after-ms", "10")  # keep the SDK's waits short
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake_groq(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeGroq]:
    fake = FakeGroq(failures=6)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_BASE_URL", fake.url)
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(var, "127.0.0.1,localhost")
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_provider_model_args() -> None:
    assert provider_model_args(MODEL) == {"max_retries": GROQ_SDK_MAX_RETRIES}
    assert provider_model_args("mockllm/model") == {}


def test_without_sdk_retries_a_groq_429_fails_the_run(fake_groq: FakeGroq, tmp_path: Path) -> None:
    """Documents the inspect_ai behaviour the runner works around (max_retries=40 here)."""
    [log] = inspect_eval(
        inventory_lookup(),
        model=MODEL,
        sample_id="single-SKU-1042",
        max_retries=40,
        log_dir=str(tmp_path),
        display="none",
    )
    assert log.status == "error"
    assert fake_groq.requests == 3  # the SDK's default 2 retries, and no more


def test_runner_rides_out_groq_429s(fake_groq: FakeGroq, tmp_path: Path) -> None:
    budget = ["--max-calls", "100", "--max-tokens", "1000000", "--log-dir", str(tmp_path)]
    assert main(["--model", MODEL, "--limit", "1", *budget]) == 0
    assert fake_groq.requests == 7
    [path] = tmp_path.glob("*.eval")
    log = read_eval_log(str(path))
    assert log.status == "success"
    assert log.eval.model_args == {"max_retries": GROQ_SDK_MAX_RETRIES}


def test_resume_of_an_older_log_gets_sdk_retries(fake_groq: FakeGroq, tmp_path: Path) -> None:
    [old] = inspect_eval(
        inventory_lookup(),
        model=MODEL,
        sample_id="single-SKU-1042",
        log_dir=str(tmp_path),
        display="none",
    )
    assert old.status == "error"
    assert old.eval.model_args == {}
    fake_groq.requests, fake_groq.failures = 0, 6
    budget = ["--max-calls", "100", "--max-tokens", "1000000", "--log-dir", str(tmp_path)]
    assert main(["--resume", old.location, *budget]) == 0
    assert fake_groq.requests == 7
