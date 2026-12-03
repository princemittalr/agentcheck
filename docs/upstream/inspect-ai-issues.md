# Draft issues for inspect_ai (M8: contact maintainers before any upstream contribution)

Issues 1 and 2 were found because AgentCheck runs pytest with `filterwarnings = error`,
and both are suppressed there with exact-message filters (see `pyproject.toml`). Issue 3
stopped a real run. All three reproduced on 2026-12-03 with inspect_ai 0.3.283, anyio
4.15.1, tenacity 9.2.1 and groq 1.7.0, on Python 3.13 (Linux) and 3.14 (Windows).

Before posting: check the latest inspect_ai release and the open issues at
https://github.com/UKGovernmentBEIS/inspect_ai/issues. If either is already fixed, bump
our lower bound and delete the matching filter instead of filing.

Reproduction script (offline, mockllm, no API key):

```python
import gc
import warnings

warnings.simplefilter("default")
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import generate

task = Task(dataset=[Sample(input="hi", target="done")], solver=[generate()])
model = get_model(
    "mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", "done")]
)
eval(task, model=model, display="none")
gc.collect()
```

Run it with `PYTHONTRACEMALLOC=40 python -X dev repro.py` to see where the stream is allocated.

---

## Issue 1: unclosed `MemoryObjectReceiveStream` from the sample event emitter

**Title:** ResourceWarning: unclosed MemoryObjectReceiveStream created by `start_sample_event_emitter`

Every eval sample, even a 1-sample mockllm eval with no tools, leaves one anyio
`MemoryObjectReceiveStream` unclosed. With `-X dev` or `-W default`, a `ResourceWarning`
is printed when it is garbage-collected. Test suites that turn warnings into errors see it
as a `PytestUnraisableExceptionWarning`.

tracemalloc points to `inspect_ai/hooks/_hooks.py`, `start_sample_event_emitter()`:

```python
send_stream, receive_stream = anyio.create_memory_object_stream[SampleEvent](math.inf)
...


async def _emit_loop(receive, done):
    try:
        async for data in receive:
            ...
    finally:
        done.set()
```

`drain_sample_events()` closes the send stream, so the loop ends, but nothing closes the
receive stream. A possible fix is `async with receive:` around the loop, or
`receive.close()` in the `finally`. We are happy to open a PR if that approach is welcome.

## Issue 2: tenacity DeprecationWarning from the default retry wait

**Title:** DeprecationWarning: `wait_exponential_jitter(initial=...)` is deprecated in tenacity

`inspect_ai/model/_retry.py` (line 134 in 0.3.283) builds the default wait as
`wait_exponential_jitter(initial=3, max=30 * 60, jitter=3)`. tenacity 9.2.1 deprecates
`initial` ("use 'multiplier' instead") and assigns `multiplier = initial`, so
`multiplier=3` gives the same schedule. inspect_ai does not pin tenacity, though, so
older tenacity versions without `multiplier` would need either a lower bound on tenacity
or a fallback. Which do you prefer?

## Issue 3: Groq 429s are never retried by Inspect (`max_retries` has no effect)

**Title:** Groq provider: rate-limit 429s are not retried because `should_retry` receives
`ModelGenerateError`

With `max_retries=40`, a Groq 429 ("Rate limit reached ... output tokens per minute")
fails the sample after the Groq SDK's own 2 retries, which is 3 requests in total.
Observed in a real run on 2026-12-03. In the log, the retry counts of all 449 model calls
are 1 or 2, never more.

Instrumenting `GroqAPI.should_retry` shows it is called with Inspect's
`ModelGenerateError` (`status_code=429`), not with the SDK's `APIStatusError`. The
`isinstance(ex, APIStatusError)` branch is skipped, the remaining checks don't match,
and it returns `RetryDecision.no()`.

Offline reproduction: run `eval(..., model="groq/<any>", max_retries=40)` with
`GROQ_BASE_URL` pointing at a local HTTP server that answers 429 six times. The server
receives 3 requests and the eval fails. Our test suite has this as
`tests/test_groq_retries.py`.

Workaround: pass `max_retries=N` in `model_args`. Inspect forwards it to `AsyncGroq`,
whose own retry loop honours `retry-after`. Possible fixes: classify `ModelGenerateError`
by its `status_code` in `should_retry`, or run the retry check before the exception is
wrapped.
