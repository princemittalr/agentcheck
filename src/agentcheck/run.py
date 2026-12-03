"""Run the task suite against a real model with hard caps on calls and tokens.

The caps are checked *before* anything is sent: if the worst case could exceed them,
the run is refused. After the run, the actual counts are printed next to the bounds.
"""

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv
from inspect_ai import eval as inspect_eval
from inspect_ai import eval_retry
from inspect_ai.log import EvalLog, read_eval_log
from inspect_ai.model import ChatMessageAssistant, Model

from agentcheck.summary import planned_sample_epochs
from agentcheck.tasks.inventory import MESSAGE_LIMIT, SUITES, build_dataset, inventory_lookup

PROMPT_MESSAGES = 2  # system + user, present before the first model call
# Groq's free tier limits tokens per minute (gpt-oss-20b: 8,000 total; qwen3.8-27b: 1,000
# output). Requests go one at a time, and a rate-limited request is retried. 8 retries
# ran out on qwen's output limit, so 40: rejected requests use no tokens, and a
# per-minute window always clears well within 40 attempts.
MAX_RETRIES = 40
MAX_CONNECTIONS = 1

# inspect_ai 0.3.283 never retries a Groq 429 itself: the error reaches its retry check
# already wrapped in ModelGenerateError, which the Groq provider's classifier does not
# recognise, so it answers "do not retry" and MAX_RETRIES has no effect on Groq. The
# only retries are the Groq SDK's own (2 by default, backoff 0.5 s doubling to 8 s,
# honouring retry-after), and those ran out on qwen's 1,000 output tokens/min limit
# (2026-12-03). Inspect passes model_args to the SDK client, so the SDK gets the
# same retry allowance. See docs/upstream/inspect-ai-issues.md (issue 3).
GROQ_SDK_MAX_RETRIES = MAX_RETRIES


def provider_model_args(model: str | Model) -> dict[str, Any]:
    """Model args that make a provider's own client retry rate limits.

    Only for a model given by name: a `Model` object already has its client.
    """
    if isinstance(model, str) and model.startswith("groq/"):
        return {"max_retries": GROQ_SDK_MAX_RETRIES}
    return {}


class BudgetExceededError(Exception):
    """The worst-case usage of a planned run is above the caps the user gave."""


def max_calls_per_sample(message_limit: int) -> int:
    """Upper bound on model calls in one sample under a message limit.

    After the prompt, every call that does not end the sample adds an assistant
    message plus at least one tool result, so each call uses up 2 or more messages.
    """
    if message_limit <= PROMPT_MESSAGES:
        return 0
    return math.ceil((message_limit - PROMPT_MESSAGES) / 2)


@dataclass(frozen=True)
class Budget:
    samples: int
    epochs: int
    calls_per_sample: int
    token_limit_per_sample: int

    @property
    def max_model_calls(self) -> int:
        return self.samples * self.epochs * self.calls_per_sample

    @property
    def max_http_requests(self) -> int:
        return self.max_model_calls * (1 + MAX_RETRIES)

    def max_http_requests_for(self, model: str) -> int:
        """Including a provider client's own retries inside each attempt (Groq)."""
        sdk_retries = int(provider_model_args(model).get("max_retries", 0))
        return self.max_http_requests * (1 + sdk_retries)

    @property
    def max_tokens(self) -> int:
        return self.samples * self.epochs * self.token_limit_per_sample


def check_budget(budget: Budget, max_calls: int, max_tokens: int) -> None:
    if budget.max_model_calls > max_calls:
        raise BudgetExceededError(
            f"worst case is {budget.max_model_calls} model calls, cap is {max_calls}"
        )
    if budget.max_tokens > max_tokens:
        raise BudgetExceededError(f"worst case is {budget.max_tokens} tokens, cap is {max_tokens}")


def count_model_calls(log: EvalLog) -> int:
    """Completed model calls, counted as assistant messages in the transcripts."""
    samples = log.samples or []
    return sum(isinstance(m, ChatMessageAssistant) for s in samples for m in s.messages)


def count_model_output_errors(log: EvalLog) -> int:
    """Samples ended by unusable model output (scored wrong, not dropped)."""
    samples = log.samples or []
    return sum("model_output_error" in (s.metadata or {}) for s in samples)


def count_tokens(log: EvalLog) -> int:
    return sum(u.total_tokens for u in log.stats.model_usage.values())


def run_capped(
    model: str | Model,
    budget: Budget,
    *,
    log_dir: str,
    seed: int | None = None,
    tools: str = "live",
    cassette: str | None = None,
    suite: str = "v3",
) -> EvalLog:
    [log] = inspect_eval(
        inventory_lookup(tools=tools, cassette=cassette, suite=suite),
        model=model,
        model_args=provider_model_args(model),
        epochs=budget.epochs,
        limit=budget.samples,
        token_limit=budget.token_limit_per_sample,
        max_retries=MAX_RETRIES,
        max_connections=MAX_CONNECTIONS,
        seed=seed,
        log_dir=log_dir,
    )
    return log


def remaining_samples(log: EvalLog) -> int:
    """Sample-epochs a resumed run still has to do (finished, error-free ones are kept)."""
    planned = planned_sample_epochs(log)
    if planned is None:
        raise ValueError(f"{log.location}: the log does not record its sample selection")
    done = sum(s.error is None for s in log.samples or [])
    return planned - done


def latest_run(log_dir: Path, model: str, epochs: int, suite: str) -> Path | None:
    """Newest log in `log_dir` of this task for `model`, `epochs` and `suite`, by creation time.

    Every resume writes a new log that contains all finished sample-epochs so far, so
    the newest log of a configuration is its current state; "newest file in the folder"
    can be another model's run. Logs written before the suite option existed have no
    `suite` task argument and are v3.
    """
    found: list[tuple[str, Path]] = []
    for path in log_dir.glob("*.eval"):
        h = read_eval_log(str(path), header_only=True)
        if (
            h.eval.task.endswith("inventory_lookup")
            and h.eval.model == model
            and (h.eval.config.epochs or 1) == epochs
            and (h.eval.task_args or {}).get("suite", "v3") == suite
        ):
            found.append((h.eval.created, path))
    return max(found)[1] if found else None


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="e.g. groq/qwen/qwen3.8-27b (not used with --resume)")
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume", help="an interrupted .eval log to finish")
    resume.add_argument(
        "--resume-latest",
        action="store_true",
        help="finish the newest log in --log-dir for --model, --epochs and --suite",
    )
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="first N samples only")
    p.add_argument("--max-calls", type=int, required=True, help="hard cap on model calls")
    p.add_argument("--max-tokens", type=int, required=True, help="hard cap on total tokens")
    p.add_argument("--token-limit-per-sample", type=int, default=16_000)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--log-dir", default="logs")
    p.add_argument(
        "--tools",
        choices=["live", "record", "replay"],
        default="live",
        help="record tool results to --cassette, or replay them from it",
    )
    p.add_argument("--cassette", help="tool cassette (.json) for --tools record/replay")
    p.add_argument("--suite", choices=list(SUITES), default="v3", help="v3: 60 questions; v4: 120")
    return p.parse_args(argv)


def resumed_part(before: EvalLog, after: EvalLog) -> tuple[int, int]:
    """Model calls and tokens of the samples a resume ran (not carried over from `before`).

    A resumed log also holds every sample finished before, so its totals are not
    comparable with the bound of the resume itself.
    """
    done = {(s.id, s.epoch) for s in before.samples or [] if s.error is None}
    new = [s for s in after.samples or [] if (s.id, s.epoch) not in done]
    calls = sum(isinstance(m, ChatMessageAssistant) for s in new for m in s.messages)
    tokens = sum(u.total_tokens for s in new for u in s.model_usage.values())
    return calls, tokens


def report(log: EvalLog, budget: Budget, resumed_from: EvalLog | None = None) -> int:
    if resumed_from is None:
        counts = (
            f"  model calls: {count_model_calls(log)} (bound {budget.max_model_calls})\n"
            f"  tokens: {count_tokens(log)} (bound {budget.max_tokens})\n"
        )
    else:
        calls, tokens = resumed_part(resumed_from, log)
        counts = (
            f"  this resume: {calls} model calls (bound {budget.max_model_calls}), "
            f"{tokens} tokens (bound {budget.max_tokens})\n"
            f"  whole log: {count_model_calls(log)} model calls, {count_tokens(log)} tokens\n"
        )
    print(
        f"Status: {log.status}\n"
        + counts
        + f"  model output errors (scored as wrong): {count_model_output_errors(log)}\n"
        f"  log: {Path(log.location)}"
    )
    if log.error is not None:
        print(f"Error: {log.error.message}", file=sys.stderr)
    return 0 if log.status == "success" else 1


def resume(args: argparse.Namespace) -> int:
    old = read_eval_log(args.resume)
    budget = Budget(
        samples=remaining_samples(old),
        epochs=1,
        calls_per_sample=max_calls_per_sample(MESSAGE_LIMIT),
        token_limit_per_sample=args.token_limit_per_sample,
    )
    print(
        f"Resume: {budget.samples} sample-epochs left in {args.resume}\n"
        f"  worst case: {budget.max_model_calls} model calls, {budget.max_tokens} tokens"
    )
    try:
        check_budget(budget, args.max_calls, args.max_tokens)
    except BudgetExceededError as e:
        print(f"REFUSED: {e}. Nothing was sent.", file=sys.stderr)
        return 2
    # eval_retry has no model_args parameter; it rebuilds the model from the log's.
    old.eval.model_args = {**old.eval.model_args, **provider_model_args(old.eval.model)}
    [log] = eval_retry(
        old,
        log_dir=args.log_dir,
        max_retries=MAX_RETRIES,
        max_connections=MAX_CONNECTIONS,
    )
    return report(log, budget, resumed_from=old)


def load_env() -> None:
    """Load .env from the working directory (or a parent) without overriding real env vars.

    Inspect does this inside eval() but not inside eval_retry(), so resuming a run
    failed with "No GROQ_API_KEY defined". Loading it here covers both paths.
    """
    load_dotenv(find_dotenv(usecwd=True), override=False)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    load_env()
    if args.resume_latest:
        if not args.model:
            print("REFUSED: --resume-latest needs --model (and --epochs).", file=sys.stderr)
            return 2
        found = latest_run(Path(args.log_dir), args.model, args.epochs, args.suite)
        if found is None:
            print(
                f"REFUSED: no {args.suite} log for {args.model} with {args.epochs} epoch(s) in "
                f"{args.log_dir}.",
                file=sys.stderr,
            )
            return 2
        status = read_eval_log(str(found), header_only=True).status
        print(f"Newest matching log: {found} (status {status})")
        if status == "success":
            print("Nothing to resume: that run is finished.")
            return 0
        args.resume = str(found)
    if args.resume:
        return resume(args)
    if not args.model:
        print("REFUSED: --model is required unless --resume is given.", file=sys.stderr)
        return 2
    n_samples = len(build_dataset(args.suite))
    budget = Budget(
        samples=min(args.limit, n_samples) if args.limit else n_samples,
        epochs=args.epochs,
        calls_per_sample=max_calls_per_sample(MESSAGE_LIMIT),
        token_limit_per_sample=args.token_limit_per_sample,
    )
    print(
        f"Plan: {budget.samples} samples ({args.suite}) x {budget.epochs} epochs on {args.model}\n"
        f"  worst case: {budget.max_model_calls} model calls "
        f"({budget.max_http_requests_for(args.model)} HTTP requests with retries), "
        f"{budget.max_tokens} tokens"
    )
    if args.seed is not None and args.epochs > 1:
        # The same seed is sent for every epoch, so epochs could be identical replays:
        # that hides exactly the run-to-run variance AgentCheck exists to measure.
        print("REFUSED: --seed with --epochs > 1 would repeat one sample path.", file=sys.stderr)
        return 2
    if args.tools != "live" and not args.cassette:
        print(f"REFUSED: --tools {args.tools} needs --cassette PATH.", file=sys.stderr)
        return 2
    try:
        check_budget(budget, args.max_calls, args.max_tokens)
    except BudgetExceededError as e:
        print(f"REFUSED: {e}. Nothing was sent.", file=sys.stderr)
        return 2

    log = run_capped(
        args.model,
        budget,
        log_dir=args.log_dir,
        seed=args.seed,
        tools=args.tools,
        cassette=args.cassette,
        suite=args.suite,
    )
    return report(log, budget)


if __name__ == "__main__":
    sys.exit(main())
