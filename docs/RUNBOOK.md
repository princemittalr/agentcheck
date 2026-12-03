# Runbook: the remaining model runs

Everything that can be done offline is done. The steps below call Groq and are the only
remaining work against the original brief. Run them in order, from the repository root,
in an activated venv:

```powershell
cd C:\Users\princ\agentcheck
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,groq]"     # once after pulling: version and metadata changed
```

The cost of every step is $0 on the Groq free tier. The worst-case bounds come from the
runner's own budget check. Expected tokens are extrapolated from earlier runs: qwen3.8-27b
used about 1,570 tokens per sample-epoch on v3, and gpt-oss-20b about 1,230. qwen's free
tier allows 200,000 tokens per day, so a run that needs more stops on the daily limit.
Rerun the same command the next day to continue (`--resume-latest`).

Do not commit `logs\`. Record numbers in PROGRESS.md only from output you have seen.

## Done (2026-12-03)

- M1: the qwen3.8-27b v3 60 × 5 run finished (255/300).
- M5: real pools, one per provider regime, from that log:
  `agentcheck calibrate LOG --until 2026-10-31 ...` and `--since 2026-12-01 ...`. Results
  are in PROGRESS.md. The December regime (pass rate 0.70) is the noisy real pool that
  gpt-oss-20b was going to provide. A gpt-oss-20b 60 × 2 pool is now optional: same model
  `--epochs 2`, worst case 1,320 calls and 1,920,000 tokens. Do not pool the two existing
  60 × 1 gpt-oss-20b logs as 2 epochs, because the 2026-10-29 log is a zero-work resume of
  the 2026-10-28 run.

Rule from the drift finding: run each pool, and each baseline and candidate you compare, in
one sitting. If a run is resumed on a later day, use `--since/--until` to keep periods
apart and check with `agentcheck summary` whether the model-output errors changed.

## 1. Suite v4 pools: 120 x 2 per model (the design the power analysis points to)

Worst case per model: 2,640 calls and 3,840,000 tokens. Expected: about 380,000 tokens
for qwen (2 days) and 300,000 for gpt-oss-20b. A qwen run that spans 2 days should be
checked for drift before it is pooled: compare the two days with `--since/--until`.

```powershell
python -m agentcheck.run --model groq/qwen/qwen3.8-27b --epochs 2 --suite v4 --max-calls 2640 --max-tokens 3840000
# on later days, until finished:
python -m agentcheck.run --resume-latest --model groq/qwen/qwen3.8-27b --epochs 2 --suite v4 --max-calls 2640 --max-tokens 3840000
```

Repeat with `--model groq/openai/gpt-oss-20b`. Then run `agentcheck calibrate LOG --epochs 2`
and `agentcheck power LOG --samples 120,240 --epochs 1,2,3,5` on each finished log. This
is the measurement that can show the 80%-detection target met on real questions rather
than resampled ones.

## 2. M7: hand labels, then judge against them

1. Label `data\hand-labels\labels.csv`, following `data\hand-labels\README.md`.
2. Offline: `agentcheck labels score data\hand-labels` (kappa of the scorer against you).
3. Judge: exactly 200 calls, worst case 255,439 tokens.

```powershell
agentcheck labels score data\hand-labels --judge-model groq/openai/gpt-oss-120b --max-calls 200 --max-tokens 260000
```

Commit the filled-in `labels.csv`: it is the reference set.

## 3. M8: maintainer contact

Check the latest inspect_ai release for fixes, then post the issues drafted in
`docs/upstream/inspect-ai-issues.md`.

## 4. After the runs

Update the README status, PROGRESS.md, docs/WRITEUP.md and CHANGELOG.md with the
measured numbers, and tag `v0.1.0`.
