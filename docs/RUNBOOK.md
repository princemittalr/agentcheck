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
Rerun the same command the next day to continue.

Do not commit `logs\`. Record numbers in PROGRESS.md only from output you have seen.

## 1. Finish M1: qwen3.8-27b, v3, 60 x 5 (140 sample-epochs left)

Worst case: 1,540 calls and 2,240,000 tokens. Expected: about 220,000 tokens, so 2 days.

```powershell
python -m agentcheck.run --resume-latest --model groq/qwen/qwen3.8-27b --epochs 5 --max-calls 1540 --max-tokens 2240000
python -m agentcheck.summary
```

Repeat daily until `summary` no longer prints a `PARTIAL:` line. Then record the summary
in PROGRESS.md (M1 step 5) and close M1.

## 2. M5 step 3: real pool, qwen3.8-27b 60 x 5 (no model calls)

```powershell
$q5 = python -c "from pathlib import Path; from agentcheck.run import latest_run; print(latest_run(Path('logs'), 'groq/qwen/qwen3.8-27b', 5, 'v3'))"
agentcheck calibrate $q5 --epochs 1
agentcheck calibrate $q5 --epochs 5
agentcheck calibrate $q5 --epochs 5 --looks 5
agentcheck power $q5 --samples 60,120,240 --epochs 1,3,5,10
```

These replace the provisional step 3a numbers in PROGRESS.md and docs/WRITEUP.md.

## 3. M5 step 4: real pool, gpt-oss-20b, v3, 60 x 2 (the noisy regime)

Worst case: 1,320 calls and 1,920,000 tokens. Expected: about 150,000 tokens. gpt-oss-20b
is limited to 8,000 tokens per minute, so the run is slow but fits in a day.

```powershell
python -m agentcheck.run --model groq/openai/gpt-oss-20b --epochs 2 --max-calls 1320 --max-tokens 1920000
$g2 = python -c "from pathlib import Path; from agentcheck.run import latest_run; print(latest_run(Path('logs'), 'groq/openai/gpt-oss-20b', 2, 'v3'))"
agentcheck calibrate $g2 --epochs 1
agentcheck calibrate $g2 --epochs 2
agentcheck power $g2 --samples 60,120,240 --epochs 1,2,3,5
```

Do not pool the two existing 60 x 1 gpt-oss-20b logs as "2 epochs". The 2026-10-29 log
is a zero-work resume of the 2026-10-28 run, so both contain the same epoch.

## 4. Suite v4 pools: 120 x 2 per model (the design the power analysis points to)

Worst case per model: 2,640 calls and 3,840,000 tokens. Expected: about 380,000 tokens
for qwen (2 days) and 300,000 for gpt-oss-20b.

```powershell
python -m agentcheck.run --model groq/qwen/qwen3.8-27b --epochs 2 --suite v4 --max-calls 2640 --max-tokens 3840000
# on later days, until finished:
python -m agentcheck.run --resume-latest --model groq/qwen/qwen3.8-27b --epochs 2 --suite v4 --max-calls 2640 --max-tokens 3840000
```

Repeat with `--model groq/openai/gpt-oss-20b`. Then run `agentcheck calibrate LOG --epochs 2`
and `agentcheck power LOG --samples 120,240 --epochs 1,2,3,5` on each finished log. This
is the measurement that can show the 80%-detection target met on real questions rather
than resampled ones.

## 5. M7: hand labels, then judge against them

1. Label `data\hand-labels\labels.csv`, following `data\hand-labels\README.md`.
2. Offline: `agentcheck labels score data\hand-labels` (kappa of the scorer against you).
3. Judge: exactly 200 calls, worst case 255,439 tokens.

```powershell
agentcheck labels score data\hand-labels --judge-model groq/openai/gpt-oss-120b --max-calls 200 --max-tokens 260000
```

Commit the filled-in `labels.csv`: it is the reference set.

## 6. M8: maintainer contact

Check the latest inspect_ai release for fixes, then post the issues drafted in
`docs/upstream/inspect-ai-issues.md`.

## 7. After the runs

Update the README status, PROGRESS.md, docs/WRITEUP.md and CHANGELOG.md with the
measured numbers, and tag `v0.1.0`.
