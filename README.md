# AgentCheck

[![CI](https://github.com/princemittalr/agentcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/princemittalr/agentcheck/actions/workflows/ci.yml)

AgentCheck is a statistical decision layer for LLM agent evaluations, built on
[Inspect](https://inspect.aisi.org.uk/). It is not a new eval framework. Given eval logs
for a baseline and a candidate agent, it answers one question: **regression, improvement,
or inconclusive**, and if inconclusive, roughly how many more runs are needed to decide.

> **Status:** feature-complete. Calibrated on synthetic pools and on two real pools from a
> finished 60 × 5 run. The remaining work is real 120-question pools, hand labels for the
> judge and the upstream issues, listed with budgets in [docs/RUNBOOK.md](docs/RUNBOOK.md). Every number below comes from a recorded run; see
> [PROGRESS.md](PROGRESS.md).

## Results at a glance

| Target | Measured |
|---|---|
| A/A false alarms <= 5% at alpha 0.05 | Met in every setting tested: 6 synthetic pools; both real qwen3.8-27b pools (0/1000 near the ceiling; 0.028-0.035 in the noisy regime, upper CI bounds <= 0.048); <= 0.050 with unequal epoch counts |
| >= 80% detection of a 10-point drop | Not reachable with 60 questions (best 0.72). 120-question designs reach it: 0.910 [0.872, 0.937] at 120 x 1 (real pool, pass rate 0.98) and 0.897 [0.857, 0.926] at 120 x 5 (real pool, pass rate 0.70). These resample the 60 real questions; real 120-question pools are pending |
| Detects real drift | The same model name on Groq, a month apart: REGRESSION, -0.281 [-0.342, -0.214], from tool calls the provider started rejecting (PROGRESS.md, "Drift") |
| Sequential stopping | 5 looks use about 32% fewer epochs on a real drop, with false alarms of 0.038 |

## Usage

```
agentcheck compare base.eval cand.eval
```

When inconclusive, it also estimates how many epochs per sample would detect a drop of
`--min-effect` (default 0.10) with 80% power, by simulating from the baseline log.

Prints the verdict (REGRESSION, IMPROVEMENT or INCONCLUSIVE), the pass-rate difference
with its confidence interval and p-value, and a per-category table with
Benjamini-Hochberg adjusted p-values. Exit code 1 on a regression, 0 otherwise, 2 on bad
input (unfinished log, different tasks or samples). `agentcheck summary [log]` summarises
one log.

## Running the task suite against a model

Put `GROQ_API_KEY=...` in `.env` (git-ignored), then:

```
python -m agentcheck.run --model groq/qwen/qwen3.8-27b --epochs 1 --max-calls 660 --max-tokens 960000
```

Add `--suite v4` for the 120-question suite (v3, the default, is the original 60).
The runner prints the worst-case number of model calls and tokens first and refuses to
start if either exceeds the caps. To summarise the newest log per category, with
samples that pass in some epochs but not others listed (an unfinished log is shown as
PARTIAL, with how many sample-epochs are done):

```
python -m agentcheck.summary
```

If a run is interrupted (for example by a rate limit), finish it without redoing the
completed samples; the budget check applies to what is left:

```
python -m agentcheck.run --resume logs/<interrupted>.eval --max-calls N --max-tokens N
python -m agentcheck.run --resume-latest --model groq/qwen/qwen3.8-27b --epochs 5 --max-calls N --max-tokens N
```

`--resume-latest` finds the newest log in `--log-dir` for that model, epoch count and
`--suite` (each resume writes a new log holding everything finished so far) and does
nothing if that run has already finished.

### Sequential comparisons (stop early)

Plan K looks, run one batch of epochs per look, and compare after each batch:

```
agentcheck compare base1.eval cand1.eval --looks 3 --look 1
agentcheck compare base1.eval cand1.eval --baseline-also base2.eval --candidate-also cand2.eval --looks 3 --look 2
```

Each look tests at its share of alpha (O'Brien-Fleming-type spending), so stopping at the
first significant look keeps the overall false-alarm rate at alpha. Pooled logs on one
side must cover the same samples.

### Calibration

```
agentcheck calibrate logs\a.eval logs\b.eval --epochs 1      # pool of one agent's logged epochs
agentcheck calibrate --synthetic --mean 0.8 --epochs 5           # synthetic pool
```

Simulates many baseline/candidate pairs by resampling a pool of logged epochs (samples
stay the unit). `--partial` also accepts unfinished pool logs and uses their finished
epochs; every sample still needs at least 2. Reports the A/A false-alarm rate and the detection rate for an injected
pass-rate drop (default 10 points), each with a 95% Wilson interval.

### Power: how many samples and epochs

```
agentcheck power logs\a.eval --samples 60,120,240 --epochs 1,3,5,10
```

Simulates the detection rate of an injected drop (default 10 points) for each suite size
and epoch count, and names the cheapest design whose 95% interval is entirely above 80%.
Larger suites are simulated by resampling the pool's samples, i.e. new questions as hard
as the existing ones on average.

### Judge calibration

```
agentcheck judge graded.eval --other second.eval --model groq/openai/gpt-oss-120b --max-calls N --max-tokens N
```

Asks a judge model whether each final reply in `graded.eval` matches the reference and
reports Cohen's kappa against the deterministic scorer. With `--other`, it also shows the
judge pairs of replies (one right, one wrong) in both orders and tests for position bias.
The exact number of judge calls and a worst-case token bound are printed and checked
against the caps before anything is sent.

Measured once (gpt-oss-120b judging gpt-oss-20b on v3): kappa 0.933, 95% CI [0.841, 1.000];
2 lenient errors in 60; no position bias in 32 pairs. See PROGRESS.md.

### Hand labels (the reference for scorer and judge)

```
agentcheck labels export logs\*.eval --out data\hand-labels --n 200
agentcheck labels score data\hand-labels
agentcheck labels score data\hand-labels --judge-model groq/openai/gpt-oss-120b --max-calls 200 --max-tokens 260000
```

`export` writes `labels.csv` with question, reference answer and reply for each item,
and keeps the scorer's verdicts in a separate `key.json`, so the labelling is blind. Fill
the `label` column with CORRECT or INCORRECT. `score` reports Cohen's kappa of the
deterministic scorer against your labels, and with `--judge-model`, of the judge against
your labels, listing every disagreement by item.

### GitHub Action

```yaml
- uses: princemittalr/agentcheck@main
  with:
    baseline: evals/baseline.eval
    candidate: evals/candidate.eval
    args: --alpha 0.05            # any other `agentcheck compare` options
```

Runs `agentcheck compare`, writes the report to the job summary, sets the `verdict`
output, and fails the step on a regression (an inconclusive result passes). The action
does not run your agent: produce the two logs in earlier steps. Full example:
`examples/agentcheck-gate.yml`. To try it offline, `python -m agentcheck.demo DIR --name a`
writes a mockllm log (`--wrong N` breaks N questions).

### Recording and replaying tool calls

```
python -m agentcheck.run --model M --tools record --cassette tape.json --max-calls N --max-tokens N
python -m agentcheck.run --model M --tools replay --cassette tape.json --max-calls N --max-tokens N
```

`record` calls the real tools and stores each result (or tool error) under the tool name
and arguments; the first result for a call wins. `replay` answers from the cassette only
and never calls the tool; a call that was not recorded fails the run instead of being
guessed. Use it so baseline and candidate see identical tool outputs, and a tool that
changes between runs (a live API, a clock) is not mistaken for an agent regression.

## How it works

1. Run the task suite in Inspect with one or more epochs per sample.
2. Pair per-sample results from the baseline and candidate logs.
3. Decide with a paired test (exact McNemar for one epoch, sign-flip permutation for
   several, stratified permutation if the epoch counts differ), report a paired cluster-bootstrap interval, and explain by category
   (Benjamini–Hochberg).
4. When inconclusive, estimate by simulation how many more epochs are needed; optionally
   stop early with planned sequential looks.

The full write-up, with calibration and power results: [docs/WRITEUP.md](docs/WRITEUP.md).

## Statistical assumptions

- **Samples are independent units; epochs are not.** Epochs of one sample share its
  difficulty, so they are averaged per sample and never resampled on their own.
- **Pairing.** Baseline and candidate must run the same samples; anything else is refused.
- **One epoch: exact McNemar** on discordant pairs. Exact, but discrete: with 5 or fewer
  discordant samples no result can reach p < 0.05, so small changes are inconclusive.
- **Several epochs: paired sign-flip permutation test** on per-sample differences, exact
  under exchangeability (A/A false alarms <= alpha at any sample count). If the two sides
  have different epoch counts, a stratified permutation test re-splits each sample's
  pooled epochs between them instead, because a difference of means over unequal counts
  is not symmetric and sign flipping would lose its guarantee. The reported
  interval is a paired cluster bootstrap (percentile, 10,000 resamples), which can
  under-cover with few samples; it is descriptive and does not decide the verdict.
- **Sequential looks** spend alpha with the Lan-DeMets O'Brien-Fleming function and test
  each look at its increment; by the union bound this is valid for any correlation between
  looks, at some cost in power versus exact group-sequential boundaries. Looks must be
  planned in advance; adding unplanned looks breaks the guarantee.
- **Per-category tests** are Benjamini-Hochberg adjusted (valid for independent or
  positively dependent tests). With 6-8 samples per category they have little power; they
  explain where a change happened and never change the verdict.
- **Single pass rates** use the Wilson score interval.
- A significant result is evidence of a change in this suite, not in general capability.

## How it's tested

- Unit tests with pytest; property-based tests with Hypothesis.
- Statistics implementations are checked against SciPy/statsmodels on random inputs and
  against textbook examples.
- Calibration (`agentcheck calibrate`): A/A comparisons for the false-alarm rate and
  injected drops for the detection rate, simulated by resampling a fixed pool of logged
  epochs. The resampling treats each sample's pooled pass rate as its true rate, so it
  cannot reveal drift the pool never saw (provider changes, new failure modes).

## Limitations

- A comparison only holds if the baseline and candidate ran under the same conditions.
  Providers change what they serve behind a model name. Measured here: qwen3.8-27b on Groq
  went from 0 rejected tool calls in October to 30% of sample-epochs in December, which
  `compare` reports as a significant regression. Run the baseline and candidate close
  together. `compare` cannot tell provider drift from an agent change.
- The task suite is synthetic warehouse questions in 8 categories: v3 has 60, v4 adds 60 more
  (120) on the same catalog because 60 samples cannot reliably detect a 10-point drop
  (see PROGRESS.md, power results).
- False-alarm and detection rates are measured on synthetic pools and on two real pools,
  both from one model (qwen3.8-27b) on one 60-question suite, one per provider regime.
  The 120- and 240-question rows resample those 60 questions; real 120-question pools are
  still to be run (docs/RUNBOOK.md).
- The LLM judge was calibrated once against the deterministic scorer (one judge, one graded
  model, 60 replies). It is not part of the verdict. The hand-labelled reference set is
  exported (`data/hand-labels/`) but not yet labelled.
- The GitHub Action needs both logs in the workspace; it does not run evals or cache
  baselines, and it is tested only on ubuntu-latest.
- "How many more runs" (printed when inconclusive) needs a baseline with at least 2 epochs per sample, and only varies epochs at the current suite size; it is a simulation on the baseline's own outcomes, so it inherits that log's noise.
- Record/replay covers tools with scalar results (text, numbers, booleans) keyed on exact
  arguments. An agent that calls a tool with arguments never recorded fails in replay mode;
  re-record when the suite or the tools change.
- Groq's free tier limits a model to about 125 sample-epochs a day on this suite.

## Project layout

```
src/agentcheck/
  compare.py      verdict, intervals, per-category table
  stats/          Wilson, exact McNemar, cluster bootstrap, sign-flip and stratified
                  permutation, Benjamini-Hochberg, alpha spending, Cohen's kappa
  calibrate.py    A/A and injected-drop calibration by pool resampling
  power.py        power grid and "more epochs" advice
  judge.py        LLM-judge calibration;  labels.py  hand labels
  run.py          capped runner (budget check, resume, record/replay)
  tasks/          the warehouse inventory suite (v3: 60 questions, v4: 120)
docs/             WRITEUP.md (the write-up), RUNBOOK.md (remaining runs), upstream/
data/hand-labels/ blind labelling sheet
```

## Development

```
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -e ".[dev,groq]"
ruff check . ; ruff format --check . ; mypy ; pytest
```

## License

MIT, see [LICENSE](LICENSE).
