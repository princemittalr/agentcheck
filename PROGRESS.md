# AgentCheck progress

Last updated: 2026-12-03

## Milestone status

| Milestone | Description | Status |
|---|---|---|
| M0 | Repo scaffold: pyproject, ruff, mypy, pytest, CI, README, PROGRESS | Done (2026-10-22) |
| M1 | Inspect task suite, 30+ samples, epochs >= 5 | Done (2026-12-03): v3 60 x 5 on qwen3.8-27b, 255/300 (0.850), 41 sample-epochs scored wrong for Groq `tool_use_failed`; run spans two provider regimes (see "Drift") |
| M2 | Statistics core, verified against SciPy/statsmodels | Done (2026-10-28): Wilson, exact McNemar, cluster bootstrap, Benjamini-Hochberg; power/sequential in M6, kappa in M7 |
| M3 | Log reader and `agentcheck compare` | Done (2026-10-28): first real verdict recorded |
| M4 | Tool record/replay | Done (2026-10-28, efcd2f3): cassette record/replay, runner `--tools/--cassette` |
| M5 | Calibration benchmark (A/A and injected regressions) | Done for v3 (2026-12-03): synthetic pools plus two real pools (qwen3.8-27b October, pass rate 0.983; December, 0.703): A/A false alarms <= 0.05 everywhere; 80% detection needs 120 questions. Open: real 120-question pools (v4) |
| M6 | Power analysis and sequential stopping | Done (2026-10-28, 49e89cc): power grid, more-runs advice, sequential looks |
| M7 | LLM-judge calibration (kappa, position bias) | Judge vs scorer done (2026-10-28, 28bb777): gpt-oss-120b kappa 0.933 [0.841, 1.000], no position bias in 32 pairs. Hand-labelled reference: tooling and a 200-reply blind sheet ready (M9); labels pending (MNV) |
| M8 | GitHub Action and write-up | Done (2026-10-28): action (f64987c, CI green incl. self-test), docs/WRITEUP.md |
| M9 | Review and hardening (full code review, offline fixes) | In progress (2026-12-03) |

### M0 steps
- [x] Step 1: local scaffold (pyproject, ruff, mypy, pytest, README, PROGRESS), verified on Windows / Python 3.14.8
- [x] Step 2: GitHub repo created and pushed (princemittalr/agentcheck); CI workflow added
- [x] CI verified 2026-10-22: green on main (e7cd0ac); all 3 jobs red on a branch with a deliberately failing test (6474fc7, branch deleted)

### M1 steps
- [x] Step 1: inventory lookup task (5 samples, 1 tool, numeric-match scorer) with offline mockllm tests; verified on Windows (8 passed; mockllm demo 5 samples, accuracy 0.000 as expected)
- [x] Step 2: capped runner (`python -m agentcheck.run`), first real Groq run (steps 1 and 2 landed together in commit e7ca6c4)
- [ ] Step 3: 36-sample suite (5 categories, 2 tools, ANSWER-line scorer); 1-epoch difficulty check
- [x] Step 3 difficulty check on 3 models (see results); gpt-oss-20b dominated by Groq parse errors, the other two at ceiling
- [x] Step 4: suite v3, 60 samples (3 harder categories, reorder-level tool); difficulty check on qwen3.8-27b: 58/60
- [x] Step 5: `agentcheck.summary` log reader; 60 x 5 epoch run on qwen3.8-27b finished 2026-12-03 after daily resumes: **255/300 (0.850)**, 41 model-output errors (all Groq `tool_use_failed`, all in December), no infrastructure errors left in the log. Final log `logs/2026-12-03T16-34-47-..._mKwattajyJxFUhD5ouz4hx.eval` (first file 2026-10-28T03-34-27). By category: most 34/40, orders 34/40, portfolio 33/40, reorder 33/40, single 29/30, total 34/40, unknown 23/30, value 35/40; 41 flaky samples, none always failing. The last resume: 47 model calls, 42,253 tokens (bounds 352 and 512,000), $0

### M2 steps (tests written first)
- [x] Step 1: `wilson_interval` (stats/intervals.py) against Newcombe (1998) Table I, closed forms at k=0 and k=n, and SciPy `binomtest(...).proportion_ci(method="wilson")` on random inputs
- [x] Step 2: `paired_counts` + exact McNemar (stats/mcnemar.py), checked by hand and against SciPy `binomtest(b, b+c, 0.5)`
- [x] Step 3: paired cluster bootstrap over samples for multi-epoch runs (stats/bootstrap.py), checked against SciPy's percentile bootstrap and normal theory
- [x] Step 4: Benjamini-Hochberg adjusted p-values and rejections (stats/multiple.py), checked against SciPy `false_discovery_control`

### M3 steps
- [x] Step 1: `agentcheck compare` (verdict, CI, p-value, per-category BH table), `agentcheck` console script, bootstrap p-value; tested on mockllm logs (A/A inconclusive, 8 broken samples flagged as regression)
- [x] Step 2: first real comparison (qwen3.8-27b vs gpt-oss-20b on suite v3, 60 x 1): REGRESSION, exit code 1

### M4 steps
- [x] Step 1: `agentcheck.replay` (Cassette, `recorded` wrapper via Inspect `ToolDef`), task args `tools`/`cassette`, runner flags; tested standalone and inside real Inspect evals (replay serves an edited cassette value; a replay miss makes the run status `error`)

### M5 steps
- [x] Step 1: `agentcheck calibrate` (pool resampling, A/A false alarms, injected sample-level drop, Wilson CIs), synthetic Beta pools, `decide()` fast path proven equal to `compare_records`
- [x] Step 2a: synthetic results with the bootstrap verdict (below): multi-epoch A/A false alarms 0.054 and 0.060, over target
- [x] Step 2b: rerun with the sign-flip permutation verdict (775a340): all A/A false-alarm rates <= 0.05; detection 0.55-0.72 at 5 epochs, below the 0.80 target
- [x] Step 3a (provisional, M9): real pool from qwen3.8-27b's finished epochs so far: the v3 60 x 1 run (2026-10-22) plus the 160 finished sample-epochs of the interrupted 60 x 5 run, 220 sample-epochs, 3-4 per sample; results below
- [x] Step 3: real pools from the finished qwen3.8-27b 60 x 5 log, one per provider regime (`--until 2026-10-31`, `--since 2026-12-01`); step 3a is superseded (it mixed a 2026-10-22 run into the pool). Results below
- [x] Step 4: noisy real regime: the December pool (pass rate 0.703) plays the role planned for gpt-oss-20b (0.43-0.6); a gpt-oss-20b pool (>= 2 epochs) remains optional
- [ ] Step 5: real 120-question pools on suite v4 (docs/RUNBOOK.md), the design power analysis points to

### M6 steps
- [x] Step 1: `agentcheck power` (detection over a samples x epochs grid, cheapest design whose 95% CI clears 80%); permutation test vectorised with NumPy (1981881)
- [x] Step 2: "how many more epochs" advice in `compare` when inconclusive (simulated from the baseline log; needs >= 2 epochs)
- [x] Step 2b: suite v4 (120 questions = v3 + 60 new on the same catalog), `--suite v4`; chosen by MNV 2026-10-28 after the power results
- [x] Step 3: sequential testing: O'Brien-Fleming-type alpha spending (`--looks/--look`), pooled logs per side (`--baseline-also/--candidate-also`), `calibrate --looks` reports epochs saved

### M7 steps
- [x] Step 1: Cohen's kappa with Fleiss-Cohen-Everitt SE (checked against statsmodels), exact position-bias test, `agentcheck judge` (grades a log's replies against the deterministic scorer; pairwise position test against a second log; exact call count and token bound before sending)
- [x] Step 2: real judge run (gpt-oss-120b judging gpt-oss-20b's v3 replies, position test against qwen's); results below
- [x] Step 3 (M9): `agentcheck labels export/score`: blind labelling sheet from logged replies (scorer verdicts kept in a separate key file), kappa of the scorer vs the hand labels, and of a judge vs the hand labels with the same call/token caps
- [x] Step 3b: sheet exported to `data/hand-labels/` (200 replies, seed 0): 289 distinct non-empty replies were available in the logs, of which 8 scored wrong (all kept); 78 empty replies and 725 duplicates left out. Mix: qwen3.8-27b 140 (5 wrong), gpt-oss-20b 40 (3 wrong), gpt-oss-120b 20 (0 wrong)
- [ ] Step 4: MNV labels the sheet; record scorer-vs-human kappa (offline) and judge-vs-human kappa (gpt-oss-120b: exactly 200 calls, worst case 255,439 tokens, $0 on the free tier)

### M8 steps
- [x] Step 1 (f64987c, CI green on all 4 jobs including the action self-test): composite GitHub Action (`action.yml`: installs AgentCheck, runs `compare`, fails on regression, writes the job summary, `verdict` output); `compare --report`; offline demo logs (`python -m agentcheck.demo`); CI job running the action on an A/A pair (must pass) and a 12-broken candidate (must fail); example workflow in `examples/`
- [x] Step 2: write-up (docs/WRITEUP.md): design, calibration, power, sequential, judge results, what is not established
- [x] Step 3 (M9): maintainer contact prepared: both suppressed inspect_ai warnings reproduced offline and traced (unclosed receive stream in `hooks/_hooks.py` `start_sample_event_emitter`; tenacity `initial=` in `model/_retry.py`), with a verified repro script and two issue drafts in `docs/upstream/inspect-ai-issues.md`
- [ ] Step 4: MNV posts the issues (after checking the latest inspect_ai release), before any upstream PR

### M9 steps
- [x] Step 1: unequal epoch counts (e.g. 5-epoch baseline vs 1-epoch candidate) use a stratified permutation test; sign flipping is kept for equal counts, so all recorded calibration numbers stay valid
- [x] Step 2: `agentcheck compare` exits 2 (not 1) on a missing or unreadable log and on an invalid `--alpha`/`--fdr`; before, a missing file crashed with exit code 1, which a CI gate reads as REGRESSION
- [x] Step 3: `agentcheck summary` shows unfinished logs as PARTIAL with progress (finished / planned sample-epochs) instead of refusing them, so the daily M1 resume can be checked; `calibrate --partial` and `power --partial` build pools from unfinished logs; `--resume` counts planned sample-epochs from the log's own sample selection
- [x] Step 4: `run --resume-latest` picks the newest log for a model, epoch count and suite by creation time (replaces the hand-written PowerShell one-liner; "newest file in logs" once picked another model's finished run)
- [x] Step 5: MIT license, package metadata (authors, URLs, classifiers), version 0.1.0 and CHANGELOG.md
- [x] Step 6: README status and results summary refreshed; docs/RUNBOOK.md lists every remaining model run with its exact command, worst-case budget and expected tokens
- [x] Step 7: Groq 400 `tool_use_failed` is scored as a wrong answer like `output_parse_failed`. The 2026-12-03 M1 resume stopped on it before finishing any new sample-epoch: qwen3.8-27b called a non-existent tool `loopback_history` on a `total` question. That is the model's output, not an infrastructure failure, so stopping the run (and later dropping the sample) would bias the pass rate upward. Also: the `--resume-latest` test compared path strings and failed on Windows (Inspect joins log paths with "/")
- [x] Step 8: Groq rate limits are retried by the Groq SDK client (40 retries) because inspect_ai 0.3.283 never retries them itself (root cause traced and reproduced offline; see the corrected max_retries decision). CI installs the `groq` extra so the regression test runs there
- [x] Step 9: drift check, October vs December epochs of the same qwen3.8-27b run (results below)
- [x] Step 10: resume reports count only the resumed part against its bounds (a resume printed 530 calls against a bound of 352 while making 47); `calibrate/power --since/--until` pool one period; Hypothesis found a float edge in the stratified-permutation test reference (fixed, pinned); M1 closed, M5 real pools recorded

## Key design decisions

- **src/ layout**: tests run against the installed package, not the working directory, so packaging mistakes surface early.
- **hatchling build backend**: minimal config, standard PEP 621 metadata; >= 1.27 for the PEP 639 `license = "MIT"` expression (M9).
- **mypy strict on src and tests**: statistics code mixes counts and floats; types catch that class of bug cheaply.
- **pytest `filterwarnings = error`**: a warning (e.g. a NumPy divide-by-zero) fails the test instead of being swallowed.
- **ruff `BLE` rule**: forbids blind `except Exception`, the swallowed-exception problem from agentlens.
- **Runtime deps added only when first needed**: keeps each step's install small and each dependency justified.
- **CI matrix: Ubuntu 3.11 + 3.14, Windows 3.14**: oldest supported version, dev version, and the OS the code is written on.
- **CI runs on every push to any branch**: a broken branch is visible before a PR exists.
- **Model provider: Groq free tier**: chosen by MNV; current rate limits to be checked on Groq's own page before the first run in M1.
- **Python 3.14 locally, `requires-python >= 3.11`**: wheels for inspect_ai, numpy and scipy exist for 3.14 on Windows (checked 2026-10-22); CI also tests 3.11.
- **inspect-ai pinned `>=0.3.283,<0.4`**: API details were read from the installed 0.3.283 source; upgrades must be deliberate.
- **Offline tests via Inspect's `mockllm` with scripted outputs and explicit token usage**: zero cost, deterministic, and no tiktoken download in CI.
- **Deterministic scoring via a final `ANSWER: <value>` line** (replaced `match(numeric=True)` in M1 step 3): works for numbers, SKUs and UNKNOWN; last ANSWER line wins; normalisation ignores case, `$`, commas, markdown and trailing `.0` only. No LLM judge in the pass/fail path.
- **Five difficulty categories (single/value/total/most/unknown)**: a suite every model aces (ceiling effect) can't show a regression; `unknown` uses near-miss SKUs to test refusing to guess.
- **Targets checked by hand in tests**, not only recomputed by the code that builds them.
- **message_limit raised 8 -> 16 -> 24** for multi-lookup questions: worst case 11 calls per sample.
- **GitHub Action is a composite action** (M8): no Docker image to build or publish; it installs the package from the action's own checkout, so the action and the CLI cannot drift. Exit code 1 (regression) fails the step; inconclusive passes, because "not enough evidence" is not a failure, and the job summary shows the more-runs advice.
- **Action self-test in CI on mockllm logs**: proves the action wiring (pass on A/A, fail on a broken candidate) with no API key and no cost.
- **Primary model: `groq/qwen/qwen3.8-27b`**: 0 output errors and fewest calls of the 3 tool-calling models on MNV's key; gpt-oss-20b's 13/36 parse failures would swamp a 10-point regression.
- **gpt-oss-20b kept as a candidate "weaker model" regression for M5**: its failures are real failures of that agent stack.
- **Suite v3 adds harder categories (reorder, portfolio, orders)**: at 100% baseline, A/A tests are vacuous (no discordant pairs, so a false alarm is impossible) and nothing can register as an improvement.
- **Keep qwen3.8-27b primary despite 0.967 on v3**: rather than escalating task difficulty indefinitely (more tokens per run on a free tier), M5 will calibrate in two regimes: qwen (high pass rate, few flaky samples) and gpt-oss-20b (about 0.6, many flaky samples). Revisit if the 5-epoch run shows no flaky samples at all.
- **Epochs are repeated attempts on the same sample, not new samples**: 60 x 5 = 300 trials but only 60 independent units; the statistics must treat epochs as clustered within samples (M2/M3).
- **`agentcheck.summary` is descriptive only**: counts, rates, flaky and always-failing samples; no inference, so it isn't part of the statistics core. It shows unfinished logs, marked PARTIAL with their progress (M9); `compare` still refuses them, because the samples a run had not reached, or that errored, are not a random subset.
- **Partial pools only behind an explicit flag** (`calibrate/power --partial`, M9): a pool only estimates each sample's pass rate, so finished epochs of an interrupted run are usable when every sample keeps >= 2 epochs, but results must say so.
- **Tasks registered via an `inspect_ai` entry point (`agentcheck._registry`)**: Inspect can only resume (`eval_retry`) tasks it can find by package name.
- **`--resume LOG` in the runner, with the same budget check**: resuming keeps finished samples instead of paying for them twice; the bound is computed for the remaining sample-epochs.
- **The runner loads `.env` itself** (python-dotenv, never overriding real env vars): Inspect loads it in `eval()` but not in `eval_retry()`.
- **Free-tier daily budget shapes the plan**: qwen3.8-27b allows 200,000 tokens/day (about 125 sample-epochs of suite v3). Long runs are resumed across days, and M5's calibration must resample from a fixed pool of logged epochs rather than make thousands of fresh runs.
- **max_retries 8 -> 40**: qwen3.8-27b's free-tier limit is 1,000 output tokens per minute and 8 retries ran out; rejected requests cost nothing. **Correction (M9, 2026-12-03): on Groq this setting never took effect.** inspect_ai 0.3.283 hands its retry check a `ModelGenerateError` that the Groq provider's classifier does not recognise, so Inspect never retries a Groq 429. The only retries were the Groq SDK's own 2 (all 449 model calls on 2026-12-03 show 1 or 2 retries, never more), and the run stopped on an output-tokens/minute 429. The runner now passes `max_retries=40` to the Groq SDK client through `model_args` (fresh runs, resumes of older logs, judge and labels), whose own loop honours `retry-after`. Reproduced and tested offline against a local server returning 429s (`tests/test_groq_retries.py`); upstream draft: docs/upstream/inspect-ai-issues.md, issue 3.
- **`--seed` refused with `--epochs > 1`**: the same seed goes to every epoch, which could replay identical outputs and hide the run-to-run variance we're measuring.
- **Fictional tool data**: the model can only answer by calling the tool, so the task measures tool use, not memorised facts.
- **`ToolError` for bad tool input, nothing else caught**: the model sees a recoverable error; real bugs still fail the sample loudly.
- **Two narrow pytest warning ignores for inspect_ai internals** (tenacity deprecation, unclosed anyio stream): exact-message filters, everything else still errors.
- **`groq` as an optional extra (with `openai`)**: CI and tests never need a provider SDK or a key; inspect_ai's groq provider imports openai-SDK helpers, so both are needed.
- **First model: `groq/openai/gpt-oss-20b`**: smallest tool-calling chat model on MNV's Groq key (model list checked 2026-10-22).
- **Budget checked before sending**: worst-case calls = samples x epochs x ceil((message_limit - 2) / 2); the run is refused if that exceeds `--max-calls`. A test with an always-looping mock model hits the bound exactly.
- **`--max-calls` and `--max-tokens` are required flags**: no run without an explicit budget.
- **max_connections=1, max_retries=8** (was 2 and 3): the first 36-sample run hit Groq's free-tier limit of 8,000 tokens per minute and gave up after 3 short retries. Sending one request at a time with longer backoff waits the window out; retries are counted in the printed HTTP-request bound.
- **Infrastructure errors fail the whole run (Inspect's default `fail_on_error`)**: silently dropping errored samples would bias pass rates, because the samples that error, the long multi-lookup ones, aren't random.
- **Model-output errors are scored as wrong answers** (Groq 400 `output_parse_failed`: the model emitted a tool call Groq couldn't parse; and, since 2026-12-03, Groq 400 `tool_use_failed`: the model's tool call failed validation, e.g. it called a tool that was never offered). It's the agent stack failing, so dropping it would hide exactly the kind of regression we want to catch, and retrying would condition on success and inflate the pass rate. Counted and printed separately by the runner.

- **Ownership changed 2026-10-28 (MNV's call)**: Claude writes the statistics core too, without explanations unless asked. Tests still come first and are never weakened.
- **Statistics core implemented by hand; SciPy is a test-only reference**: every formula must be explainable line by line, and SciPy (dev extra) checks it on random inputs. The package never imports SciPy at runtime.
- **Normal quantile from the stdlib (`statistics.NormalDist().inv_cdf`)**: no runtime dependency needed for z; matches SciPy's `norm.ppf` to about 1e-15.
- **Wilson score interval, not Wald, for pass rates**: Wald collapses to zero width at 0/n and n/n and overshoots [0, 1] near the ceiling (58/60 gives an upper bound of 1.012). Wilson stays inside [0, 1] and has near-nominal coverage at small n.
- **Exact bounds at the edges**: low is exactly 0.0 at k=0 and high exactly 1.0 at k=n, not a float rounding artefact such as -1e-17.

- **Exact McNemar (binomial on discordant pairs), not the chi-square version**: our discordant counts are small (often under 25), where the chi-square approximation is poor. With 5 or fewer discordant pairs no result can reach p < 0.05.
- **Two-sided p-value = min(1, 2 x lower tail)**: equals SciPy's method for p = 1/2 because the distribution is symmetric. Computed with exact integers, so no underflow or rounding at large n.
- **Runs must cover exactly the same samples**: pairing on different sample sets would silently compare different questions; mismatches are refused.
- **Exact McNemar for single-epoch runs; paired cluster bootstrap for multi-epoch runs**: with epochs, each sample is reduced to (candidate rate - baseline rate) and the samples are resampled, never the epochs. A test proves 5 copied epochs give exactly the same interval as 1.
- **Percentile bootstrap, 10,000 resamples, stdlib `random.Random(seed)`**: deterministic per seed, no NumPy at runtime. Percentile intervals can under-cover at small n; BCa is a possible upgrade if M5's calibration shows it.

- **Benjamini-Hochberg (FDR), not Bonferroni (FWER), across categories**: per-category verdicts are screening signals, so controlling the share of false flags is the right target and keeps power; valid for independent or positively dependent tests. Adjusted values are clamped to at least the raw p, because floating point can otherwise put them a hair below it (found by Hypothesis).

- **Verdict from one primary test; categories only explain**: McNemar for 1 epoch, cluster bootstrap otherwise. Per-category results never change the verdict, so splitting into categories cannot inflate false alarms on the headline.
- **Pass rate = mean over samples of per-sample rates**: each sample weighs the same whatever its epoch count.
- **Exit code 1 only for a regression**: inconclusive passes a CI gate; M6 adds "how many more runs". Input errors (missing, unreadable or unfinished logs, invalid options) are caught and exit 2, so a crash can never be read as a regression (M9: a missing file used to exit 1).
- **Bootstrap two-sided p-value = 2 x min(share of resampled means <= 0, share >= 0)**: consistent with the percentile interval, used for BH on multi-epoch runs.

- **Replay miss is an infrastructure error, not a wrong answer**: inventing a tool result, or scoring the sample as failed, would mix tool coverage into the agent's pass rate.
- **First recorded result wins (snapshot)**: a non-deterministic tool returns the same value to baseline and candidate, so differences come from the agent.
- **Cassette written atomically after every new entry**: free-tier runs get interrupted; a recording survives and resumes.
- **Cassette key = tool name + JSON of arguments with sorted keys**: argument order never matters; any other difference in arguments is a different call.
- **Tool wrapper keeps the tool's name, description and parameter schema**: the model sees exactly the same tool in all three modes (tested).

- **Calibration resamples a fixed pool of logged epochs** (free-tier token limits rule out thousands of fresh runs): per sample, simulated epochs are drawn with replacement from that sample's pooled outcomes. Plug-in assumption: the pooled rate is the true rate; a pool needs >= 2 epochs per sample or every simulated run is identical.
- **Injected regression = whole samples break** (every epoch fails) with probability drop / pool pass rate, so the expected drop is exactly `drop` (tested). This models "the change broke some questions", the common real case, rather than uniform noise.
- **A/A false alarm = any non-inconclusive verdict** (two-sided, both directions count); detection = REGRESSION verdicts only.
- **2,000 bootstrap resamples inside calibration** (10,000 in `compare`): the per-comparison p-value error is about 0.005 near 0.05, small next to the Wilson CI of a 1,000-rep rate estimate.

- **Multi-epoch verdict = paired sign-flip permutation test, not the bootstrap p-value** (changed after step 2a): under A/A the runs are exchangeable, so flipping signs of per-sample differences gives the exact null distribution and false alarms <= alpha at any n. Exact enumeration up to 16 non-zero differences, else Monte Carlo with the +1 correction (Phipson & Smyth 2010). On {-1, 0, +1} differences it equals exact McNemar (tested). The bootstrap still provides the reported interval.

- **Unequal epoch counts: stratified permutation test, not sign flipping** (M9): sign flipping needs each per-sample difference to be symmetric about 0 under the null, which holds only when both sides have the same number of epochs (the mean of 1 epoch minus the mean of 5 is skewed). Measured with sign flipping: A/A false alarms up to 0.057 (pool 0.6, 2 vs 5 epochs). The stratified test re-splits each sample's pooled epochs at random between the two sides (one hypergeometric draw per sample), which is exact under A/A for any epoch counts; samples are the strata. Monte Carlo with the +1 correction. Checked against exact enumeration (Hypothesis). Equal counts keep sign flipping, so recorded numbers are unchanged.

- **Power by simulation, not a closed formula**: injected regressions break whole samples, so the effect is concentrated and the realised drop varies run to run; normal-approximation formulas assume an evenly spread effect and overstate power at 60 samples. Bigger suites are simulated by resampling the pool's samples.
- **"Cheapest design" requires the whole 95% interval of the detection rate to clear the target**, not just the point estimate.
- **NumPy for the permutation sign matrix** (runtime dependency, already pulled in by inspect-ai): ~2.5 ms per 2,000-resample test at 480 samples versus ~0.5 s in pure Python. Exact-path results are unchanged; Monte Carlo p-values use a different random stream than commit 775a340, so recorded calibration numbers are tied to that commit.

- **Suite v4 = v3 + 60 new questions, v3 untouched** (MNV's decision after the power grid): v3 logs stay comparable (tested: v4's first 60 equal v3 exactly), the catalog and tools are unchanged so cassettes still apply, and no v4 question repeats a v3 one (tested). Mix: single 6, value 4 (only 4 unused SKUs remain), total 10, most 10, reorder 8, portfolio 8, orders 8 (with exact-stock and stock+1 boundaries), unknown 6.

- **Sequential = alpha spending + union bound, not exact group-sequential boundaries**: the exact boundaries need the joint distribution of the test statistics across looks, which the exact permutation/McNemar tests don't give in closed form; spending increments are valid for any dependence, and calibration measures the power cost.
- **Looks are equal batches of epochs** (information fraction = epochs used / planned): the sample set stays fixed, so every look compares the same questions.

- **Judge reference = the deterministic ANSWER-line scorer**: on this suite the truth is known, so the judge's agreement can be measured rather than assumed. Kappa, not raw accuracy, because a lenient judge on a mostly-correct log agrees often by chance (tested: "always CORRECT" gets kappa 0).
- **Position test only on informative pairs** (exactly one of the two replies correct), asked in both orders; first-position-wins-both vs second-position-wins-both is an exact sign test (McNemar).
- **Judge at temperature 0, 1,024 output tokens**: reasoning models spend tokens before the one-word verdict; unparseable verdicts are counted and excluded from kappa, never guessed.

- **Hand labels are the reference for both the scorer and the judge** (M9, closes the gap against the brief): the brief asked for ~200 replies labelled by MNV. The labeller sees question, reference answer and reply, never the scorer's verdict (kept in key.json), and the order is shuffled so wrong replies are not grouped.
- **The labelling sheet keeps every non-empty wrong reply and fills the rest with right ones** (seeded): on these logs wrong replies are rare (about 8 non-empty ones), so a random sample would contain almost none and kappa would be undefined or meaningless. The sheet is therefore enriched for errors; its kappa describes agreement on this mix, not on a typical run. Empty replies (provider parse failures) are left out because any grader gets them right; identical (question, reply) pairs count once.

## Measured results

Every number here comes from a pasted run output.

| Date | Suite | Model | Samples x epochs | Result | Calls / tokens | Cost |
|---|---|---|---|---|---|---|
| 2026-10-22 | inventory v1 (5 single-lookup samples) | groq/openai/gpt-oss-20b, seed 0 | 5 x 1 | 5/5 correct | 10 calls (bound 15), 2,553 tokens | $0 (free tier) |

Attempt 2026-10-22, 36 x 1: stopped by a rate-limit error (TPM 8,000) after 10 of 36 samples, 28 calls, 9,848 tokens. No accuracy recorded from a partial run.
Attempt 2026-10-22, 36 x 1 (after the rate-limit fix): stopped by Groq 400 `output_parse_failed` after 14 of 36 samples, 38 calls, 13,688 tokens. No accuracy recorded.

| 2026-10-22 | inventory v2 (36 samples) | groq/openai/gpt-oss-20b, seed 0 | 36 x 1 | 22/36 (0.611); 13 of the 14 failures were Groq `output_parse_failed` | 86 calls (bound 252), 31,204 tokens | $0 |
| 2026-10-22 | inventory v2 (36 samples) | groq/qwen/qwen3.8-27b, seed 0 | 36 x 1 | 36/36 (1.000); 0 output errors | 72 calls (bound 252), 41,951 tokens | $0 |
| 2026-10-22 | inventory v2 (36 samples) | groq/openai/gpt-oss-120b, seed 0 | 36 x 1 | 35/36 (0.972); 0 output errors | 111 calls (bound 252), 45,414 tokens | $0 |

| 2026-10-22 | inventory v3 (60 samples) | groq/qwen/qwen3.8-27b, seed 0 | 60 x 1 | 58/60 (0.967); 0 output errors | 120 calls (bound 660), 93,630 tokens, 16.5 min | $0 |

| 2026-10-28 | inventory v3 (60 samples) | groq/openai/gpt-oss-20b, seed 0 | 60 x 1 | 26/60 (0.433); 26 Groq `output_parse_failed` scored as wrong | 153 calls (bound 660), 73,609 tokens, 8.9 min | $0 |

First `agentcheck compare` (2026-10-28): baseline qwen3.8-27b v3 60 x 1 (0.967) vs candidate gpt-oss-20b v3 60 x 1 (0.433): **REGRESSION**, difference -0.533, 95% CI [-0.667, -0.400], exact McNemar p = 4.657e-10, exit code 1. BH-flagged categories (FDR 0.05): most (p_BH 0.0417), portfolio (0.0312), total (0.0312); reorder 0.0625 not flagged. Caveat: this compares two different models on runs 6 days apart, so it is a sanity check of the pipeline, not a calibration result; many of the 26 failures are provider parse errors.

Attempt 2026-10-28, v3 60 x 5 on qwen3.8-27b (no seed): stopped by the 1,000 output-tokens-per-minute limit after 93 of 300 sample-epochs, 187 calls, 142,553 tokens. Resumed 2026-10-28: stopped by the 200,000 tokens/day limit at 131 of 300 (264 calls, 204,469 tokens in the resumed part). To be resumed on later days.

### Calibration, synthetic pools (2026-10-28, 1,000 reps, alpha 0.05, 10-point drop, seed 0)

Verdict for multi-epoch runs = **percentile bootstrap p-value** (superseded, see decisions):

| Pool (Beta mean, spread) | Pool pass rate | Epochs/run | A/A false alarms (95% CI) | Detect -0.10 (95% CI) |
|---|---|---|---|---|
| 0.95, 1 | 0.963 | 1 (McNemar) | 0/1000 = 0.000 [0.000, 0.004] | 482/1000 = 0.482 [0.451, 0.513] |
| 0.95, 1 | 0.963 | 5 (bootstrap) | 31/1000 = 0.031 [0.022, 0.044] | 873/1000 = 0.873 [0.851, 0.892] |
| 0.8, 4 | 0.800 | 1 (McNemar) | 25/1000 = 0.025 [0.017, 0.037] | 211/1000 = 0.211 [0.187, 0.237] |
| 0.8, 4 | 0.800 | 5 (bootstrap) | **54/1000 = 0.054** [0.042, 0.070] | 666/1000 = 0.666 [0.636, 0.695] |
| 0.6, 4 | 0.563 | 1 (McNemar) | 29/1000 = 0.029 [0.020, 0.041] | 161/1000 = 0.161 [0.140, 0.185] |
| 0.6, 4 | 0.563 | 5 (bootstrap) | **60/1000 = 0.060** [0.047, 0.076] | 620/1000 = 0.620 [0.590, 0.650] |

Verdict for multi-epoch runs = **sign-flip permutation test** (current, commit 775a340); 1-epoch rows unchanged:

| Pool (Beta mean, spread) | Pool pass rate | Epochs/run | A/A false alarms (95% CI) | Detect -0.10 (95% CI) |
|---|---|---|---|---|
| 0.95, 1 | 0.963 | 5 (permutation) | 0/1000 = 0.000 [0.000, 0.004] | 723/1000 = 0.723 [0.694, 0.750] |
| 0.8, 4 | 0.800 | 5 (permutation) | 36/1000 = 0.036 [0.026, 0.049] | 586/1000 = 0.586 [0.555, 0.616] |
| 0.6, 4 | 0.563 | 5 (permutation) | 41/1000 = 0.041 [0.030, 0.055] | 552/1000 = 0.552 [0.521, 0.583] |

Status against the acceptance targets (synthetic pools): false alarms <= 5% is **met** in
all 6 settings. Detection >= 80% of a 10-point drop is **not met** with 60 samples at 1
or 5 epochs (best 0.723). M6 measures what sample count and epoch count reach it.

### Calibration, real pools, qwen3.8-27b on v3 60 x 5, one per provider regime (2026-12-03)

Log: `logs/2026-12-03T16-34-47-00-00_inventory-lookup_mKwattajyJxFUhD5ouz4hx.eval`. 1,000
reps, alpha 0.05, -0.10 drop, seed 0, 2,000 resamples; power 300 reps per cell. No model
calls, $0. Commands: `agentcheck calibrate LOG --until 2026-10-31 --epochs 1|5 [--looks 5]`,
`agentcheck power LOG --until 2026-10-31 --samples 60,120,240 --epochs 1,3,5,10`, and the
same with `--since 2026-12-01`.

| Pool | Epochs/run | A/A false alarms (95% CI) | Detect -0.10 (95% CI) |
|---|---|---|---|
| October: 160 epochs (2-3 per question), pass rate 0.983 | 1 | 0/1000 = 0.000 [0.000, 0.004] | 0.514 [0.483, 0.545] |
| | 5 | 0/1000 = 0.000 [0.000, 0.004] | 0.672 [0.642, 0.700] |
| | 5, 5 looks | 0/1000 = 0.000 [0.000, 0.004] | 0.500 [0.469, 0.531]; mean epochs 5.00 (A/A), 4.14 (drop) |
| December: 140 epochs (2-3 per question), pass rate 0.703 | 1 | 31/1000 = 0.031 [0.022, 0.044] | 0.192 [0.169, 0.218] |
| | 5 | 35/1000 = 0.035 [0.025, 0.048] | 0.554 [0.523, 0.585] |
| | 5, 5 looks | 28/1000 = 0.028 [0.019, 0.040] | 0.423 [0.393, 0.454]; mean epochs 4.97 (A/A), 4.49 (drop) |

Power (detection of -0.10; larger suites resample the 60 real questions):

| Pool | samples | 1 ep | 3 ep | 5 ep | 10 ep |
|---|---|---|---|---|---|
| October | 60 | 0.503 | 0.657 | 0.667 | 0.703 |
| | 120 | 0.910 | 1.000 | 0.990 | 0.983 |
| | 240 | 0.997 | 1.000 | 1.000 | 1.000 |
| December | 60 | 0.167 | 0.403 | 0.473 | 0.727 |
| | 120 | 0.397 | 0.753 | 0.897 | 0.960 |
| | 240 | 0.693 | 0.960 | 0.997 | 1.000 |

Cheapest design reaching 80% (whole 95% CI): October 120 x 1 (0.910 [0.872, 0.937]);
December 120 x 5 (0.897 [0.857, 0.926]).

Findings: (1) A/A false alarms stay <= 0.05 on both real pools, including the noisy
December regime (0.028-0.035), where the A/A check is not vacuous: 40 of 60 questions
are flaky there, against 2 in October.
(2) The real pools reproduce the synthetic results: October tracks synthetic (0.95, 1)
(detection 0.51 / 0.67 vs 0.48 / 0.72), December tracks synthetic (0.6-0.8, 4) (0.19 / 0.55
vs 0.16-0.21 / 0.55-0.59). (3) The 80% target is out of reach at 60 questions in both
regimes and reached at 120: x 1 epoch when the model is near the ceiling, x 5 when it is
noisy. Caveat: 120/240 rows resample 60 real questions; real v4 pools are the remaining
check.

### Drift: qwen3.8-27b on v3, October vs December (2026-12-03)

The finished 60 x 5 log (`logs/2026-12-03T16-34-47-..._mKwattajyJxFUhD5ouz4hx.eval`)
holds 160 sample-epochs run on 2026-10-28/29 and 140 run on 2026-12-03, and every one of
the 60 questions has epochs from both periods (2-3 each). First measured at 268/300 (108
December epochs); the numbers below are from the finished log. Same model name, prompts, tools, suite and code (apart from the M9 error
handling), so this is as close to a real A/A pair a month apart as the free tier allows.
No model calls (analysis of the log), $0.

| Period | Sample-epochs | Passed | Model-output errors |
|---|---|---|---|
| 2026-10-28/29 | 160 | 157 (0.981) | 0 |
| 2026-12-03 | 140 | 98 (0.700) | 41, all Groq 400 `tool_use_failed` |

The rejected tool calls are garbled generations (32 inspected at 268/300), not a stricter validator: invented
tool names (`look_up_stock` x7, `lookup_reorder.Fragment`, `locale`, `loopuotack_kstoock`,
`penetre`, ...) and malformed parameter tags. Without them, December passes 98/99 (0.990).

`compare_records(October epochs, December epochs)` (unequal epoch counts, so the
stratified permutation test; per-question rates 0.983 vs 0.703): **REGRESSION**,
difference -0.281, 95% CI [-0.342, -0.214], p = 0.0001 (the Monte Carlo floor at 10,000
re-splits). BH-flagged categories (FDR 0.05): most (-0.375, p_BH 0.012), total (-0.375,
0.012), value (-0.312, 0.028). Without the `tool_use_failed` epochs (all 60 questions keep
a December epoch, 99 in all): inconclusive, +0.011 [-0.011, 0.039], p = 0.67. (At 268/300:
-0.283 [-0.358, -0.208] and +0.003, p = 1.0.)

Findings: (1) the regression is entirely the provider's tool-call failures; answer
quality is unchanged. (2) The serving behind one model name changed between Oct 29 and
Dec 3, so a baseline recorded on one day and a candidate on another can differ for
reasons unrelated to the agent. Baseline and candidate should be run close together, and
`compare` cannot tell provider drift from an agent regression. (3) The 60 x 5 log mixes
two regimes, so epochs are not exchangeable across the whole log. Calibration pools must
come from one period: October (160 epochs) and December (140 epochs), each with >= 2 per
question, each on its own (`calibrate/power --since/--until`, M9). Pooling both would make every question
look flakier than it is in either period.

### Calibration, real pool (provisional), qwen3.8-27b on v3 (2026-12-03, commit 86fe295+)

Pool: `logs/2026-10-22T05-43-03-..._7QyxgbPrCKrRxSs2xASWgj.eval` (60 x 1, finished) and
`logs/2026-10-29T17-28-22-..._mKwattajyJxFUhD5ouz4hx.eval` (60 x 5, cancelled at 160/300
finished sample-epochs; every sample has 2 or 3), with `--partial`. 220 sample-epochs,
pass rate 0.979. 1,000 reps, alpha 0.05, -0.10 drop, seed 0, 2,000 resamples. No model
calls (resampling only), $0.

`agentcheck summary` on the 60 x 5 log so far: 157/160 (0.981); every category 1.000
except reorder 21/24 (0.875); 2 flaky samples (reorder-0 1/3, reorder-3 2/3); none always failing.

| Epochs/run | Test | A/A false alarms (95% CI) | Detect -0.10 (95% CI) |
|---|---|---|---|
| 1 | McNemar | 0/1000 = 0.000 [0.000, 0.004] | 502/1000 = 0.502 [0.471, 0.533] |
| 5 | permutation | 0/1000 = 0.000 [0.000, 0.004] | 709/1000 = 0.709 [0.680, 0.736] |
| 5, 5 sequential looks | permutation | 0/1000 = 0.000 [0.000, 0.004] | 534/1000 = 0.534 [0.503, 0.565]; mean epochs 5.00 (A/A), 4.11 (drop) |

Power on the same pool (300 reps per cell; larger suites resample the 60 questions):

| samples | 1 ep | 3 ep | 5 ep | 10 ep |
|---|---|---|---|---|
| 60 | 0.443 | 0.670 | 0.713 | 0.747 |
| 120 | 0.927 | 0.993 | 1.000 | 0.997 |
| 240 | 0.997 | 1.000 | 1.000 | 1.000 |

Cheapest design reaching 80%: 120 x 1 (0.927, 95% CI [0.891, 0.951]).

Findings: the real qwen pool behaves like the synthetic near-ceiling pool (0.95, 1): no
false alarms, detection 0.50 at 60 x 1 and 0.71 at 60 x 5 against 0.48 and 0.72
synthetic, and 120 samples reach the target. With only 2 flaky samples the A/A check is
close to vacuous: almost every simulated pair is identical. A meaningful real A/A
calibration needs the noisier gpt-oss-20b pool (step 4). Caveats: provisional (partial
pool), and the 120/240 rows are 60 real questions resampled, not v4's new questions.

### Unequal epoch counts, synthetic pools (2026-12-03, 60 samples, 1,000 A/A reps, alpha 0.05, 2,000 resamples)

Pool: synthetic Beta(mean, spread), 60 samples x 5 epochs, seed 0; simulation RNG seed 1.

| Pool (mean, spread) | Baseline / candidate epochs | Sign flip (before) | Stratified permutation (now) |
|---|---|---|---|
| 0.95, 1 | 1 / 5, 5 / 1, 2 / 5 | 0.000 [0.000, 0.004] each | not rerun (no false alarms possible to fix) |
| 0.8, 4 | 1 / 5 | 0.038 [0.028, 0.052] | 0.034 [0.024, 0.047] |
| 0.8, 4 | 5 / 1 | 0.036 [0.026, 0.049] | 0.028 [0.019, 0.040] |
| 0.8, 4 | 2 / 5 | 0.050 [0.038, 0.065] | 0.050 [0.038, 0.065] |
| 0.6, 4 | 1 / 5 | 0.043 [0.032, 0.057] | 0.038 [0.028, 0.052] |
| 0.6, 4 | 5 / 1 | 0.050 [0.038, 0.065] | 0.041 [0.030, 0.055] |
| 0.6, 4 | 2 / 5 | **0.057** [0.044, 0.073] | 0.044 [0.033, 0.059] |

Sign flipping was not badly off here, but nothing guaranteed it; the stratified test is
exact by construction and measured <= 0.05 in every setting.

### Power, synthetic pools (2026-10-28, commit 1981881, 300 reps per cell, alpha 0.05, -0.10 drop)

Detection rate by samples per run (rows) and epochs per sample (columns):

| Pool (mean, spread) | samples | 1 ep | 3 ep | 5 ep | 10 ep |
|---|---|---|---|---|---|
| 0.95, 1 | 60 | 0.487 | 0.663 | 0.707 | 0.777 |
| 0.95, 1 | 120 | 0.880 | 0.987 | 0.993 | 0.993 |
| 0.95, 1 | 240 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.8, 4 | 60 | 0.213 | 0.440 | 0.553 | 0.707 |
| 0.8, 4 | 120 | 0.437 | 0.797 | 0.940 | 0.970 |
| 0.8, 4 | 240 | 0.750 | 0.980 | 1.000 | 1.000 |
| 0.6, 4 | 60 | 0.180 | 0.453 | 0.513 | 0.797 |
| 0.6, 4 | 120 | 0.390 | 0.753 | 0.847 | 0.953 |
| 0.6, 4 | 240 | 0.667 | 0.987 | 0.997 | 1.000 |

Cheapest design whose 95% CI clears 80%: 120 x 1 (0.95 pool, 0.880 [0.838, 0.912]);
120 x 5 (0.8 pool, 0.940 [0.907, 0.962]); 120 x 5 (0.6 pool, 0.847 [0.802, 0.883]).

**Finding:** at 60 samples no tested epoch count (up to 10) reaches 80% with confidence; at
120 samples, 1-5 epochs do. Detection is limited mainly by the number of samples, because
a regression that breaks whole questions is only visible across questions; more epochs
mostly remove within-question noise. Consequence: the suite should grow to about 120
samples for the 10-point target.

### Sequential looks, synthetic pool (2026-10-28, commit 49e89cc, 120 samples, mean 0.8, spread 4, 5 epochs, 1,000 reps)

| Design | A/A false alarms (95% CI) | Detect -0.10 (95% CI) | Mean epochs used (A/A, drop) |
|---|---|---|---|
| fixed, 1 look | 52/1000 = 0.052 [0.040, 0.068] | 912/1000 = 0.912 [0.893, 0.928] | 5, 5 |
| sequential, 5 looks | 38/1000 = 0.038 [0.028, 0.052] | 856/1000 = 0.856 [0.833, 0.876] | 4.97, 3.42 |

Sequential looks cut the epochs spent on a real 10-point drop by about 32% (3.42 of 5)
for a 5.6-point loss in detection, and stay at or below the false-alarm target. The fixed
design's 0.052 is consistent with the nominal 5% (its CI contains 0.05): the permutation
test is exact, not conservative, so about 5% is what it should show.

Findings: (1) exact McNemar keeps false alarms well under 5% but detects a 10-point drop
only 16-48% of the time from one epoch of 60 samples; (2) the percentile bootstrap is
anti-conservative at n = 60 (false alarms 5.4% and 6.0%), so its extra detections are
partly bought with false alarms.

Note: single runs, no intervals yet (Wilson intervals arrive in M2). n = 5 is far too small for any conclusion; 5/5 also shows the ceiling effect that motivated the harder suite in step 3.

### Judge calibration (2026-10-28, commit 28bb777)

Judge `groq/openai/gpt-oss-120b`, temperature 0, graded gpt-oss-20b's replies on suite v3 (60 x 1);
position test on the pairs where exactly one of gpt-oss-20b and qwen3.8-27b was right.
Planned: exactly 124 judge calls, worst case 155,938 tokens; cost $0 (free tier).

| Measure | Result |
|---|---|
| Replies graded (unparsed) | 60 (0) |
| Agreement with the deterministic scorer | 0.967 (chance 0.504) |
| Cohen's kappa | 0.933, 95% CI [0.841, 1.000], n = 60 |
| Judge errors | CORRECT for 2 wrong replies, INCORRECT for 0 right ones |
| Position test (32 pairs x 2 orders, 0 unparsed) | consistent 32/32; first shown won both times 0, second 0; p = 1 |

Findings: the judge agrees with the scorer almost perfectly and its only errors are lenient
(2 false passes), so a judge-scored suite would slightly overstate pass rates. No position
bias was seen, but with 0 inconsistent pairs the test has nothing to work with; the 32/32
only bounds the inconsistency rate (Wilson 95% upper bound about 0.11). One model, one
suite, 60 replies: the deterministic scorer stays the only pass/fail path.

## Open questions
- Provider drift (2026-12-03): Groq's qwen3.8-27b started emitting invalid tool calls (about 30% of December sample-epochs) without a model-name change. Does it persist? Re-measure on the next resumes; the December-only pool records the new regime.

- inspect_ai 0.3.283 emits a tenacity DeprecationWarning and an unclosed anyio stream warning in tests. Both traced and drafted as upstream issues (docs/upstream/inspect-ai-issues.md); remove the pytest filters once fixed upstream.
- Groq free-tier limits seen in 429 messages: gpt-oss-20b 8,000 tokens/minute; qwen3.8-27b 1,000 output tokens/minute and 200,000 tokens/day. Other limits unknown.
- Inspect prints "Control server failed to start ... no attribute 'AF_UNIX'" on Windows. Harmless (optional feature), evals run normally.
- License: MIT, added 2026-12-03 (M9).
