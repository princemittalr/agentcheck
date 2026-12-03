# Changelog

All notable changes to AgentCheck. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

First versioned release. Everything below was built and tested on inspect_ai 0.3.283.

### Added

- `agentcheck compare`: the verdict (regression, improvement or inconclusive) for two
  Inspect logs. It uses exact McNemar for one epoch, a sign-flip permutation test for
  equal epoch counts and a stratified permutation test for unequal ones. The interval is
  a paired cluster bootstrap, per-category tests are Benjamini-Hochberg adjusted, and
  an inconclusive result comes with "more epochs" advice. Sequential looks use
  O'Brien-Fleming alpha spending, and epochs can be pooled from several logs.
- `agentcheck calibrate`: A/A false-alarm and injected-drop detection rates from a pool
  of logged epochs, or from a synthetic pool, with Wilson intervals. `--partial` accepts
  unfinished pool logs.
- `agentcheck power`: detection rate over a samples x epochs grid, and the cheapest
  design that reaches the target.
- `agentcheck judge`: LLM-judge calibration against the deterministic scorer (Cohen's
  kappa, exact position-bias test) under hard call and token caps.
- `agentcheck labels export/score`: a blind hand-labelling sheet, and kappa of the scorer
  and of a judge against the hand labels.
- `agentcheck summary`: per-category results, flaky and always-failing samples, and the
  progress of unfinished runs.
- `python -m agentcheck.run`: a capped runner for the warehouse inventory suite (v3: 60
  questions, v4: 120). It checks a worst-case budget before sending anything and supports
  `--resume`, `--resume-latest` and tool record/replay cassettes.
- A composite GitHub Action (`action.yml`) that fails a step on a regression, plus an
  example workflow.

### Fixed

- `compare` exits with code 2, not 1, on a missing or unreadable log or an invalid option.
  Exit code 1 means a regression to a CI gate.
- The multi-epoch verdict no longer uses the bootstrap p-value. That p-value was
  anti-conservative at 60 samples (A/A false alarms of 5.4% and 6.0%).

[0.1.0]: https://github.com/princemittalr/agentcheck/releases/tag/v0.1.0
