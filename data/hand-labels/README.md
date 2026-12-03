# Hand labels (M7 reference set)

`labels.csv` holds 200 final replies from logged runs (qwen3.8-27b, gpt-oss-20b and
gpt-oss-120b on suites v2 and v3), drawn with `agentcheck labels export ... --n 200 --seed 0`.
It contains all 8 distinct non-empty replies that the deterministic scorer marked wrong.
The other 192 were sampled at random from the 281 it marked right. Empty replies (provider
parse failures) and duplicate replies are left out.

## How to label

For each row, read `question`, `reference` and `reply`, then put one word in `label`:

- `CORRECT`: the reply's final answer is the reference answer.
- `INCORRECT`: anything else, including a final answer that differs from the reference,
  several conflicting answers, or no final answer at all.

Judge the answer, not the format. `$1,147`, `1147` and `**1147**` are the same answer.
Whether the reply ends with an `ANSWER:` line does not matter. If the reply states the
right answer clearly but the ANSWER line is missing or malformed, label it `CORRECT`.
Cases like that are exactly where the scorer and a person can disagree. Use `note` for
anything unclear.

Do not open `key.json` until you have finished: it holds the scorer's verdicts.

## Then

```
agentcheck labels score data\hand-labels
agentcheck labels score data\hand-labels --judge-model groq/openai/gpt-oss-120b --max-calls 200 --max-tokens 260000
```

Rows may be labelled in several sittings. Blank rows are counted and skipped.
