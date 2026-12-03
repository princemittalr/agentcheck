"""Hand labels: the human reference for the deterministic scorer and for LLM judges.

`export` writes a labelling sheet from logged replies; a person fills in CORRECT or
INCORRECT for each reply without seeing the scorer's verdict. `score` then reports
Cohen's kappa between the human labels and the scorer, and, with a judge model, between
the human labels and the judge. The person, not the scorer, is the reference here: this
checks the scorer itself (a right answer it rejects, a wrong one it accepts) as well as
the judge.

Files (in one directory):
  labels.csv  item, question, reference, reply, label, note   <- fill in `label`
  key.json    item -> log file, sample id, epoch, model, scorer verdict (do not open
              before labelling; it is what makes the labels blind)
"""

import csv
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from inspect_ai.log import EvalLog
from inspect_ai.scorer import CORRECT

from agentcheck.judge import Item
from agentcheck.stats.agreement import Kappa, kappa_from_labels
from agentcheck.summary import SCORER

CSV_NAME = "labels.csv"
KEY_NAME = "key.json"
FIELDS = ["item", "question", "reference", "reply", "label", "note"]
LABELS = {"CORRECT": True, "INCORRECT": False}


@dataclass(frozen=True)
class Candidate:
    log: str  # file name of the source log
    model: str
    sample_id: str
    epoch: int
    question: str
    reference: str
    reply: str
    scorer: bool


def candidates(logs: Sequence[EvalLog]) -> list[Candidate]:
    """Every finished, scored reply in the logs (unfinished logs included: replies are real).

    Logs scored by something other than the ANSWER-line scorer (the v1 `match` suite) are
    skipped, because there is no scorer verdict to compare with.
    """
    out = []
    for log in logs:
        for s in log.samples or []:
            if s.error is not None or s.scores is None or SCORER not in s.scores:
                continue
            out.append(
                Candidate(
                    log=Path(log.location).name,
                    model=log.eval.model,
                    sample_id=str(s.id),
                    epoch=s.epoch,
                    question=s.input if isinstance(s.input, str) else str(s.input),
                    reference=s.target if isinstance(s.target, str) else ",".join(s.target),
                    reply=s.output.completion,
                    scorer=s.scores[SCORER].value == CORRECT,
                )
            )
    return out


@dataclass(frozen=True)
class Selection:
    items: list[Candidate]
    available: int  # distinct non-empty replies before sampling
    scorer_wrong: int  # of the selected items
    skipped_empty: int
    skipped_duplicate: int


def select(pool: Sequence[Candidate], n: int, seed: int = 0) -> Selection:
    """Pick up to n distinct, non-empty replies, keeping every one the scorer marked wrong.

    Empty replies (provider parse failures) are left out: any grader gets them right, so
    they would inflate agreement. Identical (question, reply) pairs count once. Wrong
    replies are rare on this suite, so all of them are kept and the rest of the sheet is
    a seeded random sample of right ones; the sheet is therefore enriched for errors and
    its kappa is not the kappa of a typical run.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    seen: set[tuple[str, str]] = set()
    distinct: list[Candidate] = []
    empty = duplicate = 0
    for c in pool:
        if not c.reply.strip():
            empty += 1
            continue
        key = (c.question, c.reply.strip())
        if key in seen:
            duplicate += 1
            continue
        seen.add(key)
        distinct.append(c)
    wrong = [c for c in distinct if not c.scorer]
    right = [c for c in distinct if c.scorer]
    rng = random.Random(seed)
    rng.shuffle(wrong)
    rng.shuffle(right)
    chosen = wrong[:n] + right[: max(0, n - len(wrong))]
    rng.shuffle(chosen)  # labelling order must not reveal the scorer's verdict
    return Selection(chosen, len(distinct), min(len(wrong), n), empty, duplicate)


def export(selection: Selection, out_dir: Path) -> tuple[Path, Path]:
    """Write labels.csv (to fill in) and key.json. Refuses to overwrite existing labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet, key = out_dir / CSV_NAME, out_dir / KEY_NAME
    if sheet.exists() or key.exists():
        raise FileExistsError(f"{out_dir} already has a labelling sheet; not overwriting it")
    # utf-8-sig so that Excel on Windows opens the file with the right encoding
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for i, c in enumerate(selection.items, start=1):
            w.writerow(
                {
                    "item": f"{i:03}",
                    "question": c.question,
                    "reference": c.reference,
                    "reply": c.reply,
                    "label": "",
                    "note": "",
                }
            )
    payload = {f"{i:03}": asdict(c) for i, c in enumerate(selection.items, start=1)}
    key.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    return sheet, key


@dataclass(frozen=True)
class Labelled:
    item: str
    human: bool
    scorer: bool
    question: str
    reference: str
    reply: str
    note: str

    def as_judge_item(self) -> Item:
        """The scorer's verdict travels as the judge item's `correct` (its reference)."""
        return Item(self.item, self.question, self.reference, self.reply, self.scorer)


def load(out_dir: Path) -> tuple[list[Labelled], int]:
    """Labelled items and the number still blank. Any other label value is an error."""
    key = json.loads((out_dir / KEY_NAME).read_text(encoding="utf-8"))
    rows = []
    blank = 0
    with (out_dir / CSV_NAME).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = (row.get("label") or "").strip().upper()
            if not label:
                blank += 1
                continue
            if label not in LABELS:
                raise ValueError(
                    f"item {row['item']}: label must be CORRECT or INCORRECT, got {label!r}"
                )
            if row["item"] not in key:
                raise ValueError(f"item {row['item']} is not in {KEY_NAME}")
            rows.append(
                Labelled(
                    item=row["item"],
                    human=LABELS[label],
                    scorer=bool(key[row["item"]]["scorer"]),
                    question=row["question"],
                    reference=row["reference"],
                    reply=row["reply"],
                    note=row.get("note") or "",
                )
            )
    return rows, blank


@dataclass(frozen=True)
class Agreement:
    n: int
    kappa: Kappa | None  # None when undefined (one identical label throughout)
    false_pass: list[str]  # rater said CORRECT, human said INCORRECT
    false_fail: list[str]  # rater said INCORRECT, human said CORRECT


def agreement(human: Sequence[bool], rater: Sequence[bool], items: Sequence[str]) -> Agreement:
    if not human:
        raise ValueError("no labelled items")
    try:
        kappa: Kappa | None = kappa_from_labels(list(rater), list(human))
    except ValueError:
        kappa = None
    false_pass = [i for i, h, r in zip(items, human, rater, strict=True) if r and not h]
    false_fail = [i for i, h, r in zip(items, human, rater, strict=True) if h and not r]
    return Agreement(len(human), kappa, false_pass, false_fail)


def render_agreement(name: str, a: Agreement) -> str:
    if a.kappa is None:
        head = f"  {name}: kappa undefined (one label throughout), n = {a.n}"
    else:
        k = a.kappa
        head = (
            f"  {name}: agreement {k.observed:.3f} (chance {k.expected:.3f}); "
            f"kappa {k.kappa:.3f}, 95% CI [{k.low:.3f}, {k.high:.3f}], n = {k.n}"
        )
    lines = [head]
    lines.append(
        f"    said CORRECT where you said INCORRECT: {len(a.false_pass)} {_ids(a.false_pass)}"
    )
    lines.append(
        f"    said INCORRECT where you said CORRECT: {len(a.false_fail)} {_ids(a.false_fail)}"
    )
    return "\n".join(lines)


def _ids(items: Sequence[str], limit: int = 12) -> str:
    if not items:
        return ""
    more = f", ... (+{len(items) - limit})" if len(items) > limit else ""
    return "(items " + ", ".join(items[:limit]) + more + ")"
