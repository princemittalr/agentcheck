"""Tests for hand labels: blind export, loading, and agreement with scorer and judge."""

import csv
import json
import re
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessage, Model, ModelOutput, ModelUsage, get_model

from agentcheck import labels
from agentcheck.cli import main
from agentcheck.demo import write_log

MOCK = "mockllm/model"


def cand(i: int, reply: str, scorer: bool, question: str = "") -> labels.Candidate:
    return labels.Candidate(
        log="a.eval",
        model="m",
        sample_id=f"s{i}",
        epoch=1,
        question=question or f"q{i}",
        reference="1",
        reply=reply,
        scorer=scorer,
    )


def test_select_keeps_every_wrong_reply_and_drops_empty_and_duplicates() -> None:
    pool = [
        *[cand(i, f"ANSWER: {i}", True) for i in range(50)],
        *[cand(100 + i, "ANSWER: 7", False) for i in range(5)],
        cand(200, "", False),  # empty: parse failure
        cand(201, "   ", False),
        cand(0, "ANSWER: 0", True),  # same question and reply as item 0: duplicate
    ]
    sel = labels.select(pool, n=20, seed=1)
    assert len(sel.items) == 20
    assert sel.scorer_wrong == 5
    assert sum(not c.scorer for c in sel.items) == 5
    assert sel.skipped_empty == 2
    assert sel.skipped_duplicate == 1
    assert sel.available == 55
    assert all(c.reply.strip() for c in sel.items)
    assert labels.select(pool, n=20, seed=1).items == sel.items  # seeded
    # wrong replies are not bunched at the start of the sheet
    positions = [i for i, c in enumerate(sel.items) if not c.scorer]
    assert positions != list(range(5))


def test_select_returns_everything_when_n_is_large() -> None:
    pool = [cand(i, f"ANSWER: {i}", i % 2 == 0) for i in range(6)]
    assert len(labels.select(pool, n=100).items) == 6
    with pytest.raises(ValueError, match="n must be"):
        labels.select(pool, n=0)


def fill(sheet: Path, rule: dict[str, str]) -> None:
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["label"] = rule.get(row["item"], "")
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, labels.FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_export_is_blind_and_load_round_trips(tmp_path: Path) -> None:
    sel = labels.select([cand(i, f"ANSWER: {i}", i < 3) for i in range(6)], n=6)
    sheet, key = labels.export(sel, tmp_path)
    header = sheet.read_text(encoding="utf-8-sig").splitlines()[0]
    assert header == "item,question,reference,reply,label,note"  # no scorer column
    assert set(json.loads(key.read_text(encoding="utf-8"))) == {f"{i:03}" for i in range(1, 7)}
    with pytest.raises(FileExistsError):
        labels.export(sel, tmp_path)

    fill(sheet, {"001": "correct", "002": " INCORRECT "})
    rows, blank = labels.load(tmp_path)
    assert blank == 4
    assert [(r.item, r.human) for r in rows] == [("001", True), ("002", False)]
    assert rows[0].scorer == sel.items[0].scorer

    fill(sheet, {"001": "maybe"})
    with pytest.raises(ValueError, match="CORRECT or INCORRECT"):
        labels.load(tmp_path)


def test_agreement_lists_both_kinds_of_disagreement() -> None:
    human = [True, True, False, False, True, False]
    rater = [True, False, True, False, True, False]
    a = labels.agreement(human, rater, ["a", "b", "c", "d", "e", "f"])
    assert a.false_pass == ["c"]
    assert a.false_fail == ["b"]
    assert a.kappa is not None
    assert a.kappa.kappa == pytest.approx(1 / 3)
    same = labels.agreement([True, True], [True, True], ["a", "b"])
    assert same.kappa is None


def judge_says_correct_if_answer_matches(input: list[ChatMessage], *args: object) -> ModelOutput:
    text = str(input)
    ref = re.search(r"Reference answer: (\S+)", text)
    reply = re.search(r"ANSWER: (\w+)", text)
    ok = ref is not None and reply is not None and reply.group(1) == ref.group(1)
    out = ModelOutput.from_content(MOCK, "CORRECT" if ok else "INCORRECT")
    out.usage = ModelUsage(input_tokens=0, output_tokens=0, total_tokens=0)
    return out


def test_cli_export_score_and_judge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    log = write_log(tmp_path / "logs" / "agent.eval", wrong=6)
    out_dir = tmp_path / "labels"
    assert main(["labels", "export", str(log), "--out", str(out_dir), "--n", "20"]) == 0
    printed = capsys.readouterr().out
    assert "Wrote 20 replies" in printed
    assert "6 selected ones are scored wrong" in printed

    # The person agrees with the scorer except on one wrong reply they accept.
    key = json.loads((out_dir / labels.KEY_NAME).read_text(encoding="utf-8"))
    wrong = sorted(i for i, k in key.items() if not k["scorer"])
    rule = {i: ("CORRECT" if k["scorer"] else "INCORRECT") for i, k in key.items()}
    rule[wrong[0]] = "CORRECT"
    fill(out_dir / labels.CSV_NAME, rule)

    assert main(["labels", "score", str(out_dir)]) == 0
    printed = capsys.readouterr().out
    assert "20 labelled (0 blank); you marked 5 INCORRECT" in printed
    assert f"said INCORRECT where you said CORRECT: 1 (items {wrong[0]})" in printed

    def scripted(name: str) -> Model:
        return get_model(name, custom_outputs=judge_says_correct_if_answer_matches)

    monkeypatch.setattr("agentcheck.cli.get_model", scripted)
    args = ["labels", "score", str(out_dir), "--judge-model", MOCK, "--max-calls", "19"]
    assert main([*args, "--max-tokens", "999999"]) == 2  # 20 calls needed
    assert "REFUSED" in capsys.readouterr().err
    args[-1] = "20"
    assert main([*args, "--max-tokens", "999999"]) == 0
    printed = capsys.readouterr().out
    assert "Plan: 20 judge calls" in printed
    assert "judge mockllm/model vs you (unparsed 0)" in printed


def test_cli_score_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["labels", "score", str(tmp_path)]) == 2  # no files
    log = write_log(tmp_path / "logs" / "agent.eval", wrong=2)
    assert read_eval_log(str(log)).status == "success"
    assert main(["labels", "export", str(log), "--out", str(tmp_path / "l"), "--n", "5"]) == 0
    assert main(["labels", "score", str(tmp_path / "l")]) == 2  # nothing labelled yet
    assert "no labels filled in yet (5 blank)" in capsys.readouterr().err
