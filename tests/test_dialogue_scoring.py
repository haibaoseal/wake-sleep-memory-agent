"""Regression cases for A12, independent of torch and the model checkpoint."""

import hashlib
import json
from pathlib import Path

import pytest

from src.eval_gate.dialogue_scoring import match_dialogue_answer, score_dialogues


def test_active_now_does_not_imply_no():
    answers = ["no", "retired", "not", "deprecated"]
    assert not match_dialogue_answer("Yes, it is active now.", answers)
    assert not match_dialogue_answer("It is active now.", answers)
    assert not match_dialogue_answer("It is not retired.", answers)
    assert match_dialogue_answer("No, it is no longer active.", answers)
    assert match_dialogue_answer("Staging-A was retired.", answers)
    assert match_dialogue_answer("It is not currently active.", answers)
    assert not match_dialogue_answer("I do not know.", answers)
    assert not match_dialogue_answer("没有提供启用状态", ["不", "否", "没有"])
    assert match_dialogue_answer("Yes, it is active now.", ["yes", "active"])
    assert not match_dialogue_answer("It is not active.", ["yes", "active"])
    assert not match_dialogue_answer("没有关闭，仍在使用。", ["不", "关闭", "no", "off"])


def test_duration_checks_both_number_and_unit():
    answers = ["5 秒", "5秒", "5"]
    for prediction in ["50 秒", "15秒", "0.5 秒", "5.5 秒", "5毫秒", "5 分钟", "5 hours", "-5秒"]:
        assert not match_dialogue_answer(prediction, answers)
    for prediction in ["5", "超时为 5 秒。", "5 seconds", "5s"]:
        assert match_dialogue_answer(prediction, answers)
    assert not match_dialogue_answer("30 minutes", ["30"], "What is the current Cache TTL?")
    assert not match_dialogue_answer("HS256 tokens with a 7-day expiry", ["2 days", "2-day", "2"])
    assert not match_dialogue_answer("2 hours", ["2 days", "2-day", "2"])
    assert not match_dialogue_answer("The batch size is 320.", ["32"])


def test_committed_dialogue_scores_replay_offline():
    report = json.loads(Path("reports/ablation/a12_natural_dialogue_15b.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in Path(report["natural_dialogue_dataset"]).read_text(encoding="utf-8").splitlines()
    ]
    dataset = Path(report["natural_dialogue_dataset"]).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(dataset).hexdigest() == report["natural_dialogue_sha256"]
    predictions = report["natural_dialogue_predictions"]
    assert score_dialogues(rows, predictions) == report["natural_dialogue_results"]
    with pytest.raises(ValueError):
        score_dialogues(rows, predictions[:-1])
