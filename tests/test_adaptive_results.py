import json

import pytest

from scripts.report_adaptive import DEFAULT, check_scores, joint_wins, verify


def test_two_individual_wins_can_come_from_different_traces():
    def entry(ms, tps):
        return {"summary": {"p95_ms": ms, "output_tps": tps}}

    trials = [
        {"arms": {"candidate": entry(ms, tps), "a": entry(10, 10), "b": entry(8, 12)}}
        for ms, tps in [(9, 9), (11, 11), (9, 11), (7, 13)]
    ]
    assert joint_wins(trials, "candidate", ["a"]) == 2
    assert joint_wins(trials, "candidate", ["a", "b"]) == 1


def load():
    return json.loads(DEFAULT.read_bytes())


def test_adaptive_summary_and_teacher_integrity():
    data = load()
    assert verify(data) == data["results"]
    check_scores(data)
    assert sum(len(t["arms"]) * len(t["limits"]) for t in data["trials"]) == 11232
    data["scores"][0]["output_hash"] = "0" * 64
    with pytest.raises(ValueError, match="mispaired score probe"):
        check_scores(data)


def test_missing_suffix_history_unpaired_seed_and_counter_drift():
    data = load()
    t = data["trials"][0]
    t["arms"]["suffix7"]["histories"] -= 1
    with pytest.raises(ValueError, match="suffix histories"):
        verify(data)
    t["arms"]["suffix7"]["histories"] += 1
    t["arms"]["dynamic"]["counters"]["ctrl_depth_7"] += 1
    with pytest.raises(ValueError, match="row accounting"):
        verify(data)
    t["seed"] = t["seed"] + 500
    with pytest.raises(ValueError, match="seed coverage"):
        verify(data)


def test_spare_capacity_and_shift_schedule_are_audited():
    data = load()
    trial = next(t for t in data["trials"] if t["case"] == "shift")
    trial["arms"]["spare"]["counters"]["spare_proposed"] = 100000
    with pytest.raises(ValueError, match="spare slot overflow"):
        verify(data)
    data = load()
    trial = next(t for t in data["trials"] if t["case"] == "shift")
    trial["arms"]["vllm"]["summary"]["p95_ms"] += 1
    with pytest.raises(ValueError, match="timing drift"):
        verify(data)
