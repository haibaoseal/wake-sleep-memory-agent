"""Regression checks for the public trial vectors and independent GPU probes."""

import json

import pytest

from scripts.report_generation import DEFAULT, verify, verify_checks
from scripts.varied_prompts import PROMPTS


def reports():
    return json.loads(DEFAULT.read_bytes()), json.loads(
        DEFAULT.with_name("generation_checks.json").read_bytes()
    )


def test_recompute_all_generation_arms_and_independent_probes():
    data, checks = reports()
    assert len(set(PROMPTS)) == 48
    assert verify(data) == data["results"]
    assert sum(len(t["arms"]) * len(t["limits"]) for t in data["trials"]) == 11232
    verify_checks(data, checks)
    checks["scores"][0]["output_hash"] = "0" * 64
    with pytest.raises(ValueError, match="Mismatched teacher probe"):
        verify_checks(data, checks)


def test_reject_wrong_timing_and_unpaired_controls():
    data, _ = reports()
    trial = data["trials"][0]
    trial["arms"]["adaptive"]["summary"]["p95_ms"] += 0.1
    with pytest.raises(ValueError, match="Timing"):
        verify(data)
    data, _ = reports()
    trial = next(t for t in data["trials"] if t["case"] == "mixed")
    trial["arms"].pop("window")
    with pytest.raises(ValueError, match="Incomplete trial"):
        verify(data)


def test_reject_bad_counters_and_mislabeled_schedule():
    data, _ = reports()
    trial = next(t for t in data["trials"] if t["case"] == "ragged")
    counts = trial["arms"]["verified"]["counters"]
    counts["accepted"] = counts["proposed"] + 1
    with pytest.raises(ValueError, match="Invalid speculation"):
        verify(data)
    data, _ = reports()
    data["trials"][0]["seed"] += 1
    with pytest.raises(ValueError, match="Seed coverage"):
        verify(data)
