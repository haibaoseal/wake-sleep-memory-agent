import pytest

from scripts.verify_serving_audit import audit, read


def test_public_metrics_recompute():
    v = audit(read("decode"), read("prefix"))
    assert v["paired_answers"] == 256
    assert v["speedup_over_folded_gather"] == 2.69
    assert v["speedup_over_folded_dense"] == 1.03
    assert v["throughput_gain_pct"] == 46.6
    assert v["p95_reduction_pct"] == 30.1


@pytest.mark.parametrize("error", ["missing", "cold", "nan", "mismatch", "fallback", "accounting"])
def test_bad_evidence_fails_closed(error):
    d, p = read("decode"), read("prefix")
    pair = p["pairs"][0]
    if error == "missing":
        d["cases"].pop()
    elif error == "nan":
        d["cases"][0]["rounds"][0]["results"]["grouped"]["max_abs_err"] = float("nan")
    elif error == "cold":
        pair["B"]["prefix_hits"] = 64
    elif error == "mismatch":
        pair["changed_answers"] = 1
    elif error == "fallback":
        pair["B"]["static_fallbacks"] = 1
    else:
        pair["B"]["prefill_tokens"] += 1
    with pytest.raises(ValueError):
        audit(d, p)
