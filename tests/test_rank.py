import pytest

from plans.rank import rank


def run(tail=12):
    times = {"h8_lookahead": {"p50": 10, "p95": 14}, "h16_streamed": {"p50": 8, "p95": tail}}
    case = dict(
        passed=True,
        tokens=32,
        heads=16,
        physical_width=768,
        requested_topk=512,
        event_us=times,
        checks={k: {"bit_equal_h8_serial": True} for k in times},
    )
    return dict(
        backend="950DT",
        passed=True,
        library_sha256="unit-test",
        device_name="mock",
        torch="mock",
        torch_npu="mock",
        suite="throughput",
        burst=10,
        samples=20,
        warmup=10,
        cases=[case],
    )


def test_select_variants():
    assert rank([run(), run()])["choices"][0]["choice"] == "h16_streamed"
    assert rank([run(), run(15)])["choices"][0]["choice"] == "h8_lookahead"
    assert rank([run(), run(15)], min_gain=0.01)["choices"][0]["choice"] is None


def test_reject_incomparable():
    for other in (
        {"backend": "host-functional"},
        {"library_sha256": "new"},
        {"passed": False},
        {"cases": []},
        {"samples": 0},
    ):
        with pytest.raises(ValueError):
            rank([run(), run() | other])
