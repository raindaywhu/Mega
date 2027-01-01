"""CPU checks for the fixed comparator, independent of any NPU availability."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l2_l3 as gate  # noqa: E402


def sample(edit=0):
    data = {n: torch.full((1, *dims), 1.0 + edit) for n, dims in gate.SHAPES.items()}
    for key in ("routes2", "routes3"):
        data[key] = torch.arange(6).reshape(1, -1)
    data["window3"] += 1
    data["topk2"] = (torch.arange(512) + edit).reshape(1, -1)
    for left, right in gate.LINKS:
        data[right] = data[left].clone()
    return data


def observations(mutate=None):
    taps = sample()
    for name in gate.CASES:
        ref = sample(int(name == "changed_l2"))
        for k, t in taps.items():
            t.copy_(ref[k])
        if mutate and name == "changed_l2":
            mutate(taps)
        yield name, taps, ref


def test_comparator_accepts_dependency_and_restore():
    report = gate.verify(observations(), torch.device("cpu"))
    assert report["layers"] == [2, 3] and report["cases"] == 3 and report["negative_control"]


@pytest.mark.parametrize("key", ["in3", "kv3_read", "topk3_read", "hc3", "attn2", "moe3", "routes2"])
def test_stale_read_or_numerical_error(key):
    def corrupt(t):
        t[key].zero_()

    with pytest.raises(ValueError, match=key):
        gate.verify(observations(corrupt), torch.device("cpu"))


def test_same_window_or_dummy_data_fails():
    bad = sample()
    bad["window3"] = bad["window2"]
    with pytest.raises(ValueError, match="aliased sliding"):
        gate.check_case(bad, bad)
    with pytest.raises(ValueError, match="non-discriminating"):
        empty_edit = sample()
        gate.verify(((name, empty_edit, sample()) for name in gate.CASES), torch.device("cpu"))


def test_taps_cannot_alias_or_be_reallocated():
    x = sample()
    x["in3"] = x["hc2"]
    with pytest.raises(ValueError, match="aliased taps"):
        gate.verify([("base", x, sample())], torch.device("cpu"))
    with pytest.raises(ValueError, match="address"):
        gate.verify(observations(lambda t: t.update(hc2=t["hc2"].clone())), torch.device("cpu"))


def test_bad_routing_and_nonfinite_fail():
    bad = sample()
    bad["routes3"].zero_()
    with pytest.raises(ValueError, match="duplicate expert"):
        gate.check_case(bad, bad)
    bad = sample()
    bad["moe2"].fill_(float("nan"))
    with pytest.raises(ValueError, match="moe2"):
        gate.check_case(bad, sample())


@pytest.mark.skipif(sys.platform != "linux", reason="SSH runner targets Linux")
@pytest.mark.parametrize("layers", [[2, 3], [3, 2], [2], [2, 3, 3]])
def test_remote_uses_fixed_checker_and_refuses_bad_layers(monkeypatch, tmp_path, layers):
    import json
    from contextlib import ExitStack

    import remote

    monkeypatch.setenv("TASK_QUEUE_ENABLE", "1")
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.setattr(remote, "device_lock", lambda *_: True)
    for name in ("csrc/target40.asc", "tests/target40/l2_l3.py"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()

    def mock_call(args, cwd, wait):
        if args[0].endswith("bisheng"):
            return 0, ""
        assert args[1] == "_rsi_l2_l3.py"
        assert (cwd / args[1]).read_text() == "sealed"
        return 0, "DEV_RESULT=" + json.dumps(
            dict(cases=3, negative_control=True, evidence="simulation", limitations="mock", layers=layers)
        )

    monkeypatch.setattr(remote, "call", mock_call)
    request = dict(
        device=0,
        seed=5,
        checks=["l2_l3"],
        layer_checks={"l2_l3": [2, 3]},
        cross_layer="sealed",
        numerics="",
    )
    with ExitStack() as stack:
        receipt = remote.develop(request, tmp_path, tmp_path, stack)
    assert receipt["status"] == ("DEV_TESTS_PASS" if layers == [2, 3] else "DEV_FAIL")
