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


def reference(edit=0):
    return dict(sample(edit), cmp_len=torch.tensor([512 + edit]))


def observations(mutate=None, stage="l2_l3"):
    taps = {k: v for k, v in sample().items() if k in gate.STAGES[stage]}
    for name in gate.CASES:
        ref = reference(int(name == "changed_l2"))
        ref = {k: ref[k] for k in (*gate.STAGES[stage], "cmp_len")}
        if name == "window_only":
            ref["cmp_len"].zero_()
            for k in ("kv2", "kv3_read"):
                ref[k].zero_()
            for k in ("topk2", "topk3_read"):
                ref[k].fill_(-1)
        for k, t in taps.items():
            t.copy_(ref[k])
        if mutate and name == "changed_l2":
            mutate(taps)
        yield name, taps, ref


@pytest.mark.parametrize("stage", list(gate.STAGES))
def test_comparator_accepts_dependency_and_restore(stage):
    report = gate.verify(observations(stage=stage), torch.device("cpu"), stage)
    assert report["layers"] == [2, 3] and report["cases"] == 4 and report["negative_control"]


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
        gate.check_case(bad, dict(bad, cmp_len=torch.tensor([512])))
    with pytest.raises(ValueError, match="non-discriminating"):
        empty_edit = sample()
        gate.verify(((name, empty_edit, reference()) for name in gate.CASES), torch.device("cpu"))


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
        gate.check_case(bad, dict(bad, cmp_len=torch.tensor([512])))
    bad = sample()
    bad["moe2"].fill_(float("nan"))
    with pytest.raises(ValueError, match="moe2"):
        gate.check_case(bad, reference())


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

    seeds = []

    def mock_call(args, cwd, wait, limit=3500):
        if args[0].endswith("bisheng"):
            (cwd / args[-1]).write_bytes(b"mock binary")
            return 0, ""
        assert args[1] == "_rsi_l2_l3.py"
        assert limit is None
        seeds.append(int(args[3]))
        assert (cwd / args[1]).read_text() == "sealed"
        return 0, "DEV_RESULT=" + json.dumps(
            dict(cases=4, negative_control=True, evidence="simulation", limitations="mock", layers=layers)
        )

    monkeypatch.setattr(remote, "call", mock_call)
    request = dict(
        device=0,
        seed=5,
        fresh_seed=99,
        checks=["l2_l3"],
        layer_checks={"l2_l3": [2, 3]},
        cross_layer="sealed",
        numerics="",
    )
    with ExitStack() as stack:
        receipt = remote.develop(request, tmp_path, tmp_path, stack)
    assert receipt["status"] == ("DEV_TESTS_PASS" if layers == [2, 3] else "DEV_FAIL")
    assert seeds == ([5, 99] if layers == [2, 3] else [5])


@pytest.mark.parametrize(
    "defect", ["duplicate", "out of range", "padding hole", "wrong valid count", "stale KV"]
)
def test_corrupt_topk_even_when_oracle_matches(defect):
    bad = sample()
    length = 512
    ids = bad["topk2"]
    if defect == "duplicate":
        ids[0, 0] = 1
    elif defect == "out of range":
        ids[0, -1] = length
    elif defect == "padding hole":
        length = 511
        ids[0, 0], ids[0, -1] = -1, 0
    else:
        ids.fill_(-1)
        if defect == "stale KV":
            length = 0
    bad["topk3_read"] = ids.clone()
    with pytest.raises(ValueError, match=defect):
        gate.check_case(bad, dict(bad, cmp_len=torch.tensor([length])), window_only=length == 0)
