"""Exercise fixed-step admission, event placement and aggregation without an NPU."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rsi.test.test_v12 import bundle
from tools import mega_weight_step as bench


def test_ep8_inputs(monkeypatch):
    # Only shrink the packed weight payload. Keep actual cache layouts, routes and rank geometry.
    monkeypatch.setattr(bench, "POD", [(torch.int8, 4)])
    shapes = bench.golden.CACHE_SPEC
    ref = {k: torch.zeros(s[1:], dtype=s[0]) for k, s in shapes.items()}
    ref.update(
        route_ids=torch.arange(384).view(1, 64, 6).repeat(40, 1, 1),
        route_weights=torch.ones(40, 64, 6) / 6,
        stats=torch.full((40, 48), 8, dtype=torch.int32),
    )
    layers = [dict(pod=[torch.zeros(4, dtype=torch.int8)])] * 40
    pages = {k: torch.arange(64, dtype=torch.int32).view(64, 1) for k in bench.BANKS}
    src = dict(position=torch.arange(64, dtype=torch.int32), layers=layers, pages=pages)
    swa = [torch.zeros(64, 128 * 528, dtype=torch.uint8)] * 40
    bank = dict(
        long=torch.zeros(64, 64 * 288, dtype=torch.uint8),
        index=torch.zeros(64, 4352, dtype=torch.uint8),
        ring=torch.zeros(64, 32, 2, 512),
    )
    banks = dict.fromkeys(bench.BANKS, bank)
    data = dict(
        checkpoint="w",
        reference="r",
        case_id="private",
        pages=1,
        expected=ref,
        inputs=src,
        swa=swa,
        banks=banks,
    )
    monkeypatch.setattr(bench.golden, "case", lambda _, rank: data)
    assert bench.check_group(None) == dict(status="INPUT_CHECK_ONLY", ranks=8, layers=40, pages=1)
    with pytest.raises(ValueError, match="different input"):
        bench.check_group(None, dict(provenance={}))
    ref["stats"][0, 0] -= 1
    with pytest.raises(ValueError, match="histograms"):
        bench.check_group(None)
    ref["stats"][0, 0] += 1
    ref["route_ids"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="ordered routes"):
        bench.check_group(None)
    ref["route_ids"][0, 0, 0] = 0
    pages[20][1] = 0
    with pytest.raises(ValueError, match="shared pages"):
        bench.check_group(None)
    pages[20][1] = 1
    layers[0]["pod"][0] = torch.zeros(4)
    with pytest.raises(ValueError, match="POD"):
        bench.check_group(None)

    result = torch.ones(64, 2, dtype=torch.bfloat16)
    ref["result"] = result
    model = SimpleNamespace(stats=ref["stats"].clone(), swa=swa, banks=banks)
    digest = hashlib.sha256(bytes(result.view(torch.uint8).flatten().tolist())).hexdigest()
    bench.verify(model, data, result, digest)
    with pytest.raises(AssertionError, match="output differs"):
        bench.verify(model, data, result, "0" * 64)
    model.stats[39, 0] = 0
    with pytest.raises(AssertionError, match="histogram"):
        bench.verify(model, data, result, digest)
    model.stats.copy_(ref["stats"])
    ref["index_step"][3, 1, 67] = 1
    with pytest.raises(AssertionError, match="L20 index_step"):
        bench.verify(model, data, result, digest)


def test_restore_uses_immutable_snapshot_and_rebinds(monkeypatch):
    model = bench.FixedStep.__new__(bench.FixedStep)
    src = dict(
        swa=[torch.tensor([2]) for _ in range(40)],
        banks={
            k: dict(long=torch.tensor([3]), index=torch.tensor([4]), ring=torch.tensor([5]))
            for k in bench.BANKS
        },
    )
    model.swa = [torch.zeros(1) for _ in src["swa"]]
    model.banks = {k: {key: torch.zeros(1) for key in bank} for k, bank in src["banks"].items()}
    calls = []
    monkeypatch.setattr(bench.Backbone40, "prepare", lambda self, **kw: calls.append(kw))
    weights = object()
    model.prepare(history=123, layers=weights)
    for _ in range(2):
        model.restore(src)
        for x in model.swa:
            assert x.item() == 2
            x.zero_()
        for layer, bank in model.banks.items():
            assert [int(v) for v in bank.values()] == [3, 4, 5 if layer in bench.C2 else 0]
            for x in bank.values():
                x.zero_()
    assert calls == [dict(history=123, layers=weights)] * 3


def test_only_launch_between_events_and_exclude_warmups(monkeypatch):
    log = []
    durations = iter([11, 12, 1, 2, float("nan")])

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            log.append("event")

        def synchronize(self):
            log.append("wait")

        def elapsed_time(self, end):
            return next(durations)

    npu = SimpleNamespace(Event=Event, synchronize=lambda: log.append("sync"))
    model = SimpleNamespace(
        taps={},
        restore=lambda _: log.append("restore"),
        launch=lambda: log.append("launch"),
        finish=lambda: log.append("finish"),
    )
    monkeypatch.setattr(bench, "verify", lambda *_: log.append("verify"))
    ticks = iter(range(10))

    def clock():
        log.append("clock")
        return next(ticks)

    args = model, {}, "digest", 2, npu, lambda: log.append("barrier"), clock
    assert bench.measure(*args) == ([1000, 2000], [[4, 5], [6, 7]])
    step = [
        "sync",
        "barrier",
        "sync",
        "clock",
        "event",
        "launch",
        "event",
        "wait",
        "clock",
        "barrier",
        "finish",
        "verify",
    ]
    assert log == step + (["restore"] + step) * 3
    with pytest.raises(ValueError, match="duration"):
        bench.measure(*args)
    model.taps = {"wo": 1}
    with pytest.raises(ValueError, match="capture"):
        bench.measure(*args)


def test_require_current_full_reference_and_corresponding_rank_events(tmp_path, monkeypatch):
    folder = tmp_path / "golden"
    rows = bundle(folder, "pipe")
    binary = tmp_path / "binary"
    binary.write_bytes(b"candidate")
    monkeypatch.setattr(bench, "BINARY", binary)
    monkeypatch.setattr(bench, "POD_LIB", binary)
    sha = bench.digest(binary)
    with pytest.raises(ValueError):
        bench.reference(folder)

    def publish():
        for i, row in enumerate(rows):
            (folder / f"rank{i}.json").write_text(json.dumps(row))
        summary = bench.validate("golden", rows, sha)
        (folder / "summary.json").write_text(json.dumps(summary))

    for row in rows:
        case = dict(
            case="golden",
            routes=[384] * 40,
            final_relative_l2=0,
            layers=[dict(wo=0, residual=0, moe=0, route_weights=0)] * 40,
            routes_checked=True,
            cache_rows_checked=False,
            output_sha256="e" * 64,
        )
        row.update(
            synthetic=False,
            binary=sha,
            cases=[case],
            event_us=[],
            provenance=dict(case_id="not-exported", checkpoint="ckpt", reference="orig"),
        )
    publish()
    with pytest.raises(ValueError, match="written cache"):
        bench.reference(folder)
    for row in rows:
        row["cases"][0]["cache_rows_checked"] = True
    publish()
    ref, outputs = bench.reference(folder)
    assert outputs == ["e" * 64] * 8
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="binary"):
        bench.reference(folder)
    binary.write_bytes(b"candidate")
    (folder / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="stale"):
        bench.reference(folder)

    for i in range(8):
        # Max over rank P50s would be 1. Correct P50 of aligned per-step maxima is 10.
        timing = dict(
            rank=i,
            run=tmp_path.name,
            evidence=ref["evidence"],
            binary=sha,
            pod=sha,
            capture=False,
            event_us=[j + 1 if j % 8 == i else 1 for j in range(20)],
            # Each rank takes 25 us, starts staggered by 1 us. The group spans 32 us.
            host_windows_ns=[[(100 * j + i) * 1000, (100 * j + i + 25) * 1000] for j in range(20)],
        )
        path = tmp_path / f"rank{i}.json"
        path.write_text(json.dumps(timing))
    result = bench.summarize(ref, tmp_path, 20)
    assert result["max_rank_event"] == dict(p50_us=10, p95_us=19)
    assert result["ep8_wall"] == dict(p50_us=32, p95_us=32, mean_us=32, total_us=640)
    assert result["launch_skew"] == dict(p50_us=7, p95_us=7)
    assert not result["service_verified"] and not result["trace_verified"]
    assert "not-exported" not in json.dumps(result)
    for bad in (
        dict(run="another-run"),
        dict(evidence="other"),
        dict(event_us=[1] * 19),
        dict(event_us=[0] * 20),
        dict(event_us=[float("inf")] * 20),
        dict(host_windows_ns=[[120, 100]] * 20),
        dict(host_windows_ns=[[0, 1]] * 19),
        dict(capture=True),
        dict(rank=1),
        dict(pod="other"),
    ):
        path.write_text(json.dumps({**timing, **bad}))
        with pytest.raises(ValueError, match="rank timings"):
            bench.summarize(ref, tmp_path, 20)
    path.write_text(json.dumps({**timing, "host_windows_ns": [[1, 100]] * 20}))
    with pytest.raises(ValueError, match="misaligned"):
        bench.summarize(ref, tmp_path, 20)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        bench.summarize(ref, tmp_path, 20)


def test_launcher_checks_before_single_group_and_never_retries(tmp_path):
    # No real runner or device. Exercise the separate tool and candidate directory paths.
    script = Path(bench.__file__).resolve().parents[1] / "scripts/weight_step.sh"
    env = dict(
        os.environ, HOME=str(tmp_path), PATH=f"{tmp_path}:{os.environ['PATH']}", MEGA_CASE_DIR="fixture"
    )
    for name, body in {
        "git": "echo matching",
        "python3": 'echo "python $1 $2" >> calls; [[ $2 != check || -z $STOP ]]',
        "torchrun": 'echo "launcher $*" >> calls; exit 17',
    }.items():
        stub = tmp_path / name
        stub.write_text("#!/bin/bash\n" + body + "\n")
        stub.chmod(0o700)
    calls = tmp_path / "calls"

    def run(*args, stop=""):
        calls.write_text("")
        proc = subprocess.run(
            ["bash", str(script), *args],
            cwd=tmp_path,
            env={**env, "STOP": stop},
            capture_output=True,
            text=True,
        )
        return proc.returncode, calls.read_text()

    rc, log = run("check")
    assert rc == 0 and "mega_weight_step.py check" in log and "launcher" not in log
    for samples in ("0", "100", "-1", "bad"):
        assert run("time", "golden", samples) == (2, "")
    folder = tmp_path / "golden"
    folder.mkdir()
    (folder / "commit").write_text("other")
    assert run("time", "golden", "3") == (2, "")
    (folder / "commit").write_text("matching")
    rc, log = run("time", "golden", "3", stop="yes")
    assert rc != 0 and "launcher" not in log
    rc, log = run("time", "golden", "3")
    assert rc == 17 and log.count("launcher") == 1 and "--nproc-per-node=8" in log
    assert "summary" not in log
    assert run("advance", "golden", "missing") == (2, "")
    (tmp_path / "next").mkdir()
    rc, log = run("advance", "golden", "next", stop="yes")
    assert rc != 0 and "launcher" not in log
    rc, log = run("advance", "golden", "next")
    assert rc == 17 and log.count("launcher") == 1 and "summary" not in log
    assert "mega_advance_replay.py check" in log and "--next-case next" in log
    assert "--samples" not in log
