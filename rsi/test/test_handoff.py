"""The handoff tool cannot publish, confirm device health or change a running batch."""

import json
import sys

import pytest

from rsi import handoff


def save(root, **kw):
    state = dict(
        base="b" * 40,
        round=3,
        status="DEV_FAIL",
        next_gate="l2_l3_kv",
        pending=None,
        unsafe=False,
        feedback="private data",
        history=[dict(reason="507014")],
    )
    state.update(kw)
    (root / "state.json").write_text(json.dumps(state))
    status = {k: state[k] for k in ("round", "status", "next_gate", "pending")}
    (root / "STATUS.json").write_text(json.dumps(status))
    return status


def test_pending_or_unsafe_is_not_a_heartbeat(tmp_path):
    save(tmp_path, pending={"sha": "private"}, status="TESTING_l2_l3_kv")
    report = handoff.snapshot(state=tmp_path)
    assert report["check"] == "CHECK_PENDING_JOB"
    assert report["controller"]["status"] == "TESTING"
    assert "private" not in json.dumps(report)
    save(tmp_path, unsafe=True)
    assert handoff.snapshot(state=tmp_path)["check"] == "REVIEW_DEVICE"
    save(tmp_path, feedback="error code: 507014")
    assert handoff.snapshot(state=tmp_path)["controller"]["device_signals"] == ["507014"]
    save(tmp_path, next_gate="private", status="private")
    (tmp_path / "STOP").touch()
    report = handoff.snapshot(state=tmp_path)
    assert report["check"] == "SNAPSHOT_ONLY" and report["controller"]["stop_requested"]
    assert report["controller"]["next_gate"] == report["controller"]["status"] == "UNKNOWN"
    assert "private" not in json.dumps(report)


def test_exception_paused_and_partial_writes(tmp_path, monkeypatch, capsys):
    status = save(tmp_path)
    status.update(status="PAUSED", reason="private error AICore Timeout")
    file = tmp_path / "STATUS.json"
    file.write_text(json.dumps(status))
    result = handoff.snapshot(state=tmp_path)
    assert result["check"] == "REVIEW_DEVICE" and result["controller"]["status"] == "PAUSED"
    assert "private" not in json.dumps(result)
    status["round"] += 1
    file.write_text(json.dumps(status))
    monkeypatch.setattr(sys, "argv", ["handoff.py", "--state", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        handoff.main()
    captured = capsys.readouterr()
    assert e.value.code == 2 and not captured.out and str(tmp_path) not in captured.err


@pytest.mark.parametrize("cause", [b"507014", b"507011", b"HCCL TIMEOUT"])
def test_scan_full_manual_trial_and_never_export_raw_logs(tmp_path, cause):
    save(tmp_path)
    (tmp_path / "commit").write_text("a" * 40)
    raw = b"private " + cause + b"\n" + b"x" * 13000
    assert not handoff.signals(raw[-12000:])
    (tmp_path / "output.log").write_bytes(raw)
    (tmp_path / "rank1.json").write_text("private")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    out = handoff.snapshot(state=tmp_path, run=tmp_path)
    assert out["check"] == "REVIEW_DEVICE" and out["manual_ep8"]["rank_files"] == 1
    assert not out["manual_ep8"]["summary_present"] and "private" not in json.dumps(out)
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_full_file_set_does_not_claim_success(tmp_path):
    (tmp_path / "commit").write_text("c" * 40)
    for i in range(8):
        (tmp_path / f"rank{i}.json").touch()
    (tmp_path / "summary.json").touch()
    for data in (b"", b"05070140 a507014c 507011f"):
        (tmp_path / "output.log").write_bytes(data)
        result = handoff.snapshot(run=tmp_path)
        assert result["check"] == "SNAPSHOT_ONLY"
        assert result["manual_ep8"]["rank_files"] == 8
