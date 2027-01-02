"""Exercise the standalone worker's real decoding and clipping without launching a job."""

from unittest.mock import Mock

import pytest

from rsi import loop, remote


def child(rc, data):
    proc = Mock(returncode=rc)
    proc.communicate.return_value = data, None
    return proc


@pytest.mark.parametrize(
    "rc,message,signal",
    [
        (1, b"error=507014", "507014"),
        (0, b"\xff[rank4] ret=507014\n", "507014"),
        (1, b"error: 507011.", "507011"),
        (1, b"AI CORE TIMEOUT", "ai core timeout"),
        (1, b"aicore timeout", "aicore timeout"),
        (1, b"Device Task Exception", "device task exception"),
        (1, b"HCCL timeout", "hccl timeout"),
        (-9, b"", "signal 9"),
    ],
)
def test_ep8_fault_precedes_tail_and_receipt(tmp_path, monkeypatch, rc, message, signal):
    data = b"early-only " + message + b"\n" + b"x" * 14000
    launch = Mock(return_value=child(rc, data))
    monkeypatch.setattr(remote.sp, "Popen", launch)
    result = remote.backbone_smoke(tmp_path)
    assert result["status"] == "NPU_RUNTIME_ERROR" and result["status"] in loop.BLOCK
    assert result["detail"].endswith("NPU fault=" + signal)
    assert len(result["detail"]) <= 12000 and "early-only" not in result["detail"]
    launch.assert_called_once()  # Even a zero exit must not fall through to the CPU receipt reader.


@pytest.mark.parametrize(
    "data,status",
    [
        (b"507014", "NPU_RUNTIME_ERROR"),
        (b"watchdog", "NPU_RUNTIME_ERROR"),
        (b"timed out", "NPU_RUNTIME_ERROR"),
        (b"metric=0.507014 digest=ac507014bc steps=15070140", "DEV_FAIL"),
        (b"watchdog started\n" + b"x" * 14000 + b"numerical mismatch", "DEV_FAIL"),
    ],
)
def test_ep8_distinguishes_ordinary_failure(tmp_path, monkeypatch, data, status):
    monkeypatch.setattr(remote.sp, "Popen", Mock(return_value=child(1, data)))
    assert remote.backbone_smoke(tmp_path)["status"] == status


def test_fault_stops_edge_pair_and_development_before_retry(tmp_path, monkeypatch):
    fault = child(1, b"507014\n" + b"z" * 5000)
    launch = Mock(side_effect=[fault, fault, child(0, b""), fault])
    monkeypatch.setattr(remote.sp, "Popen", launch)
    monkeypatch.setattr(remote, "reserved_group", lambda *_: True)
    monkeypatch.setenv("TASK_QUEUE_ENABLE", "0")
    monkeypatch.setenv("PYTHONPATH", "")
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc/target40.asc").touch()
    req = dict(device=0, checks=["norm40"], seed=1, fresh_seed=2, cross_layer="", numerics="")
    assert remote.edge_check(tmp_path, 0)["status"] == "NPU_RUNTIME_ERROR"
    assert remote.pair_check(tmp_path, 0, "v7")["status"] == "NPU_RUNTIME_ERROR"
    result = remote.develop(req, tmp_path, tmp_path, None)
    assert result["status"] == "NPU_RUNTIME_ERROR" and result["detail"].endswith("507014")
    assert launch.call_count == 4


def test_compile_diagnostic_is_not_a_device_run(tmp_path, monkeypatch):
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc/target40.asc").touch()
    monkeypatch.setattr(remote.sp, "Popen", Mock(return_value=child(1, b"compile error at line 507014")))
    assert remote.develop({"device": 0}, tmp_path, tmp_path, None)["status"] == "NPU_BUILD_FAIL"
