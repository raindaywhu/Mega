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


def test_device_codes_are_not_wait_sites(tmp_path):
    save(tmp_path, feedback="first AIV ec341")
    assert handoff.snapshot(state=tmp_path)["controller"]["device_signals"] == ["EC341"]
    (tmp_path / "commit").write_text("a" * 40)
    (tmp_path / "output.log").write_bytes(
        b"AIV ec355 VEC_ERR_GM_ADDR_OVFL_T0\n507015\nmega_moe.hpp:388 mega_moe.hpp:412\n"
    )
    out = handoff.snapshot(run=tmp_path)
    assert out["check"] == "REVIEW_DEVICE"
    assert out["manual_ep8"]["device_signals"] == ["507015", "EC355", "VEC_ERR_GM_ADDR_OVFL_T0"]
    assert "source_count_waits" not in out["manual_ep8"]
    assert not handoff.signals(b"aec355b ec3410 0x507015ff 5070150")


def test_locked_metadata_waits():
    # Confirm the labels against the four printf sites in the pinned header, if present.
    from rsi import upstream

    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("optional pinned POD source check")
    source = upstream.read_bundle(upstream.DEFAULT)["pod/deep_gemm/include/deep_gemm/comm/mega_moe.hpp"]
    lines = source.splitlines()
    for site, signal in {
        241: "POD_PRIOR_RETIREMENT",
        388: "POD_LOCAL_EPOCH",
        412: "POD_SOURCE_COUNT",
        503: "POD_METADATA_COUNT",
    }.items():
        assert "DG_SIMT_WAIT_UNTIL" in lines[site - 1]
        template = lines[site].encode()
        assert not handoff.signals(template)  # a compiler excerpt is not a device wait
        assert handoff.signals(template.replace(b"%u", b"1")) == {signal}


def test_rank_interleaving_and_incomplete_evidence(tmp_path, monkeypatch, capsys):
    (tmp_path / "commit").write_text("a" * 40)
    path = tmp_path / "output.log"
    path.write_bytes(
        b"[rank0]: MegaMoE source count timeout: core=1 expert=1 source=7\r\n"
        b"[rank7]:MegaMoE source count timeout: core=12 expert=44 source=7\n"
        b"private\n[rank0]:\nMegaMoE source count timeout: core=1 expert=1 source=7\n"
        b"[rank2]: MegaMoE source count timeout: core=0 expert=1 source=6\n"
        b"[rank9]: MegaMoE source count timeout: core=1 expert=1 source=0\n"
        b"[rank3]: MegaMoE source count timeout: core=1 expert=1 source=2 mixed\n"
        b"MegaMoE metadata count timeout: rank=3 core=1 packed_count=0xdeadbeef\n"
        b"MegaMoE source count timeout: core=1 expert=\xff\n" + b"x" * 13000
    )
    monkeypatch.setattr(sys, "argv", ["handoff.py", "--run", str(tmp_path)])
    handoff.main()
    printed = capsys.readouterr()
    assert not printed.err
    assert all(
        value not in printed.out for value in ("private", "deadbeef", "expert=", "rank0", str(tmp_path))
    )
    result = json.loads(printed.out)
    assert result["check"] == "REVIEW_DEVICE"
    report = result["manual_ep8"]
    assert report["device_signals"] == ["POD_METADATA_COUNT", "POD_SOURCE_COUNT"]
    assert report["source_count_waits"] == dict(
        messages=7, unknown=5, remote=1, sender_bypasses_epoch=1, receiver_passed_epoch=1
    )


def test_all_ep8_wait_coordinates():
    raw = b"".join(
        f"[rank{d}]: MegaMoE source count timeout: core={e % 32} expert={e} source={s}\n".encode()
        for d in range(8)
        for s in range(8)
        for e in range(48)
    )
    assert handoff.count_waits(raw) == dict(
        messages=3072, unknown=0, remote=2688, sender_bypasses_epoch=256, receiver_passed_epoch=1408
    )


def test_recorded_build_pair(tmp_path):
    (tmp_path / "commit").write_text("a" * 40)
    first = b"b" * 64 + b"  build/backbone40.so\r\n"
    second = b"c" * 64 + b"  build/pod_ep8.so\r\n"
    log = tmp_path / "output.log"
    log.write_bytes(b"private\n" + first + second + b"507015\n")
    report = handoff.trial(tmp_path)
    assert report["build_sha256_prefixes"] == dict(backbone40="b" * 12, pod_ep8="c" * 12)
    assert report["commit"] == "a" * 12
    for data in (b"", first, second + first, first + b"gap\n" + second, (first + second) * 2):
        log.write_bytes(data)
        assert handoff.trial(tmp_path)["build_sha256_prefixes"] is None
