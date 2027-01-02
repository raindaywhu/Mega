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
    import os
    from pathlib import Path

    from rsi import device, upstream

    key = "pod/deep_gemm/include/deep_gemm/comm/mega_moe.hpp"
    if (upstream.DEFAULT / "files.json").exists():
        source = upstream.read_bundle(upstream.DEFAULT)[key]
    elif "MEGA_TEST_REUSE" in os.environ:
        path = Path(os.environ["MEGA_TEST_REUSE"]) / "include/deep_gemm_pod/comm/mega_moe.hpp"
        source = (
            device.pod_reference_comm(path.read_text())
            .replace("deep_gemm_pod", "deep_gemm")
            .replace("MEGA_POD_", "DEEP_GEMM_")
        )
        assert upstream.digest(source) == upstream.HASHES[key]
    else:
        pytest.skip("optional pinned POD source check")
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
    assert report["count_sectors_if_aligned"] == dict(
        split_messages=0,
        single_messages=2,
        unknown=5,
        distinct_split=0,
        distinct_single=2,
        split_with_both_senders=0,
    )


def test_all_ep8_wait_coordinates(tmp_path):
    raw = b"".join(
        f"[rank{d}]: MegaMoE source count timeout: core={e % 32} expert={e} source={s}\n".encode()
        for d in range(8)
        for s in range(8)
        for e in range(48)
    )
    assert handoff.count_waits(raw) == dict(
        messages=3072, unknown=0, remote=2688, sender_bypasses_epoch=256, receiver_passed_epoch=1408
    )
    (tmp_path / "commit").write_text("a" * 40)
    (tmp_path / "output.log").write_bytes(raw)
    for owner in (False, True):
        assert handoff.trial(tmp_path, owner_init=owner)["count_sectors_if_aligned"] == dict(
            split_messages=1024,
            single_messages=2048,
            unknown=0,
            distinct_split=32,
            distinct_single=96,
            split_with_both_senders=32,
        )


def test_sector_coverage_keeps_source_destination_and_tail_separate(tmp_path):
    (tmp_path / "commit").write_text("a" * 40)
    log = tmp_path / "output.log"

    def line(d, s, e):
        return f"[rank{d}]: MegaMoE source count timeout: core={e % 32} expert={e} source={s}\n".encode()

    raw = line(1, 0, 15) * 2 + line(1, 1, 16) + line(3, 0, 31) + line(1, 0, 32) + line(1, 0, 47)
    log.write_bytes(raw + b"MegaMoE source count timeout: incomplete\n")
    assert handoff.trial(tmp_path)["count_sectors_if_aligned"] == dict(
        split_messages=4,
        single_messages=2,
        unknown=1,
        distinct_split=3,
        distinct_single=1,
        split_with_both_senders=0,
    )
    log.write_bytes(raw + line(1, 0, 16))
    assert handoff.trial(tmp_path)["count_sectors_if_aligned"]["split_with_both_senders"] == 1
    log.write_bytes(b"MegaMoE metadata count timeout: rank=1 core=0 packed_count=0x0\n")
    assert "count_sectors_if_aligned" not in handoff.trial(tmp_path)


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


def test_l0_offsets_one_forward(tmp_path):
    (tmp_path / "commit").write_text("b" * 40)
    lines = [
        (f"[rank{r}]: " if c % 2 else "") + f"MEGA_L0_OFFSETS rank={r} core={c} compared=8 different=0"
        for r in range(8)
        for c in range(12)
    ]

    def run(rows, check="REVIEW_DEVICE"):
        (tmp_path / "output.log").write_text("\r\n".join(rows))
        snap = handoff.snapshot(run=tmp_path)
        assert snap["check"] == check
        assert all(x not in json.dumps(snap) for x in ("rank=", "core=", "private", "rank3"))
        return snap["manual_ep8"].get("l0_offsets")

    ok = run(lines[::-1], "SNAPSHOT_ONLY")
    assert ok == dict(
        senders=96, compared=768, different=0, duplicates=0, conflicts=0, malformed=0, status="MATCH"
    )
    failure = lines[0][:-1] + "8"
    assert run([failure, *lines[1:]]) == dict(ok, status="MISMATCH", different=8)
    assert run(lines[:-1]) == dict(ok, status="INCOMPLETE", senders=95, compared=760)
    assert run(lines * 2) == dict(ok, status="INCOMPLETE", duplicates=96)
    assert run(lines + [failure]) == dict(ok, status="INCOMPLETE", duplicates=1, conflicts=1, compared=760)
    for bad in (
        "[rank3]: " + lines[0],
        lines[0] + " private",
        lines[0][:-1] + "9",
        lines[0].replace("=8 ", "=7 "),
    ):
        assert run(lines + [bad]) == dict(ok, status="INCOMPLETE", malformed=1)
    assert run(["private"], "SNAPSHOT_ONLY") is None
    assert run(lines + ["EC355"]) == ok


def test_ep8_scalar_waits(tmp_path):
    (tmp_path / "commit").write_text("c" * 40)
    path = tmp_path / "output.log"
    path.write_bytes(b"ec334 EC286\n")
    snap = handoff.snapshot(run=tmp_path)
    assert snap["check"] == "REVIEW_DEVICE"
    assert snap["manual_ep8"]["device_signals"] == ["EC286", "EC334"]
    assert "scalar_waits" not in snap["manual_ep8"]
    assert not handoff.signals(b"MegaMoE peer wait timeout: rank=%u\nMegaMoE local wait timeout: rank=%u")
    peer = b"MegaMoE peer wait timeout: rank=4 aiv=7 peer=7 prefix=0xdeadbeef wait_done="
    path.write_bytes(
        b"MegaMoE local wait timeout: rank=5 core=20\n"
        b"[rank4]: " + peer + b"1\r\n" + peer + b"0\n"
        b"[rank5]: "
        + peer
        + b"0\n"
        + peer.replace(b"aiv=7", b"aiv=63")
        + b"1\n"
        + peer
        + b"0 private\n"
        + peer
        + b"1\n"
    )
    snap = handoff.snapshot(run=tmp_path)
    assert snap["check"] == "REVIEW_DEVICE"
    assert snap["manual_ep8"]["scalar_waits"] == dict(
        local_unspecified=1, reduce_poll=1, final_peer=2, peer_unknown=3
    )
    assert all(x not in json.dumps(snap) for x in ("private", "deadbeef", "aiv=", "rank=", "peer="))


def test_owner_init_waits_are_not_legacy_epoch_evidence(tmp_path, monkeypatch, capsys):
    (tmp_path / "commit").write_text("a" * 40)
    first = b"[rank0]: MegaMoE source count timeout: core=0 expert=0 source=2\n"
    # Same sender, different slot. A different destination can share that sender
    # only if its global expert is still in the same 32-expert interval.
    more = (
        b"[rank0]: MegaMoE source count timeout: core=1 expert=1 source=2\n"
        b"[rank0]: MegaMoE source count timeout: core=15 expert=47 source=2\n"
        b"[rank1]: MegaMoE source count timeout: core=0 expert=0 source=2\n"
        b"[rank0]: MegaMoE source count timeout: core=1 expert=1 source=0\n"
        b"MegaMoE source count timeout: private\n"
    )
    path = tmp_path / "output.log"
    path.write_bytes(first * 2 + more)
    monkeypatch.setattr(sys, "argv", ["handoff", "--run", str(tmp_path), "--owner-init"])
    handoff.main()
    printed = capsys.readouterr()
    assert not printed.err and not any(x in printed.out for x in ("private", "rank0", "source=", "expert="))
    result = json.loads(printed.out)
    assert result["check"] == "REVIEW_DEVICE"
    run = result["manual_ep8"]
    assert run["owner_init_selected"] and not run["unexpected_epoch_wait"]
    assert run["source_count_waits"] == dict(
        messages=7, unknown=1, remote=5, distinct_senders=3, distinct_words=5
    )
    assert "receiver_passed_epoch" in handoff.trial(tmp_path)["source_count_waits"]
    path.write_bytes(b"MegaMoE local route initialization timeout: rank=1 core=1\n")
    assert handoff.trial(tmp_path, owner_init=True)["unexpected_epoch_wait"]
    monkeypatch.setattr(sys, "argv", ["handoff", "--owner-init"])
    with pytest.raises(SystemExit) as exc:
        handoff.main()
    assert exc.value.code == 2


def test_owner_init_exhaustive_coordinates():
    raw = b"".join(
        f"[rank{d}]: MegaMoE source count timeout: core={e % 32} expert={e} source={s}\n".encode()
        for d in range(8)
        for s in range(8)
        for e in range(48)
    )
    assert handoff.count_waits(raw, owner_init=True) == dict(
        messages=3072, unknown=0, remote=2688, distinct_senders=96, distinct_words=3072
    )


def test_route_guard_sites_are_fixed_labels(tmp_path):
    (tmp_path / "commit").write_text("a" * 40)
    path = tmp_path / "output.log"
    path.write_bytes(
        b"[rank3]: MEGA_EP8_ROUTE_OOB site=send\r\n"
        b"MEGA_EP8_ROUTE_OOB site=inverse\n"
        b"MEGA_EP8_ROUTE_OOB site=pull"
    )
    out = handoff.snapshot(run=tmp_path)
    assert out["check"] == "REVIEW_DEVICE"
    assert out["manual_ep8"]["device_signals"] == ["POD_ROUTE_INVERSE", "POD_ROUTE_PULL", "POD_ROUTE_SEND"]
    assert "rank3" not in json.dumps(out)
    assert not handoff.signals(
        b'printf("MEGA_EP8_ROUTE_OOB site=send\\n");\n'
        b"MEGA_EP8_ROUTE_OOB site=pull_extra\nMEGA_EP8_ROUTE_OOB site=other\n"
    )


def test_synthetic_l0_is_explicit_and_deduplicated(tmp_path, monkeypatch, capsys):
    (tmp_path / "commit").write_text("a" * 40)
    lines = [
        f"[rank{d}]: MegaMoE source count timeout: core={e % 32} expert={e} source={s}\n"
        for d in range(8)
        for s in range(8)
        for e in range(48)
    ]
    (tmp_path / "output.log").write_text(
        "".join(lines) + lines[0] + lines[-1] + "MegaMoE source count timeout: private\n"
    )
    assert "if_synthetic_l0" not in handoff.trial(tmp_path)
    monkeypatch.setattr(sys, "argv", ["handoff", "--run", str(tmp_path), "--fixture-l0"])
    handoff.main()
    printed = capsys.readouterr().out
    assert "private" not in printed and "source=" not in printed
    assert json.loads(printed)["manual_ep8"]["if_synthetic_l0"] == dict(
        distinct_expected_zero=3024, distinct_expected_nonzero=48, unknown_messages=1
    )
    monkeypatch.setattr(sys, "argv", ["handoff", "--fixture-l0"])
    with pytest.raises(SystemExit):
        handoff.main()
