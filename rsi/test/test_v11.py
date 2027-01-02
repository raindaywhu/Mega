"""Offline v11 accounting, binary receipts and control/experiment order."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rsi import mpmd
from rsi.backbone_receipt import validate
from rsi.test.test_v10 import make_run
from rsi.v10_abba import compare

ROOT = Path(__file__).resolve().parents[2]


def test_v11_counts():
    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    totals = dict(
        lean=580,
        hc=500,
        rows=421,
        qkv=540,
        split=500,
        dma=580,
        wv=580,
        merged=460,
        balanced=460,
        fine=341,
        m32=533,
    )
    assert set(mpmd.V11_PROFILES) == set(totals)
    for name, value in totals.items():
        report = mpmd.v11_counts(stages, name)
        assert report["identified_collectives"] == value
        assert report["hc_min_ticket_reads"] == (30336 if name in ("rows", "fine") else 0)
        assert report["qkv_min_ticket_reads"] == (3600 if name in ("split", "fine") else 0)
        assert report["extra_wo_weight_bytes"] == (2880 * 1024**2 if name == "m32" else 0)
        assert report["wv_weight_passes"] == (2 if name == "m32" else 1)
        assert report["wv_l0b_bytes"] <= 65536
        if name in ("wv", "balanced", "fine"):
            assert (report["wv_pre_tail_mad"], report["wv_mad_per_core"]) == (4, 128)
        if name in ("dma", "lean"):
            assert (report["wv_pre_tail_mad"], report["wv_mad_per_core"]) == (0, 64)
    with pytest.raises(ValueError):
        mpmd.v11_counts(stages[:-4], "fine")


def test_v11_runner(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("v10", "v11"):
        shutil.copyfile(ROOT / f"scripts/{name}.sh", scripts / f"{name}.sh")
    (scripts / "v8.sh").write_text(
        'echo "$1 $MEGA_V11_PROFILE $MEGA_V10_PROFILE $MEGA_V11_HC$MEGA_V11_QKV$MEGA_V11_WV $MEGA_V10_SAMPLES"\n[[ $MEGA_V11_PROFILE != "${STOP:-}" ]]\n'
    )
    cmd = ["bash", str(scripts / "v11.sh")]
    expected = [f"ep8 {name} {outer} {h}{q}{w} 0" for name, (outer, (h, q, w)) in mpmd.V11_PROFILES.items()]
    matrix = [*cmd, "ep8", "matrix"]
    assert subprocess.check_output(matrix, text=True).splitlines() == expected
    fail = subprocess.run(matrix, capture_output=True, text=True, env={**os.environ, "STOP": "rows"})
    assert fail.returncode and fail.stdout.splitlines() == expected[:3]
    assert (
        subprocess.check_output(
            [*cmd, "bench"], text=True, env={**os.environ, "MEGA_V11_SAMPLES": "31"}
        ).strip()
        == "ep8 balanced lean 111 31"
    )
    for args in (
        ["abba", "lean"],
        ["abba", "bad"],
        ["abba", "wv", "wv"],
        ["abba", "matrix"],
        ["ep8", "bad"],
    ):
        assert subprocess.call([*cmd, *args]) == 2


def v11_run(run, profile):
    outer, switches = mpmd.V11_PROFILES[profile]
    make_run(run, outer)
    records = []
    for i in range(8):
        path = run / f"rank{i}.json"
        r = json.loads(path.read_text())
        r["inner"] = dict(zip(("hc", "qkv", "wv"), switches, strict=True))
        path.write_text(json.dumps(r))
        records.append(r)
    (run / "summary.json").write_text(json.dumps(validate("ep8", records, "b" * 64)))
    return records


def test_v11_abba(tmp_path):
    runs = [tmp_path / str(i) for i in range(4)]
    for run, name in zip(runs, ("dma", "wv", "wv", "dma"), strict=True):
        records = v11_run(run, name)
    (tmp_path / "runs").write_text("\n".join(map(str, runs)))
    report = compare(tmp_path, "wv", "dma")
    assert report["control"] == "dma" and report["candidate"] == "wv" and not report["service_verified"]
    for bad in ("fine", "lean", "m32"):
        with pytest.raises(ValueError, match="v11"):
            compare(tmp_path, bad, "dma")
    records[-1]["inner"]["wv"] = 1
    with pytest.raises(ValueError, match="mixed v11"):
        validate("ep8", records, "b" * 64)
    for r in records:
        r["tiles"]["w"] = 32
    with pytest.raises(ValueError, match="invalid v11"):
        validate("ep8", records, "b" * 64)
