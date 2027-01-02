import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rsi import mpmd
from rsi.backbone_receipt import validate
from rsi.v10_abba import compare

ROOT = Path(__file__).resolve().parents[2]


def test_counts_and_perturbed_dependency():
    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    expected = [
        (220, 340),
        (188, 340),
        (188, 372),
        (148, 292),
        (148, 252),
        (108, 212),
        (69, 173),
        (69, 213),
        (69, 141),
        (108, 220),
    ]
    assert len(mpmd.V10_PROFILES) == len(expected)
    for profile, totals in zip(mpmd.V10_PROFILES, expected, strict=True):
        scopes = mpmd.v10_scopes(stages, profile)
        stats = mpmd.v10_counts(scopes, profile)
        assert (stats["cross_team"], stats["affected_collectives"]) == totals
        assert stats["unchanged_collectives"] == dict(
            qkv_internal=120, hc_epilogue=160, gate=40, payload_retirement=40
        )
        assert stats["extra_wo_weight_bytes"] == (
            2880 * 1024**2 if profile in ("wv", "out", "full", "single") else 0
        )
        assert stats["identified_collectives"] == totals[1] + 360
        assert stats["input_min_ticket_reads"] == (43680 if profile in ("full", "wide", "single") else 0)
        mpmd.v9_visibility(stages, scopes, 64, profile)
    for scope in ("scales", "heads", "cols", "rows", "vector"):
        bad = mpmd.v10_scopes(stages, "full")
        bad[next(k for k, v in bad.items() if v == scope)] = "team"
        with pytest.raises(ValueError):
            mpmd.v9_visibility(stages, bad, 64, "full")


def test_ladder(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/v10.sh", scripts / "v10.sh")
    (scripts / "v8.sh").write_text(
        'echo "$1 $MEGA_V10_PROFILE $MEGA_V10_Q $MEGA_V10_W $MEGA_V10_HC $MEGA_V10_SAMPLES"\n[[ $MEGA_V10_PROFILE != "${STOP:-}" ]]\n'
    )
    cmd = ["bash", str(scripts / "v10.sh"), "ep8", "matrix"]
    expected = [f"ep8 {name} {q} {w} {hc} 0" for name, (q, w, hc) in mpmd.V10_PROFILES.items()]
    assert subprocess.check_output(cmd, text=True).splitlines() == expected
    fail = subprocess.run(cmd, text=True, capture_output=True, env={**os.environ, "STOP": "wv"})
    assert fail.returncode and fail.stdout.splitlines() == expected[:5]
    assert (
        subprocess.check_output(
            [*cmd[:2], "bench", "full"], env={**os.environ, "MEGA_V10_SAMPLES": "21"}, text=True
        ).strip()
        == "ep8 full 2 32 2 21"
    )
    for args in (["abba", "v9"], ["abba", "matrix"], ["ep8", "unknown"]):
        assert subprocess.call([*cmd[:2], *args]) == 2


def make_run(run, profile):
    run.mkdir()
    (run / "commit").write_text("a" * 40)
    q, w, hc = mpmd.V10_PROFILES[profile]
    records = []
    for rank in range(8):
        scale = 2 if profile == "v9" else 1
        cases = [
            dict(case=name, final_relative_l2=0, routes=[384] * 40, output_sha256=digit * 64)
            for name, digit in zip(
                ("base", "repack", "changed_l0", "restore", "advance"), "01201", strict=True
            )
        ]
        r = dict(
            rank=rank,
            synthetic=True,
            binary="b" * 64,
            pages=257,
            roots=2,
            provenance={},
            sparse_policy="paired",
            schedule=dict(sync=3, peaks=1, ahead=1, window=1),
            tiles=dict(q=q, w=w, hc=hc),
            event_us=[(rank + 1) * scale, (12 - rank) * scale],
            cases=cases,
        )
        (run / f"rank{rank}.json").write_text(json.dumps(r))
        records.append(r)
    (run / "summary.json").write_text(json.dumps(validate("ep8", records, "b" * 64)))


@pytest.mark.parametrize(
    "error", ["timing", "nan", "policy", "hash", "stale", "source", "duplicate", "order", "sample_count"]
)
def test_abba(tmp_path, error):
    folders = [tmp_path / str(i) for i in range(4)]
    for run, profile in zip(folders, ("v9", "full", "full", "v9"), strict=True):
        make_run(run, profile)

    def save():
        (tmp_path / "runs").write_text("\n".join(map(str, folders)))

    save()
    result = compare(tmp_path, "full")
    assert result["legs"][1]["slowest_step_us"] == [8, 12]
    assert result["grouped"]["v9"] == dict(p50_us=16, p95_us=24)
    assert result["latency_reduction_percent"] == dict(p50=50, p95=50)
    assert not result["service_verified"]
    run = folders[1]
    path = run / "rank4.json"
    r = json.loads(path.read_text())
    if error == "timing":
        r["event_us"][0] = 0
    if error == "nan":
        r["event_us"][0] = float("nan")
    if error == "sample_count":
        r["event_us"].pop()
    if error == "hash":
        r["cases"][2]["output_sha256"] = "9" * 64
    if error == "policy":
        r["tiles"]["w"] = 64
    if error == "stale":
        r["event_us"][0] = 800
    if error == "source":
        (run / "commit").write_text("b" * 40)
    if error == "duplicate":
        folders[2] = run
    if error == "order":
        folders[0], folders[1] = folders[1], folders[0]
    save()
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        compare(tmp_path, "full")
