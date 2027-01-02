"""B64 policy, ticket cost, launch path and audit failures for v12."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rsi import mpmd, v12
from rsi.backbone_receipt import validate
from rsi.test.test_v11 import v11_run
from rsi.v10_abba import compare

ROOT = Path(__file__).resolve().parents[2]


def test_counts():
    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    totals = dict(
        base=460,
        merged=420,
        range=380,
        stripe=420,
        compact=420,
        lead2=460,
        lead4=460,
        both=340,
        pipe=340,
        wide=340,
        m64=460,
        direct=340,
        fine0=341,
        fine=221,
    )
    assert set(mpmd.V12_PROFILES) == set(totals)
    for name, expected in totals.items():
        r = mpmd.v12_counts(stages, name)
        assert r["identified_collectives"] == expected
        assert r["wv_weight_passes"] == 1 and not r["extra_wo_weight_bytes"]
        assert r["wo_min_ticket_reads"] == (6400 if r["wo_mid"] == 0 else 0)
        assert r["qa_min_ticket_reads"] == (
            10240
            if name in ("compact", "wide")
            else 12480
            if name in ("stripe", "both", "pipe", "direct", "fine")
            else 0
        )
        assert r["wv_pre_tail_mad"] == dict(
            m64=0, direct=0, lead2=8, lead4=16, pipe=16, wide=16, fine=16
        ).get(name, 4)
        assert r["extra_wv_l1_b_bytes"] == max(0, r["wv_l1_b_loads_per_core"] - 64) * 16384 * 40 * 32
    assert mpmd.v12_counts(stages, "fine")["internal"]["qkv_internal"] == 0
    assert mpmd.v12_counts(stages, "pipe")["internal"]["qkv_internal"] == 40

    def fields(key):
        base, edges = mpmd.V12_PROFILES[key]
        return mpmd.V11_PROFILES[base][1] + edges

    for a, b in v12.PAIRS:
        assert sum(x != y for x, y in zip(fields(a), fields(b), strict=True)) == 1


def bundle(path, name):
    base, policy = mpmd.V12_PROFILES[name]
    records = v11_run(path, base)
    for i, r in enumerate(records):
        r["pipeline"] = dict(zip(("wo", "qa", "lead"), policy, strict=True))
        (path / f"rank{i}.json").write_text(json.dumps(r))
    (path / "summary.json").write_text(json.dumps(validate("ep8", records, "b" * 64)))
    return records


def test_receipts(tmp_path):
    runs = [tmp_path / str(i) for i in range(4)]
    for run, name in zip(runs, ("both", "pipe", "pipe", "both"), strict=True):
        records = bundle(run, name)
    (tmp_path / "runs").write_text("\n".join(map(str, runs)))
    report = compare(tmp_path, "v12-pipe", "v12-both")
    assert report["control"] == "v12-both" and not report["service_verified"]
    for args in (("v12-wide", "v12-both"), ("balanced", "lean"), ("v12-pipe", "both")):
        with pytest.raises(ValueError, match="v12"):
            compare(tmp_path, *args)
    records[-1]["pipeline"]["lead"] = 2
    with pytest.raises(ValueError, match="mixed v12"):
        validate("ep8", records, "b" * 64)
    for r in records:
        r["pipeline"]["lead"] = 4
        r["inner"]["wv"] = 0
    with pytest.raises(ValueError, match="invalid v12"):
        validate("ep8", records, "b" * 64)


def test_abba_rejects_mixed_entry_points(tmp_path):
    from rsi.tpot41 import REVISION

    runs = [tmp_path / str(i) for i in range(4)]
    for run, name in zip(runs, ("both", "pipe", "pipe", "both"), strict=True):
        records = bundle(run, name)
        if name == "pipe":
            for i, record in enumerate(records):
                record["tpot41_target"] = REVISION
                (run / f"rank{i}.json").write_text(json.dumps(record))
            (run / "summary.json").write_text(json.dumps(validate("ep8", records, "b" * 64)))
    (tmp_path / "runs").write_text("\n".join(map(str, runs)))
    with pytest.raises(ValueError, match="drift"):
        compare(tmp_path, "v12-pipe", "v12-both")


def test_cli(tmp_path):
    p = tmp_path / "scripts"
    p.mkdir()
    for name in ("v10", "v11", "v12"):
        shutil.copy(ROOT / f"scripts/{name}.sh", p)
    (p / "v8.sh").write_text("""set -eu
echo "$1 $MEGA_V12_PROFILE $MEGA_V11_PROFILE $MEGA_V12_WO$MEGA_V12_QA$MEGA_V12_LEAD $MEGA_V10_SAMPLES"
[[ $MEGA_V12_PROFILE != "${STOP:-}" ]]
if [[ -n ${MEGA_V10_ABBA:-} ]]; then
    dest=$(mktemp -d "$PWD/trial-XXXXXX")
    rmdir "$dest"
    python3 -c 'from pathlib import Path; import sys; from rsi.test.test_v12 import bundle; bundle(Path(sys.argv[1]),sys.argv[2])' "$dest" "$MEGA_V12_PROFILE"
    echo "$dest" >>"$MEGA_V10_ABBA/runs"
fi
""")

    def cli(*args, stop=""):
        return subprocess.run(
            ["bash", "scripts/v12.sh", *args],
            cwd=tmp_path,
            env=dict(
                os.environ,
                STOP=stop,
                PYTHONPATH=str(ROOT) + os.pathsep + os.getenv("PYTHONPATH", ""),
                MEGA_V12_SAMPLES="21",
            ),
            capture_output=True,
            text=True,
        )

    expected = [f"ep8 {name} {base} {w}{q}{k} 0" for name, (base, (w, q, k)) in mpmd.V12_PROFILES.items()]
    assert cli("ep8", "matrix").stdout.splitlines() == expected
    result = cli("ep8", "matrix", stop="range")
    assert result.returncode and result.stdout.splitlines() == expected[:3]
    assert cli("bench").stdout.strip() == "ep8 pipe balanced 214 21"
    for args in (
        ("abba", "base"),
        ("abba", "pipe", "pipe"),
        ("bench", "pipe", "wide"),
        ("screen", "pipe"),
        ("ep8", "unknown"),
    ):
        assert cli(*args).returncode == 2
    result = cli("abba", "pipe", "both")
    assert result.returncode == 0, result.stderr
    saved = json.loads(next(tmp_path.glob("results/*/comparison.json")).read_text())
    assert [leg["profile"] for leg in saved["legs"]] == ["v12-both", "v12-pipe", "v12-pipe", "v12-both"]
