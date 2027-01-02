"""Run locked non-LL combine control flow with host DMA and event spies."""

import subprocess
from pathlib import Path

import pytest

from rsi import check_pod_ub as pod
from rsi import device, upstream
from rsi.test.test_ep8_progress import locked_pod_header

ROOT = Path(__file__).resolve().parents[2]


def test_combine_resume(tmp_path):
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("requires pinned POD bundle to replay the actual generator")
    header = locked_pod_header(tmp_path)
    stage = header("mega_moe.hpp")
    assert upstream.digest(stage) == pod.STAGE_SHA
    files = device.generate(upstream.read_bundle(upstream.DEFAULT))
    actual = files["include/deep_gemm_pod/mega_moe.hpp"]
    assert upstream.digest(actual) in (pod.STAGE_SHA, pod.BOUNDED_SHA)
    # Only the declaration of the early AIV1 buffer may differ in the candidate.
    old = pod.select(stage, (1694, 1694))
    before, after = stage.split(old)
    assert actual.startswith(before) and actual.endswith(after)
    active = actual[len(before) : -len(after)]
    select = pod.select
    # Elide the low-latency, sentinel, RMSNorm and timer paths. Keep the
    # non-LL token scan, ordered loads, event pairs, output store and cursor.
    parts = {
        "ptr": select(header("ascend/tile_ptr.hpp"), (58, 67), (73, 79)),
        "decl": select(stage, (105, 106), (121, 121), (123, 123), (130, 130), (156, 187)),
        "plan": select(stage, (1646, 1647), (1664, 1693)),
        "active": active,
        "advance": select(
            stage,
            (230, 233),
            (238, 243),
            (245, 245),
            (247, 248),
            (254, 255),
            (260, 261),
            (279, 284),
            (288, 299),
            (605, 634),
            (649, 653),
            (656, 659),
            (663, 663),
            (666, 666),
            (707, 717),
            (719, 735),
        ),
    }
    for name, part in parts.items():
        (tmp_path / (name + ".inc")).write_text(part)
    exe = tmp_path / "combine"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-fno-strict-aliasing",
            f"-I{tmp_path}",
            f"-DBOUNDED={int(active != old)}",
            "tests/host/ep8_combine.cpp",
            "-o",
            exe,
        ],
        check=True,
        cwd=ROOT,
    )
    result = subprocess.check_output([exe], text=True)
    assert result.strip() == "host_only cases=384 control_end=250944 bounded_end=222272"
