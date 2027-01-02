"""Replay the locked native A4 scheduler, readiness checks and two metadata write orders."""

import os
import subprocess
from pathlib import Path

import pytest

from rsi import check_pod_ub, device, upstream

ROOT = Path(__file__).resolve().parents[2]


def locked_pod_header(tmp_path, *, active_counts=False):
    check_pod_ub.check_binding(ROOT)
    reuse = Path(os.environ.get("MEGA_TEST_REUSE", ROOT / "build/reuse"))
    include = reuse / "include/deep_gemm_pod"
    if (upstream.DEFAULT / "files.json").exists():
        bank = upstream.read_bundle(upstream.DEFAULT)

        def header(name):
            src = device.pod_header(bank["pod/" + device.DG_ROOT + name], name)
            if name == "comm/mega_moe.hpp" and not active_counts:
                return device.pod_reference_comm(src)
            return src
    elif (include / "scheduler/mega_moe.hpp").exists():
        base = check_pod_ub.headers(reuse)

        def header(name):
            if name in base:
                return base[name]
            text = (include / name).read_text()
            comm = name == "comm/mega_moe.hpp"
            original = device.pod_reference_comm(text) if comm else text
            raw = original.replace("deep_gemm_pod", "deep_gemm").replace("MEGA_POD_", "DEEP_GEMM_")
            assert upstream.digest(raw) == upstream.HASHES["pod/" + device.DG_ROOT + name]
            if comm and not active_counts:
                return original
            assert device.pod_header(raw, name) == text
            return text
    else:
        pytest.skip("requires locked POD bundle or MEGA_TEST_REUSE")

    for name in ("common.hpp", "layout/sym_buffer.hpp", "layout/mega_moe.hpp"):
        dst = tmp_path / "deep_gemm_pod" / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_text(header(name))

    return header


def test_shared_and_route_dependencies(tmp_path):
    header = locked_pod_header(tmp_path)
    # Slice only the pinned definitions, excluding device intrinsic headers.
    select = check_pod_ub.select
    sched = header("scheduler/mega_moe.hpp")
    comm = header("comm/mega_moe.hpp")
    stage = header("mega_moe.hpp")
    assert upstream.digest(stage) == check_pod_ub.STAGE_SHA
    parts = {
        "tasks": select(sched, (9, 15), (116, 197)),
        "ready": select(comm, (63, 78)),
        "arrivals": select(comm, (503, 504)),
        "init": select(comm, (257, 259)),
        "return": select(comm, (538, 538)),
        "route": select(stage, (290, 299)),
    }
    for name, text in parts.items():
        (tmp_path / (name + ".inc")).write_text(text)
    exe = tmp_path / "progress"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "tests/host/ep8_progress.cpp", "-o", exe],
        check=True,
        cwd=ROOT,
    )
    result = subprocess.check_output([exe], text=True)
    assert result.strip() == "host_only metadata=32 shared=18/18/20 overwrite=1"
