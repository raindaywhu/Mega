"""Use the generated sender, receiver and clear. No device or timing claims."""

import subprocess

import pytest

from rsi import check_pod_ub, device, upstream
from rsi.test.test_ep8_progress import ROOT, locked_pod_header


def test_isolated_slots(tmp_path):
    header = locked_pod_header(tmp_path, active_counts=True)
    comm = header("comm/mega_moe.hpp")
    assert comm.count("count_slot(") == 2
    control = device.pod_reference_comm(comm)
    raw = control.replace("deep_gemm_pod", "deep_gemm").replace("MEGA_POD_", "DEEP_GEMM_")
    assert upstream.digest(raw) == upstream.HASHES["pod/" + device.DG_ROOT + "comm/mega_moe.hpp"]
    with pytest.raises(ValueError):
        device.pod_reference_comm(comm.replace("word & 32u", "word & 16u"))
    assert comm.count("expert_recv_count.get_ptr(") == 3  # also one untouched slot-table store
    for name, a, b in (
        ("isolate", 171, 187),
        ("experts", 210, 211),
        ("send", 356, 361),
        ("receive", 425, 433),
    ):
        (tmp_path / (name + ".inc")).write_text(check_pod_ub.select(comm, (a, b)))
    for backbone, native, packed, urma, expected in (
        (1, 1, 0, 0, 1),
        (0, 1, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 1, 0, 1, 0),
    ):
        flags = [
            f"-DMEGA_POD_NATIVE_A4={native}",
            f"-DMEGA_POD_PACKED_COMBINE={packed}",
            f"-DMEGA_POD_COMBINE_URMA={urma}",
            f"-DEXPECTED={expected}",
        ]
        if backbone:
            flags.append("-DMEGA_BACKBONE=1")
        exe = tmp_path / "slots"
        subprocess.run(
            ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", *flags, "tests/host/ep8_slots.cpp", "-o", exe],
            check=True,
            cwd=ROOT,
        )
        subprocess.run([exe], check=True)
