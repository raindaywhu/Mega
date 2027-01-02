"""Use the staged candidate, not an independently coded owner predicate."""

import subprocess
from pathlib import Path

import pytest

from rsi import device, upstream

ROOT = Path(__file__).resolve().parents[2]


def test_owner_dispatch(tmp_path):
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("requires verified POD source bundle")
    bank = upstream.read_bundle(upstream.DEFAULT)
    pkg = device.package(bank)
    root = "include/deep_gemm_pod/"
    name = "comm/mega_moe.hpp"
    base = device.pod_header(bank["pod/" + device.DG_ROOT + name], name)
    comm = pkg["files"][root + name]
    assert comm == device.pod_owner_dispatch(base)
    assert device.pod_reference_comm(comm) == base
    with pytest.raises(ValueError):
        device.pod_owner_dispatch(comm)
    with pytest.raises(ValueError):
        device.pod_reference_comm(comm.replace("!kOwnerInit and", "false and"))
    assert device.pod_reference_comm(comm + "// drift") != base
    # From the pre-count rendezvous through count reception, clearing, 503
    # and inverse writes, the entire suffix must match the pinned original.
    fence = "            asc_threadfence();\n            asc_syncthreads();\n            send_counts();"
    assert comm.count(fence) == 1
    assert comm[comm.index(fence) :] == base[base.index(fence) :]
    stage = "        // Retire each core's staging"
    wait = "            if (!kOwnerInit and core_idx != 0"
    assert (
        comm[comm.index(stage) : comm.index(wait)]
        == base[base.index(stage) : base.index("            if (core_idx != 0 and thread_idx == 0)")]
    )
    for h in ("common.hpp", "layout/sym_buffer.hpp", "layout/mega_moe.hpp"):
        dst = tmp_path / "deep_gemm_pod" / h
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(pkg["files"][root + h])

    def part(label, start, end):
        pos = comm.index(start)
        (tmp_path / (label + ".inc")).write_text(comm[pos : comm.index(end, pos)] + "\n")

    part(
        "config",
        "#if defined(MEGA_BACKBONE) && !MEGA_POD_PACKED_COMBINE",
        "    constexpr uint32_t kNumWarps",
    )
    part("range", "const uint32_t expert_begin = core_idx", "// Local staging")
    part("init", "if (kOwnerInit && expert_idx", "#endif")
    part("publish", wait, fence)
    part("reply", "*kWorkspace.token_dst_metadata.get_ptr(src_base,", "\n")
    exe = tmp_path / "owner"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "tests/host/ep8_owner.cpp", "-o", exe],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([exe], check=True)
