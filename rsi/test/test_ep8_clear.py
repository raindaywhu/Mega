"""Run the generated retirement stores and arrival predicate on typed host memory."""

import subprocess
from pathlib import Path

import pytest

from rsi import check_pod_ub, device, upstream

ROOT = Path(__file__).resolve().parents[2]


def test_deferred_clear(tmp_path):
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("requires verified POD source bundle")
    check_pod_ub.check_binding(ROOT)
    bank = upstream.read_bundle(upstream.DEFAULT)
    files = device.package(bank)["files"]
    root = "include/deep_gemm_pod/"
    name = "comm/mega_moe.hpp"
    base = device.pod_header(bank["pod/" + device.DG_ROOT + name], name)
    comm = files[root + name]
    assert comm == device.pod_defer_clear(base)
    assert device.pod_reference_comm(comm) == base
    with pytest.raises(ValueError):
        device.pod_defer_clear(comm)
    with pytest.raises(ValueError):
        device.pod_reference_comm(comm.replace("*word = 0;", "*word = 1;"))
    assert device.pod_reference_comm(comm + "// drift") != base
    for op in ("asc_syncthreads();", "asc_threadfence();", "DG_SIMT_WAIT_UNTIL(", "asc_atomic_add("):
        assert comm.count(op) == base.count(op)
    stage = files[root + "mega_moe.hpp"]
    assert upstream.digest(stage) == check_pod_ub.STAGE_SHA
    peer = "(rank_idx + step_idx) % kConfig.num_ranks"
    assert "combine_ready_prefix.get_ptr(buffer, rank_idx), " + peer in stage
    (tmp_path / "peer.inc").write_text(peer + "\n")
    for h in ("common.hpp", "layout/sym_buffer.hpp", "layout/mega_moe.hpp"):
        dst = tmp_path / "deep_gemm_pod" / h
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(files[root + h])

    def part(label, start, end):
        pos = comm.index(start)
        (tmp_path / (label + ".inc")).write_text(comm[pos : comm.index(end, pos)] + "\n")

    part(
        "config",
        "#if defined(MEGA_BACKBONE) && !MEGA_POD_PACKED_COMBINE",
        "    constexpr uint32_t kNumWarps",
    )
    part("immediate", "if constexpr (!kDeferredClear)", "prefix &= layout::kCountValueMask;")
    part("arrivals", "DG_SIMT_WAIT_UNTIL(((packed_count =", "\n    }")
    part("clear", "if constexpr (kDeferredClear)", "alignas(32) __ubuf__ uint32_t ub_expert_src_m_end")
    assert (
        comm.index("send_counts();")
        < comm.index("(prefix = *recv_count_ptr)")
        < comm.index("if constexpr (!kDeferredClear)")
        < comm.index("asc_atomic_add(kWorkspace.routed_m_block_count")
    )
    gate = comm.index("DG_SIMT_WAIT_UNTIL(((packed_count =")
    clear = comm.index("if constexpr (kDeferredClear)")
    assert comm[gate:clear].rstrip().endswith("asc_syncthreads();")
    assert comm[clear:].endswith(base[base.index("alignas(32) __ubuf__ uint32_t ub_expert_src_m_end") :])
    exe = tmp_path / "clear"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "tests/host/ep8_clear.cpp", "-o", exe],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([exe], check=True)
