"""Replay B64 POD route words at both consumers without accessing device memory."""

import subprocess
from pathlib import Path

from rsi import check_pod_ub as pod
from rsi import upstream
from rsi.test.test_ep8_progress import locked_pod_header

ROOT = Path(__file__).resolve().parents[2]


def test_route_consumers(tmp_path):
    header = locked_pod_header(tmp_path)
    stage, comm = header("mega_moe.hpp"), header("comm/mega_moe.hpp")
    assert upstream.digest(stage) == pod.STAGE_SHA

    # Extract the real address expressions. Never dereference a corrupt index.
    select = pod.select
    inverse = select(comm, (538, 538)).strip()
    assert inverse.startswith("*kWorkspace.token_dst_metadata.get_ptr(")
    assert (
        select(stage, (2096, 2097))
        .strip()
        .endswith(
            "kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));"
        )
    )
    parts = {
        "stride": select(comm, (23, 36)),
        "send": select(comm, (365, 383)),
        "lookup": select(comm, (523, 526), (528, 536)),
        "inverse": "return " + inverse[1:].split(" = ")[0] + ";",
        "pull": select(stage, (2030, 2036), (2099, 2099), (2109, 2109)),
        "acts": select(stage, (2112, 2112), (2120, 2120)),
        "combine": select(stage, (2151, 2170)),
        "unpack": select(stage, (2415, 2417)),
    }
    for key, snippet in parts.items():
        (tmp_path / (key + ".inc")).write_text(snippet + "\n")
    exe = tmp_path / "ep8_routes"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "tests/host/ep8_routes.cpp", "-o", exe],
        check=True,
        cwd=ROOT,
    )
    subprocess.run([exe], check=True)
