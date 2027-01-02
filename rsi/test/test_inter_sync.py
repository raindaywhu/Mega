import json
import subprocess
import sys
from pathlib import Path

import pytest

from rsi import check_inter_sync as check
from rsi import mpmd


def prepare_model(root, tmp_path):
    src = (root / "csrc/target40/flash_wo.hpp").read_text()
    start = src.index("__aicore__ inline void join_grid()")
    end = src.index("\n}", start) + 2
    (tmp_path / "join_grid.inc").write_text(src[start:end])
    entry = (root / "csrc/target40/backbone_entry.hpp").read_text()
    start = entry.index("__aicore__ inline void reset_step(")
    (tmp_path / "reset.inc").write_text(entry[start : entry.index("\n}", start) + 2])
    target = (root / "csrc/target40/tpot41_b64.hpp").read_text()
    assert target.index("if (li==0) reset_step(ready);") < target.index("pre_attention(rec,li")
    spec = json.loads((root / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    outer = mpmd.V11_PROFILES[mpmd.V12_PROFILES["pipe"][0]][0]
    scopes = mpmd.v10_scopes(stages, outer)
    edges = {
        "vector": "Vector",
        "heads": "Heads",
        "team": "Team",
        "scales": "Scales",
        "cols": "OutputCols",
        "ticket": "Ticket",
        "retired": "LocalRelease",
        "tail": "Tail",
    }
    plan = []
    for stage in stages:
        name = stage["id"]
        scope = scopes[name]
        plan.append("pipe_only" if scope == "pipe" else f"handoff<v9::{edges[scope]}>")
        # run_expert() copies routes and calls join_grid only in capture mode.
        if name.endswith(".gate"):
            assert scope == "vector"
            plan.append("capture")
    assert len(stages) == 319 and plan.count("capture") == 40
    assert plan.count("handoff<v9::Vector>") == 108
    (tmp_path / "plan.inc").write_text(",\n".join(plan))


def test_flag3_publication_and_reentry(tmp_path):
    root = Path(__file__).resolve().parents[2]
    prepare_model(root, tmp_path)
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-pthread",
            "-O2",
            "-I.",
            f"-I{root}/csrc",
            str(root / "tests/host/inter_sync.cpp"),
            "-o",
            "inter_sync",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["./inter_sync"], cwd=tmp_path, check=True, timeout=60)


def test_distinguish_arrive_from_wait():
    source = r"""// asc_sync_inter_arrive(PIPE_S, 3);
    /* asc_sync_inter_arrive(PIPE_S, 0); */
    auto text = R"ex("asc_sync_inter_arrive(PIPE_S, 1)")ex";
    const char* s = "asc_sync_inter_arrive(PIPE_S, 3)";
    asc_sync_inter_wait(PIPE_S,3);
    AscendC::CrossCoreSetFlag<4,PIPE_S>(12);
    asc_sync_inter_arrive(PIPE_MTE3, 3);
    asc_sync_inter_arrive(PIPE_FIX, 3);
    asc_sync_inter_arrive(PIPE_V, 0);
    asc_sync_inter_arrive(PIPE_MTE2, 1);
    ::asc_sync_inter_arrive /* multi
        line */ ( (PIPE_S), 3 );
    asc_sync_inter_arrive(\
        PIPE_S,3);
    my_asc_sync_inter_arrive(PIPE_S, 2);
    """
    assert check.inspect_source(source) == (6, [11, 13])


def test_candidate_and_generated(tmp_path, monkeypatch, capsys):
    src = tmp_path / "csrc"
    folder = src / "target40"
    folder.mkdir(parents=True)
    (src / "backbone40.asc").touch()
    monkeypatch.setattr(sys, "argv", ["check_inter_sync", "--root", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2
    for file in ("v9_sync.hpp", "flash_wo.hpp"):
        (folder / file).write_text("asc_sync_inter_arrive(PIPE_S, 3);\nasc_sync_inter_wait(PIPE_S, 3);")
    assert check.main() == 1
    output = capsys.readouterr().out
    for file in ("v9_sync.hpp", "flash_wo.hpp"):
        assert f"csrc/target40/{file}:1" in output
        path = folder / file
        path.write_text(path.read_text().replace("PIPE_S", "PIPE_MTE3", 1))
    assert check.main() == 0
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--generated"])
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2
    header = tmp_path / "build/reuse/include/deep_gemm/mega_moe.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("asc_sync_inter_arrive(PIPE_MTE2, id); asc_sync_inter_wait(PIPE_S, id);")
    with pytest.raises(SystemExit) as exc:
        check.main()
    assert exc.value.code == 2
    pod = header.parents[1] / "deep_gemm_pod/mega_moe.hpp"
    pod.parent.mkdir()
    pod.write_text("asc_sync_inter_arrive(PIPE_MTE3, id);")
    assert check.main() == 0
    header.with_suffix(".inc").write_text("asc_sync_inter_arrive(PIPE_S,3);")
    assert check.main() == 1


def test_line_splicing():
    source = r"""// ignored \
    asc_sync_inter_arrive(PIPE_S, 1);
    asc_sync_inter_arri\
ve(PIPE_\
S, 2);
    asc_sync_inter_arrive(PIPE_S, 3);
    """
    assert check.inspect_source(source) == (2, [3, 6])
