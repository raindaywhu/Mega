import sys

import pytest

from rsi import check_inter_sync as check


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
