"""Compile the actual source adapter with host spies. No device or model execution."""

import os
import re
from pathlib import Path

import pytest

from rsi import tpot41
from rsi.test import test_device


@pytest.fixture
def checkout():
    if not os.getenv("MEGA_TPOT41_SRC"):
        pytest.skip("optional pinned TPOT41 checkout")
    return Path(os.environ["MEGA_TPOT41_SRC"])


def test_wrong_target_never_staged(tmp_path):
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc" / tpot41.TARGET).write_bytes(b"unknown")
    with pytest.raises(ValueError, match="TPOT41"):
        tpot41.generate(tmp_path, tmp_path / "tp41")
    assert not (tmp_path / "tp41").exists()


def test_source_and_super_lock(checkout, tmp_path):
    tpot41.generate(checkout, tmp_path / "out")
    assert "cur_x    = reinterpret_cast" in (tmp_path / "out/body_end.inc").read_text()
    assert "__schedmode__(1)" in (tmp_path / "out/kernel.inc").read_text()
    (tmp_path / "csrc").mkdir()
    (tmp_path / "csrc" / tpot41.TARGET).write_bytes((checkout / "csrc" / tpot41.TARGET).read_bytes())
    (tmp_path / "csrc" / tpot41.SUPER).write_bytes(b"unknown")
    with pytest.raises(ValueError, match="TPOT41"):
        tpot41.generate(tmp_path, tmp_path / "tp41")
    assert not (tmp_path / "tp41").exists()


def test_source_loop(checkout, tmp_path):
    import ctypes as ct
    import json

    from rsi import device, mpmd, upstream
    from rsi.test.tpot41_numeric import replay

    package = device.package(upstream.read_bundle(upstream.DEFAULT))
    inner, pipeline = mpmd.V12_PROFILES["pipe"]
    tiles, local = mpmd.V11_PROFILES[inner]
    spec = json.loads((test_device.ROOT / "mega/target40/mpmd.json").read_text())["entries"][
        "mega_backbone40"
    ]
    reference = None
    for pipe in (False, True):
        work = tmp_path / ("pipe" if pipe else "grid")
        tpot41.generate(checkout, work / "tp41")
        profile = (3, 1, 1, *mpmd.V10_PROFILES[tiles], *local, *pipeline) if pipe else (0, 0, 0)
        test_device.replay_backbone(package, work, profile, tpot=True)
        path = str(work / "backbone.so")
        lib = ct.CDLL(path)
        lib.edge_sequence.restype = ct.c_char_p
        stages = mpmd.backbone_grid(spec, ahead=pipe)
        scopes = mpmd.v10_scopes(stages, tiles) if pipe else mpmd.v9_scopes(stages, 0, False)
        assert mpmd.verify(mpmd.expand_grid(stages))["physical_units"] == 96
        for width in (64, 128):
            mpmd.v9_visibility(stages, scopes, width, tiles if pipe else "v9")
        for capture in (False, True):
            errors, outputs = replay(path, pipe, capture)
            print("host_only", "pipe" if pipe else "grid", f"capture={capture}", errors, flush=True)
            if reference is None:
                reference = outputs
            assert outputs == reference
            assert lib.edge_sequence().decode() == test_device.edge_sequence(scopes, capture)


def test_target_rejects_screen_before_dispatch(monkeypatch):
    import sys

    from rsi import v12

    monkeypatch.setenv("MEGA_TPOT41_B64", "1")
    dispatched = []
    monkeypatch.setattr(v12, "run", lambda *args: dispatched.append(args))
    for args in (["build", "matrix"], ["ep8", "both"], ["abba", "pipe", "both"], ["screen"]):
        monkeypatch.setattr(sys, "argv", ["v12", *args])
        with pytest.raises(SystemExit) as exc:
            v12.main()
        assert exc.value.code == 2
    monkeypatch.setattr(sys, "argv", ["v12", "build", "pipe"])
    v12.main()
    assert dispatched == [("build", "pipe")]


def test_v9_matrix_stops_before_grid(tmp_path):
    import shutil
    import subprocess

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(test_device.ROOT / "scripts/v9.sh", scripts)
    (scripts / "v8.sh").write_text("echo dispatch >> calls\n")
    env = dict(os.environ, MEGA_TPOT41_B64="1")
    for profile, rc in (("matrix", 2), ("full", 2), ("grid", 0)):
        result = subprocess.run(["bash", scripts / "v9.sh", "build", profile], env=env)
        assert result.returncode == rc
    assert (tmp_path / "calls").read_text().splitlines() == ["dispatch"]


def test_binary_identity():
    class Old:
        pass

    class Stale:
        def mega_tpot41_revision():
            return b"other"

    assert tpot41.loaded_revision(Old, "0") is None
    for lib, selection in ((Old, "1"), (Stale, "1"), (Stale, "0"), (Old, "2")):
        with pytest.raises(ValueError, match="TPOT41"):
            tpot41.loaded_revision(lib, selection)


def test_explicit_mixed_entry_address_spaces(checkout, tmp_path):
    # The CPU ABI replay erases __gm__. Check the actual generated signature
    # before doing so. The field compiler rejected a pointer alias here.
    tpot41.generate(checkout, tmp_path)
    adapter = (test_device.ROOT / "csrc/target40/tpot41_b64.hpp").read_text()
    kernel = (tmp_path / "kernel.inc").read_text()
    source = adapter.replace("#include <tp41/kernel.inc>", kernel)
    assert source.count("void decode40(") == 1
    assert re.search(
        r"void decode40\(\s*__gm__ const uint32_t\* records,\s*__gm__ uint64_t\* partial\s*\)",
        source,
    )
