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


def test_source_grid(checkout, tmp_path):
    from rsi import device, upstream

    package = device.package(upstream.read_bundle(upstream.DEFAULT))
    tpot41.generate(checkout, tmp_path / "tp41")
    test_device.replay_backbone(package, tmp_path, (0, 0, 0), tpot=True)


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
