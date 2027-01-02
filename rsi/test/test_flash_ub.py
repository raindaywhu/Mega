"""Host ABI limits and logical ownership only. Does not simulate device pipes."""

import itertools
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from rsi import check_flash_ub as flash

ROOT = Path(__file__).resolve().parents[2]


def test_locked_flash_layout(tmp_path, monkeypatch, capsys):
    reuse = Path(os.environ.get("MEGA_TEST_REUSE", ROOT / "build/reuse"))
    paths = [flash.device.FLASH_ROOT + name for name in ("config.h", "kernel.h")]
    paths.append("csrc/cuda_kernels/kv_cache_format.h")
    bundle = flash.upstream.DEFAULT
    if not (reuse / "flash" / paths[0]).exists():
        if not (bundle / "files.json").exists():
            pytest.skip("requires generated Flash headers or the locked offline bundle")
        files = flash.upstream.read_bundle(bundle)
    else:
        files = None
    for name in paths:
        dst = tmp_path / "build/reuse/flash" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if files is None:
            shutil.copyfile(reuse / "flash" / name, dst)
        else:
            text = files["flashmla/" + name]
            dst.write_text(flash.device.flash_config(text) if name == paths[0] else text)

    binding = Path("csrc/target40/flash_wo.hpp")
    (tmp_path / binding).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / binding, tmp_path / binding)
    monkeypatch.setattr(sys, "argv", ["check_flash_ub", "--root", str(tmp_path), "--limit", "224192"])
    assert flash.main() == 1
    output = json.loads(capsys.readouterr().out)
    current = output["locked"]
    assert current["plan"] == 259264 and current["transpose"] == 131072
    assert [current[k] for k in ("fp4", "scratch", "o_max", "q_frag", "delta")] == [
        201344,
        228992,
        231040,
        239744,
        259200,
    ]
    assert current["margin"] == -35072
    assert [r["margin"] for r in output["models"]] == [-24320, -8448, 2304]
    assert flash.compare([current], current["plan"])[0]["margin"] == 0
    # A larger limit cannot turn an unrecognized adaptation into a pass.
    with dst.open("a") as f:
        f.write("// drift\n")
    with pytest.raises(SystemExit) as exc:
        flash.main()
    assert exc.value.code == 2 and not capsys.readouterr().out


def test_binding_and_limit(tmp_path):
    flash.check_binding(ROOT)
    path = Path("csrc/target40/flash_wo.hpp")
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).write_text((ROOT / path).read_text().replace("640", "256"))
    with pytest.raises(ValueError):
        flash.check_binding(tmp_path)
    for invalid in (0, -1, 262145):
        with pytest.raises(ValueError):
            flash.compare([], invalid)


def replay(extra_blocks, slots, index_width, banks=4):
    # At decode stage 5 consume KV before stage 7 reuses a slot. At stage 3
    # softmax consumes index pairs before stage 7 starts the next index group.
    # Each new segment restarts its logical block offset, not the physical ring.
    group = index_width // 64
    tiles = [
        (job, segment, i)
        for job, extra in enumerate(extra_blocks)
        for segment, count in enumerate((2, extra))
        for i in range(count)
    ]
    raw, pairs = [None] * slots, [None] * banks
    produce, consume = 0, -1
    for t in range(len(tiles) + 4):
        if 0 <= t - 2 < len(tiles):
            pos = (t - 2) % slots
            assert raw[pos] == tiles[t - 2], "KV overwrite"
            raw[pos] = None
        if t >= 4:
            job, seg, i = tiles[t - 4]
            consume += int(i % group == 0)
            assert pairs[consume % banks] == (job, seg, i // group), "index overwrite"
        if t < len(tiles):
            job, seg, i = tiles[t]
            if i % group == 0:
                pairs[produce % banks] = (job, seg, i // group)
                produce += 1
            raw[t % slots] = tiles[t]
    assert consume + 1 == produce and not any(raw)


def test_two_request_decode_ownership():
    for extra in itertools.product(range(9), repeat=2):
        for slots, width in itertools.product((2, 3), (256, 640)):
            replay(extra, slots, width)
    with pytest.raises(AssertionError, match="KV overwrite"):
        replay((8, 8), 1, 256)
    with pytest.raises(AssertionError, match="index overwrite"):
        replay((8, 8), 2, 256, banks=1)
