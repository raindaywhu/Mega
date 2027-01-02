"""Offline DSpark two-row index schedule. Never import a device runtime."""

import os
import random
import subprocess
from pathlib import Path

import pytest

from rsi import upstream
from tools import mega_query_pair as pair

ROOT = Path(__file__).resolve().parents[2]
SKEW = [131071, 131072] + [1023, 1024] * 31


def test_split_alias_and_traffic():
    assert pair.replay([1023, 1024] + [1, 2] * 30 + [0, 0])["legacy_colliding_slots"] == 1
    uniform = pair.replay([131071, 131072] * 32)
    assert uniform["legacy_colliding_slots"] == 0
    assert uniform["independent_pages"] == 2 * uniform["paired_pages"] == 131072
    assert uniform["independent_tiles"] == 2 * uniform["paired_tiles"] == 16384
    assert pair.replay(SKEW)["legacy_colliding_slots"] == 50
    assert pair.slot(63, 31, 1) == 251
    assert pair.replay([0] * 64)["paired_live_slots"] == 0


def test_no_missing_duplicate_or_future_rows():
    rng = random.Random(950)
    for _ in range(32):
        lengths = []
        for _ in range(32):
            n = rng.choice([0, 1, 63, 64, 511, 512, 513, 4095, 65536, rng.randrange(32768)])
            lengths.extend((n, n + rng.randrange(2)))
        next_row = [0] * 64
        counts = [0] * 32
        assert all(q % 2 == 0 and off % 512 == 0 for q, off in pair.cuts(lengths))
        for team, sub, first, base, widths in pair.tiles(lengths):
            assert sub in (0, 1)
            counts[team] += 1
            for q, width in enumerate(widths, first):
                assert next_row[q] == base and 0 <= width <= 512
                next_row[q] += width
                assert next_row[q] <= lengths[q]
        assert next_row == lengths
        assert max(counts) - min(counts) <= 1
        assert pair.replay(lengths)["paired_tiles"] == sum(counts)


@pytest.mark.parametrize("bad", [[0] * 63, [False, 1], [-1, 0], [1, 0], [0, 2], [524288, 524289]])
def test_reject(bad):
    with pytest.raises(ValueError):
        pair.replay(bad + [0] * 62 if len(bad) == 2 else bad)


def test_locked_scheduler_and_host_top512(tmp_path):
    name = "include/deep_gemm/scheduler/paged_mqa_logits.hpp"
    key = "deepgemm/deep_gemm/" + name
    header = Path(os.environ.get("MEGA_TEST_REUSE", ROOT / "build/reuse")) / name
    if header.exists():
        text = header.read_text()
    elif (upstream.DEFAULT / "files.json").exists():
        text = upstream.read_bundle(upstream.DEFAULT)[key]
    else:
        pytest.skip("requires pinned scheduler from offline bundle or generated reuse tree")
    if upstream.digest(text) != upstream.HASHES[key]:
        pytest.fail("unverified scheduler header")
    (tmp_path / header.name).write_text(text.replace("#include <deep_gemm/ascend.hpp>", ""))
    exe = tmp_path / "query_pair"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-Icsrc",
            f"-I{tmp_path}",
            "tests/host/query_pair.cpp",
            "-o",
            exe,
        ],
        cwd=ROOT,
        check=True,
    )
    edges = [0, 1, 63, 64, 64, 65, 511, 512, 512, 513, 513, 513, 1024, 1025, 8191, 8192]
    for rows in ([0] * 64, edges * 4, SKEW, [n // 2 for n in SKEW], [1023, 1024] + [1, 2] * 30 + [0, 0]):
        data = rows + [x for cut in pair.cuts(rows) for x in cut]
        result = subprocess.run(
            [exe], input=" ".join(map(str, data)), text=True, stdout=subprocess.PIPE, check=True
        )
        *descriptors, collisions = result.stdout.splitlines()
        assert int(collisions) == pair.replay(rows)["legacy_colliding_slots"]
        assert descriptors == [
            f"{team} {sub} {q} {base} {a} {b}" for team, sub, q, base, (a, b) in pair.tiles(rows)
        ]
