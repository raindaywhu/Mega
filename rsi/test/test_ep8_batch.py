import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import mega_ep8_batch as batch  # noqa: E402
import mega_route_replay as replay  # noqa: E402

A = list(range(6))
B = list(range(48, 54))


def test_same_prefix_and_64_plus_32_not_two_halves():
    routes = [[A] * 48 + [B] * 48 + [A] * 32] + [[] for _ in range(7)]
    r64, r96, r128 = batch.summarize([(0, 1, routes)])
    assert [r["live_rows"] for r in (r64, r96, r128)] == [64, 96, 128]
    assert r64["merged"] == r64["split_at_64"]
    assert r96["split_at_64"]["weight_blocks"] == 18
    assert replay.replay([routes[0][:96], *routes[1:]], 2)["visits"] == 12
    assert r96["merged"]["weight_blocks"] == 12
    assert r128["split_at_64"]["weight_blocks"] == replay.replay(routes, 2)["visits"] == 24
    assert r128["merged"]["weight_blocks"] == 12


def test_slowest_destination_changes_between_stages():
    routes = [[A] * 64 + [B] * 32] + [[] for _ in range(7)]
    split, merged = batch.compare(routes, 96)
    assert split["peak_aligned"] == 6 * (64 + 32)
    assert merged["peak_aligned"] == 6 * 64
    assert split["peak_blocks"] == 12 and merged["peak_blocks"] == 6
    assert merged["blocks"] == split["blocks"] == 12
    assert merged["aligned"] == split["aligned"] == 6 * 96


@pytest.mark.parametrize("m", [1, 15, 16, 17, 128, 129, 255, 256, 257, 513, 1024])
def test_hot_expert_fragment_balance(m):
    # Reference the pinned POD layout::get_expert_block_rows, including its clipped tail.
    routes = [[A] * max(0, min(m - 128 * rank, 128)) for rank in range(8)]
    _, merged = batch.compare(routes, 128)
    n = (m + 255) // 256
    per, larger = divmod((m + 15) // 16, n)
    boundaries = [min(m, 16 * (i * per + min(i, larger))) for i in range(n + 1)]
    sizes = [boundaries[i + 1] - boundaries[i] for i in range(n)]
    assert merged["peak_blocks"] == merged["blocks"] == 6 * n
    assert merged["peak_aligned"] == merged["aligned"] == 6 * sum((s + 15) // 16 * 16 for s in sizes)


def test_sparse_inputs_no_invented_tail_or_cross_layer_coalescing():
    routes = [[A]] + [[] for _ in range(7)]
    items = [(1, 0, routes), (0, 1, routes), (0, 0, routes)]
    for row in batch.summarize(items):
        assert row["records_with_tail"] == row["full_records"] == 0
        assert row["live_rows"] == 3
        assert row["merged"] == row["split_at_64"]
        assert row["merged"]["weight_blocks"] == 18
        assert row["merged"]["logical_weight_bytes_per_live_row"] == 6 * 3 * 5120 * 2304 * 17 // 32
        assert row["merged"]["useful_m_fraction"] == 1 / 16
    for row in batch.summarize([(0, 0, [[] for _ in range(8)])]):
        assert row["merged"]["useful_m_fraction"] is None
        assert row["merged"]["logical_weight_bytes_per_live_row"] is None
        assert row["merged"]["p95_rank_max_aligned_rows"] == 0
    with pytest.raises(ValueError, match="no records"):
        batch.summarize([])


def test_p95_uses_layer_rank_max_nearest_rank():
    records = [(0, i, [[A] * m] + [[] for _ in range(7)]) for i, m in enumerate([1] * 18 + [17, 33])]
    r64 = batch.summarize(records)[0]
    assert r64["merged"]["p95_rank_max_aligned_rows"] == 6 * 32


def test_cli_trace_coverage_and_duplicate_rejection(tmp_path, monkeypatch, capsys):
    path = tmp_path / "trace.jsonl"
    monkeypatch.setattr(sys, "argv", ["compare", "--input", str(path)])
    line = json.dumps(dict(step=7, layer=39, routes=[[A] * 96 for _ in range(8)])) + "\n"
    path.write_text(line)
    batch.main()
    output = capsys.readouterr().out
    report = json.loads(output)
    assert "routes" not in output and str(path) not in output
    assert report["source"] == "route_trace" and report["seed"] is None
    assert [r["full_records"] for r in report["summary"]] == [1, 1, 0]
    assert [r["records_with_tail"] for r in report["summary"]] == [0, 1, 1]
    path.write_text(line * 2)
    with pytest.raises(SystemExit, match="2"):
        batch.main()
    captured = capsys.readouterr()
    assert "duplicate step" in captured.err and not captured.out
