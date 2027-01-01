"""Tests for the EP8 cost model, not hardware timings."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import mega_route_replay as replay  # noqa: E402


def test_full_aggregation_and_skew():
    routes = [[[0, 1, 2, 3, 4, 5]] * 64] + [[] for _ in range(7)]
    a = replay.replay(routes, 1)
    b = replay.replay(routes, 4)
    assert a["visits"] == 6 and b["visits"] == 24
    assert a["max_jobs_per_rank"] == b["max_jobs_per_rank"] == 384
    assert a["max_m"] == 64 and b["max_m"] == 16
    assert replay.replay([[] for _ in range(8)], 4)["visits"] == 0


def test_distinct_routes_and_duplicate_expert():
    rows = [list(range(i * 6, (i + 1) * 6)) for i in range(64)]
    routes = [rows] + [[] for _ in range(7)]
    assert replay.replay(routes, 1)["visits"] == replay.replay(routes, 4)["visits"] == 384
    rows[0] = [0] * 6
    with pytest.raises(ValueError):
        replay.replay(routes, 2)


def test_trace_rejects_duplicate_record(tmp_path, monkeypatch, capsys):
    trace = tmp_path / "trace.jsonl"
    row = json.dumps(dict(step=1, layer=2, routes=[[[0, 1, 2, 3, 4, 5]]] + [[] for _ in range(7)])) + "\n"
    trace.write_text(row)
    monkeypatch.setattr(sys, "argv", ["replay", "--input", str(trace)])
    replay.main()
    data = json.loads(capsys.readouterr().out)
    assert data["records"] == 1 and data["source"] == "route_trace"
    trace.write_text(row * 2)
    with pytest.raises(ValueError, match="duplicate step"):
        replay.main()


def test_coalesced_full_tiles_before_last_wave():
    r = [[[0, 1, 2, 3, 4, 5]] * 24] + [[] for _ in range(7)]
    data = replay.replay(r, 3, 16)
    assert data["visits"] == 18 and data["tiled_visits"] == 12
    assert data["ready_rows_before_last_wave"] == 16 * 6
    assert replay.replay(r, 2, 16)["ready_rows_before_last_wave"] == 0
    assert replay.replay([[] for _ in range(8)], 3)["ready_rows_before_last_wave"] == 0
    with pytest.raises(ValueError, match="tile size"):
        replay.replay(r, 3, 0)
