"""Inject faults before any receiver can clear the synthetic B64 L0 counts."""

import pytest

from rsi.check_ep8_counts import sector_geometry
from rsi.ep8_publication import summarize


def fixture(residue=0):
    rows = []
    for dst in range(8):
        counts = ([0x01000000] * 48 + [0] * 80) * 8 + [0] * 1024
        # Reverse the six fixture routes instead of calling the checker.
        for e in range(6):
            counts[((dst - e) % 8) * 128 + e] |= 64
        rows.append((dst, [0] * 2048, counts, [1] * 384, residue))
    return rows


@pytest.mark.parametrize("residue", [0, 32, 64, 96])
def test_full(residue):
    report = summarize(reversed(fixture(residue)), peers_complete=True)
    assert report["ok"] and report["issued"] == 3072 and report["complete_senders"] == 96
    assert report["empty_ok"] == 3024 and report["loaded_ok"] == 48
    assert report["shared_words"] == sector_geometry(residue, isolated=False)["shared_words"]
    assert report["single_words"] + report["shared_words"] == 3072


def test_arrival_and_misdelivery():
    rows = fixture()
    rows[1][2][31] = 0  # empty but a mandatory arrival, shared sector
    rows[0][2][0] = 64  # nonzero, correct payload, missing arrival bit
    rows[1][2][128] = 0x01000000
    rows[2][2][47] = 0
    result = summarize(rows, peers_complete=True)
    for kind in ("single_missing", "single_wrong", "shared_missing", "shared_wrong"):
        assert result[kind] == 1
    assert not result["ok"] and result["complete_senders"] == 96
    assert result["empty_ok"] == 3022 and result["loaded_ok"] == 46

    rows = fixture()
    counts = rows[1][2]
    counts[128], counts[31] = counts[31], counts[128]
    result = summarize(rows, peers_complete=True)
    assert not result["ok"] and result["shared_wrong"] == 2  # unchanged global histogram


@pytest.mark.parametrize("index,field", [(48, "padding_changed"), (1024, "spare_changed")])
def test_guard_words(index, field):
    rows = fixture()
    rows[7][2][index] = 1
    result = summarize(rows, peers_complete=True)
    assert not result["ok"] and result[field] == 1


def test_source_markers_distinct_from_destination_counts():
    rows = fixture()
    rows[0][3][:32] = [-1] * 32
    rows[5][3][383] = -1
    report = summarize(rows, peers_complete=True)
    assert not report["ok"] and report["issued"] == 3039 and report["complete_senders"] == 94
    assert report["loaded_ok"] + report["empty_ok"] == 3072


def test_no_admission_from_partial_or_stale_data():
    rows = fixture()
    with pytest.raises(ValueError, match="unconfirmed"):
        summarize(None, peers_complete=False)
    for sample in (rows[:-1], [rows[0], *rows[:-1]]):
        with pytest.raises(ValueError, match="rank"):
            summarize(sample, peers_complete=True)
    rows[0][1][128] = 1
    with pytest.raises(ValueError, match="fresh"):
        summarize(rows, peers_complete=True)


@pytest.mark.parametrize("column,value", [(0, True), (2, [0] * 1024), (3, [0] * 384), (4, 33)])
def test_invalid_snapshot(column, value):
    rows = fixture()
    rows[0] = list(rows[0])
    rows[0][column] = value
    with pytest.raises(ValueError):
        summarize(rows, peers_complete=True)
