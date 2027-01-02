"""Cross-check compact physical page plans against the host C2 producer and consumer."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from mega.target40.kv import KVPair
from tools import mega_c2_capacity as c2

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("pages", [1, 2, 3, 257, 2048, 8192])
def test_physical_relocation(pages):
    gen = torch.Generator().manual_seed(pages)
    ids = torch.randperm(64 * pages, generator=gen, dtype=torch.int32).reshape(64, pages)
    original = ids.clone()
    table, gather = c2.remap(ids, pages)
    q = (pages + 1) // 2
    assert table.shape == (64, q) and table.is_contiguous()
    assert torch.equal(table.flatten().sort().values, torch.arange(64 * q))
    assert torch.equal(gather[table.long()], original[:, :q])
    assert torch.equal(ids, original)
    keep = original[:, :q] < 64 * q
    assert torch.equal(table[keep], original[:, :q][keep])
    plan = c2.capacity(pages)
    assert plan["planned_long_index_bytes_per_rank"] == (3 * q + pages) * 64 * (18432 + 4352)
    assert plan["saved_bytes_ep8"] == 8 * 3 * (pages // 2) * 64 * 22784


@pytest.mark.parametrize("pages", [0, 8193, True, 1.5])
def test_reject_capacity(pages):
    with pytest.raises(ValueError):
        c2.capacity(pages)


def test_ep8_truncation(monkeypatch, capsys):
    # Move the second logical page of every request above the cutoff.
    ids = torch.arange(256, dtype=torch.int32).view(4, 64)[[0, 3, 1, 2]].T.contiguous()
    bank = dict(
        long=torch.empty(256, 18432, dtype=torch.uint8), index=torch.empty(256, 4352, dtype=torch.uint8)
    )
    pos = torch.tensor([128, 129] * 32, dtype=torch.int32)
    data = dict(
        checkpoint="w",
        reference="r",
        case_id="private",
        pages=4,
        banks=dict.fromkeys(c2.C2, bank),
        inputs=dict(position=pos, pages=dict.fromkeys(c2.C2, ids)),
    )
    monkeypatch.setattr(c2.golden, "case", lambda _, rank: data)
    report = c2.audit(None)
    assert report["relocated_pages_ep8"] == 8 * 3 * 64
    assert report["visible_pages_lost_if_truncated_ep8"] == 8 * 3 * 32
    assert report["max_relocated_bytes_per_rank"] == 3 * 64 * 22784
    assert "private" not in str(report)
    monkeypatch.setattr(
        c2.golden, "case", lambda _, rank: data if rank < 7 else dict(data, case_id="other")
    )
    monkeypatch.setattr(sys, "argv", ["audit", "--case", "private"])
    with pytest.raises(SystemExit) as error:
        c2.main()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err
    ids[0, -1] = ids[0, 0]
    with pytest.raises(ValueError, match="shared"):
        c2.remap(ids, 4)


def test_compact_host_pair(tmp_path):
    lib = tmp_path / "pair.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            "-Icsrc",
            "tests/host/kv_pair.cpp",
            "-o",
            str(lib),
        ],
        cwd=ROOT,
        check=True,
    )
    full, compact = [KVPair(pages=p, padding=(0, 0, 0), library=lib) for p in (17, 9)]
    sample = runpy.run_path(str(ROOT / "tests/target40/reference_kv.py"))["sample"](full, 227)
    table, gather = c2.remap(sample["pages"], full.pages)
    for key in ("proj", "ring", "norm", "wk", "knorm", "rope", "window", "q", "qsf", "weight", "swa"):
        for pair in (full, compact):
            pair.data[key].copy_(sample[key])
    for key in ("long", "index"):
        full.data[key].copy_(sample[key])
        compact.data[key].copy_(sample[key][gather])
    # Retain state through a page boundary, a 512-row score cut and the odd final half-page.
    initial = torch.tensor([0, 62, 126, 254, 510, 1022, 1023, 1084] * 8, dtype=torch.int32)
    for step in range(4):
        pos = initial + step
        outputs = []
        for pair, ids in ((full, sample["pages"]), (compact, table)):
            pair.configure((pos + 1) // 2, pos % 2, ids, sample["swa_idx"])
            outputs.append(pair.launch())
        for key, value in outputs[0].items():
            assert torch.equal(value, outputs[1][key]), key
        for key in ("long", "index"):
            assert torch.equal(full.data[key][gather], compact.data[key]), key
        assert torch.equal(full.data["ring"], compact.data["ring"])
        mask = torch.arange(compact.stride) < (pos[:, None] + 1) // 2
        assert torch.equal(full.data["logits"][:, : compact.stride][mask], compact.data["logits"][mask])

    # Negative control: omit a scale from the first historical key without changing its codes.
    lane = 6
    compact.data["index"][table[lane, 0], 4096] = 0
    compact.launch()
    assert full.data["logits"][lane, 0] != compact.data["logits"][lane, 0]
