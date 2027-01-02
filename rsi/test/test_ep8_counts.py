"""Replay the pinned non-LL address arithmetic, including empty arrivals."""

import os
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from rsi import check_ep8_counts as counts
from rsi import upstream

ROOT = Path(__file__).resolve().parents[2]


def test_metadata_addresses(tmp_path):
    reuse = Path(os.environ.get("MEGA_TEST_REUSE", ROOT / "build/reuse")) / "include/deep_gemm_pod"
    if not (reuse / "common.hpp").exists():
        if not (upstream.DEFAULT / "files.json").exists():
            pytest.skip("requires pinned POD bundle or generated headers")
        bundle = upstream.read_bundle(upstream.DEFAULT)
    else:
        bundle = None
    for name in ("common.hpp", "layout/mega_moe.hpp", "layout/sym_buffer.hpp", "comm/mega_moe.hpp"):
        key = "pod/deep_gemm/include/deep_gemm/" + name
        raw = (
            bundle[key]
            if bundle
            else (reuse / name)
            .read_text()
            .replace("deep_gemm_pod", "deep_gemm")
            .replace("MEGA_POD_", "DEEP_GEMM_")
        )
        if upstream.digest(raw) != upstream.HASHES[key]:
            pytest.fail("unexpected POD header")
        text = raw.replace("deep_gemm", "deep_gemm_pod").replace(
            "DEEP_GEMM_PACKED_COMBINE", "MEGA_POD_PACKED_COMBINE"
        )
        if name.startswith("comm/"):
            # Locked build_metadata lines, including the non-slot branch of send_counts.
            for part, start, end in (
                ("teams", 167, 167),
                ("experts", 193, 194),
                ("send", 339, 344),
                ("recv", 408, 411),
                ("poll", 412, 415),
            ):
                (tmp_path / f"{part}.inc").write_text("\n".join(text.splitlines()[start - 1 : end]) + "\n")
        else:
            dst = tmp_path / "deep_gemm_pod" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text)
    exe = tmp_path / "ep8_counts"
    subprocess.run(
        ["g++", "-std=c++20", "-O2", f"-I{tmp_path}", "tests/host/ep8_counts.cpp", "-o", exe],
        cwd=ROOT,
        check=True,
    )
    result = subprocess.check_output([exe], text=True)
    assert result.strip() == "host_only words=3072 bypass=256 zero_count=2688 count_offset=33024"


def test_epoch_boundary():
    rows = [
        counts.classify(dst=d, source=s, local_expert=e, core=e % 32)
        for d in range(8)
        for s in range(8)
        for e in range(48)
    ]
    assert sum(not r["sender_waits_epoch"] for r in rows) == 256
    assert sum(not r["remote"] for r in rows) == 384
    assert sum(r["receiver_passed_local_epoch_wait"] for r in rows) == 22 * 64
    with pytest.raises(ValueError):
        counts.classify(dst=1, source=1, local_expert=32, core=1)


@pytest.mark.parametrize(
    "shift,original,isolated",
    [
        (0, (128, 160, 32, 1024), 128),
        (32, (128, 192, 64, 1536), 224),
        (64, (128, 160, 32, 1024), 192),
        (96, (192, 256, 64, 2048), 224),
    ],
)
def test_count_sector_ownership(shift, original, isolated):
    sectors, pairs, shared, words = original
    assert counts.sector_geometry(shift, isolated=False) == dict(
        words=3072,
        sectors=sectors,
        sender_sector_pairs=pairs,
        shared_sectors=shared,
        shared_words=words,
        synthetic_l0_nonempty_shared=24 if shift in (0, 32) else 0,
    )
    assert counts.sector_geometry(shift, isolated=True) == dict(
        words=3072,
        sectors=isolated,
        sender_sector_pairs=isolated,
        shared_sectors=0,
        shared_words=0,
        synthetic_l0_nonempty_shared=0,
    )


def test_count_slot_ranges_and_rejected_coordinates():
    for dst in range(8):
        first = range(16, 32) if dst % 2 else range(32)
        second = range(64, 96) if dst % 2 else range(64, 80)
        assert [counts.count_slot(dst, e) for e in range(48)] == [*first, *second]
    for args in ((8, 0), (0, 48), (0, -1), (False, 1)):
        with pytest.raises(ValueError):
            counts.count_slot(*args)
    with pytest.raises(ValueError):
        counts.sector_geometry(16, isolated=True)


def fixture(nroots):
    model = NS(ready=True, rank=3, roots=[], records=torch.zeros((40, 128), dtype=torch.uint8))
    for k in range(nroots):
        peers = [(1 + 8 * k + d) << 30 for d in range(8)]
        base = peers[model.rank]
        buf = NS(
            buffer=NS(data_ptr=lambda base=base: base, nbytes=299892736, device=torch.device("cpu")),
            handle=NS(buffer_ptrs=peers),
        )
        delta = torch.tensor([p - base for p in peers], dtype=torch.int64)
        model.roots.append((buf, delta))
        for layer in range(k, 40, nroots):
            struct.pack_into(
                "<QIIQ", model.records[layer].numpy(), 32, base, model.rank, 0xDEADBEEF, delta.data_ptr()
            )
    return model


@pytest.mark.parametrize("nroots", [2, 40])
def test_readback(nroots):
    model = fixture(nroots)
    assert counts.audit(model) == dict(
        roots=nroots, peer_deltas=8 * nroots, records=40, all_roots_aligned_128=True
    )
    model.roots[0][1][7] += 32
    with pytest.raises(ValueError, match="delta"):
        counts.audit(model)
    model.roots[0][1][7] -= 32
    model.records[-1, 48] ^= 1
    with pytest.raises(ValueError, match="SymBuffer"):
        counts.audit(model)


@pytest.mark.parametrize("shift", [32, 64, 96])
def test_legal_peer_can_invalidate_sector_geometry(shift):
    model = fixture(2)
    buf, delta = model.roots[-1]
    buf.handle.buffer_ptrs[7] += shift
    delta[7] += shift
    assert counts.audit(model)["all_roots_aligned_128"] is False


def test_peer_alias():
    model = fixture(2)
    buf, delta = model.roots[1]
    buf.handle.buffer_ptrs[2] = model.roots[0][0].handle.buffer_ptrs[0]
    delta[2] = buf.handle.buffer_ptrs[2] - buf.buffer.data_ptr()
    with pytest.raises(ValueError, match="overlapping"):
        counts.audit(model)
