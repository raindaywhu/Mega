import ctypes
import subprocess
from types import SimpleNamespace

import pytest
import torch

from mega.attention import ROOT, packed_geometry
from mega.check_packed import check, example
from mega.packed_decode import PackedDecode
from mega.quant import quantize_rows, unpack_rows
from mega.v41 import build_layer_plan, gate_top6, pack_mhc_activation


@pytest.fixture(scope="module", autouse=True)
def host():
    torch.set_num_threads(2)
    subprocess.run(["bash", "scripts/build.sh", "host"], cwd=ROOT, check=True)


def config():
    return SimpleNamespace(
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        index_topk=512,
        engram_layer_ids=[1, 14],
    )


def test_plan_epoch():
    plan = build_layer_plan(config())
    assert len(plan.roles) == 40 and plan.layer(14).engram_slot == 1
    assert plan.kv_consumers(20) == tuple(range(20, 40))
    assert plan.index_consumers(24) == (24, 25, 26, 27)
    assert plan.layer(25).uses_candidate_filter
    with pytest.raises(ValueError):
        plan.layer(1).mapping_epoch(1, 1, 1, 1)
    cfg = config()
    cfg.compress_ratios[18] = 1
    with pytest.raises(ValueError):
        build_layer_plan(cfg)


@pytest.mark.parametrize("fmt", ["cann", "flashmla"])
def test_strided_banks(fmt):
    assert check(fmt, 2, 757, "cpu")["passed"]


def test_reuse_identity():
    q, kw, _ = example("flashmla", 2, 123, "cpu")
    producer = PackedDecode(q, kw)
    plan = build_layer_plan(config())
    epoch = plan.layer(2).mapping_epoch(1, 1, 2, 3)
    cache = producer.mapped_long(epoch)
    assert epoch == plan.layer(3).mapping_epoch(1, 1, 2, 3)
    for i in range(6):
        bad = epoch[:i] + (epoch[i] + 1,) + epoch[i + 1 :]
        with pytest.raises(ValueError, match="stale"):
            producer(long_slots=cache, epoch=bad)
    other = PackedDecode(q, dict(kw, cmp_block_table=kw["cmp_block_table"].clone()))
    with pytest.raises(ValueError, match="stale"):
        other(long_slots=cache, epoch=epoch)
    with pytest.raises(ValueError, match="stride"):
        packed_geometry(torch.zeros((2, 64, 1, 289), dtype=torch.uint8)[..., :288])
    with pytest.raises(ValueError, match="ori"):
        PackedDecode(q, dict(kw, ori_kv=torch.zeros((2, 128, 1, 544), dtype=torch.uint8)))


def test_device_scale_helper(tmp_path):
    # Compile the exact integer address/scale helpers without the Ascend toolchain.
    lib = tmp_path / "scale.so"
    src = """
    #include <cstdint>
    #define __aicore__
    #define __ubuf__
    #include "csrc/packed_layout.hpp"
    extern "C" uint64_t address(unsigned row, unsigned w, unsigned page, uint64_t pitch) {
        return packed_offset(row,w,page,pitch);
    }
    extern "C" void expand(uint8_t* p, unsigned width) { expand_packed_scales(p,width); }
    """
    subprocess.run(
        ["g++", "-x", "c++", "-O2", "-std=c++17", "-fPIC", "-shared", "-", "-o", str(lib)],
        cwd=ROOT,
        check=True,
        input=src,
        text=True,
    )
    obj = ctypes.CDLL(str(lib))
    obj.address.argtypes = [ctypes.c_uint] * 3 + [ctypes.c_uint64]
    obj.address.restype = ctypes.c_uint64
    obj.expand.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    obj.expand.restype = None
    for page, width in [(64, 288), (128, 528)]:
        pitch = (page + 2) * width
        for row in (0, page - 1, page, page + 5, 2**30):
            assert obj.address(row, width, page, pitch) == (row // page) * pitch + (row % page) * width
        n = 16 if width == 528 else 32
        for off in range(0, 256, n):
            buf = torch.zeros(544, dtype=torch.uint8)
            codes = torch.arange(off, off + n).byte()
            if width == 528:
                buf[528:544] = codes
                gold = torch.exp2(codes.float() - 127)
                gold[codes == 255] = float("nan")
            else:
                buf[256:288] = codes
                gold = codes.view(torch.float8_e4m3fn).float()
                gold[codes >= 127] = float("nan")
            obj.expand(buf.data_ptr(), width)
            start = 512 if width == 528 else 256
            torch.testing.assert_close(
                buf[start : start + 2 * n].view(torch.bfloat16).float(),
                gold,
                equal_nan=True,
                rtol=0,
                atol=0,
            )


def test_rounding_and_scales():
    x = torch.zeros(1, 512, dtype=torch.bfloat16)
    x[0, :8] = torch.tensor([-0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 6.0])
    y = quantize_rows(x, 288)
    assert y[0, :4].tolist() == [8, 34, 68, 118]
    torch.testing.assert_close(
        unpack_rows(y)[0, :8].float(), torch.tensor([-0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 6.0])
    )
    for width in (288, 528):
        bad = quantize_rows(x, width)
        bad[0, -1] = 255
        with pytest.raises(ValueError):
            unpack_rows(bad)
    y = torch.ones(65, 512, dtype=torch.bfloat16)
    y[:, :32] = 448
    row, sf = pack_mhc_activation(y, "row")
    col, cs = pack_mhc_activation(y, "col")
    assert sf.stride() == (8, 1) and cs.stride() == (1, 68)
    assert torch.equal(row.view(torch.uint8), col.view(torch.uint8)) and torch.equal(sf, cs)
    assert sf[0, 0].item() == 127 + 119 * 256


def test_unbiased_weights():
    logits = torch.zeros((2, 8))
    placement = torch.stack((torch.arange(8), torch.arange(8, 16)), 1)
    out, ids = gate_top6(logits, torch.arange(8).float(), placement, torch.full((8,), 2))
    assert ids[0].tolist() == [7, 6, 5, 4, 3, 2]
    assert torch.equal(out["topk_idx"][1], ids[1] + 8)
    torch.testing.assert_close(out["topk_weights"], torch.full((2, 6), 0.25))
