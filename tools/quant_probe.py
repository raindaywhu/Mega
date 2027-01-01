"""Run the NPU packed-row decode probe against mega.quant.unpack_rows."""

import ctypes
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mega.quant import materialize_packed, quantize_rows, unpack_rows


def main():
    library = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "quant_probe.so"
    lib = ctypes.CDLL(str(library))
    lib.quant_probe_launch.restype = ctypes.c_int
    lib.quant_probe_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    ]
    rows = 32
    values = torch.randn(rows, 512, generator=torch.Generator().manual_seed(7)).bfloat16()
    stream = torch.npu.current_stream().npu_stream
    for width in (320, 544):
        payload = quantize_rows(values, width)
        ref = unpack_rows(payload)
        src = payload.npu()
        dst = torch.empty((rows, 512), dtype=torch.uint16, device="npu")
        if lib.quant_probe_launch(src.data_ptr(), dst.data_ptr(), rows, width, stream):
            raise RuntimeError("probe launch rejected arguments")
        torch.npu.synchronize()
        got = dst.cpu().view(torch.bfloat16)
        diff = (got.float() - ref.float()).abs().max().item()
        print(f"width {width} bit_equal={torch.equal(got, ref)} maxdiff={diff}")
        if not torch.equal(got, ref):
            raise AssertionError(f"width {width} mismatch")
    lib.quant_decode_nz_launch.restype = ctypes.c_int
    lib.quant_decode_nz_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]
    for width in (320, 544):
        payload = quantize_rows(values, width)
        ref = unpack_rows(payload)
        expected = ref.view(rows, 32, 16).permute(1, 0, 2).contiguous()
        src = payload.npu()
        dst = torch.empty((32, rows, 16), dtype=torch.uint16, device="npu")
        assert lib.quant_decode_nz_launch(src.data_ptr(), dst.data_ptr(), rows, width, stream) == 0
        torch.npu.synchronize()
        got = dst.cpu().view(torch.bfloat16)
        print(f"vector NZ width {width} bit_equal={torch.equal(got, expected)} maxdiff={(got.float()-expected.float()).abs().max().item()}")
        if not torch.equal(got, expected):
            raise AssertionError(f"vector NZ width {width} mismatch")
    lib.quant_decode_fp4_vec_launch.restype = ctypes.c_int
    lib.quant_decode_fp4_vec_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
    payload = quantize_rows(values, 320)
    ref = unpack_rows(payload)
    src = payload.npu()
    dst = torch.empty((rows, 512), dtype=torch.uint16, device="npu")
    assert lib.quant_decode_fp4_vec_launch(src.data_ptr(), dst.data_ptr(), rows, stream) == 0
    torch.npu.synchronize()
    got = dst.cpu().view(torch.bfloat16)
    print(f"vector width 320 bit_equal={torch.equal(got, ref)} maxdiff={(got.float()-ref.float()).abs().max().item()}")
    if not torch.equal(got, ref):
        bad = (got[0] != ref[0]).nonzero().flatten()
        print("fp4 row0 bad", bad.numel(), bad[:24].tolist())
        print("got", got[0, :16].float().tolist(), "ref", ref[0, :16].float().tolist())
    lib.quant_fp4_map_launch.restype = ctypes.c_int
    lib.quant_fp4_map_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for shift in (0, 3):
        codes = torch.tensor([(i >> shift) & 7 for i in range(512)])
        codes = torch.where(torch.arange(512) % 2 == 1, codes | 8, codes)
        packed = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)
        src = packed.npu()
        dst = torch.empty((4, 128), dtype=torch.uint16, device="npu")
        assert lib.quant_fp4_map_launch(src.data_ptr(), dst.data_ptr(), stream) == 0
        torch.npu.synchronize()
        got = dst.cpu().view(torch.bfloat16).float()
        vals = table.index_select(0, codes & 7) * torch.where(codes >= 8, -1.0, 1.0)
        idxs = []
        for q in range(4):
            row = []
            for j in range(16):
                v = got[q, j].item()
                matches = (vals == v).nonzero().flatten().tolist()
                row.append(matches[0] if matches else -1)
            idxs.append(row)
        print("shift", shift, "mapping first16", idxs)
    lib.quant_decode_vec_launch.restype = ctypes.c_int
    lib.quant_decode_vec_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
    payload = quantize_rows(values, 544)
    ref = unpack_rows(payload)
    src = payload.npu()
    dst = torch.empty((rows, 512), dtype=torch.uint16, device="npu")
    if lib.quant_decode_vec_launch(src.data_ptr(), dst.data_ptr(), rows, stream):
        raise RuntimeError("vector probe launch rejected arguments")
    torch.npu.synchronize()
    got = dst.cpu().view(torch.bfloat16)
    print(f"vector width 544 bit_equal={torch.equal(got, ref)} maxdiff={(got.float()-ref.float()).abs().max().item()}")
    if not torch.equal(got, ref):
        bad = (got[0] != ref[0]).nonzero().flatten()
        print("row0 bad count", bad.numel(), "first", bad[:24].tolist())
        print("got", got[0, bad[:8]].float().tolist(), "ref", ref[0, bad[:8]].float().tolist())
    if not torch.equal(got, ref):
        raise AssertionError("vector width 544 mismatch")
    lib.quant_gather_launch.restype = ctypes.c_int
    lib.quant_gather_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 5 + [ctypes.c_void_p]
    g = torch.Generator().manual_seed(11)
    slots = torch.randint(-3, 20, (1, 256), generator=g, dtype=torch.int32)
    for width in (320, 544):
        cp = quantize_rows(torch.randn(16, 512, generator=g).bfloat16(), width).view(4, 4, 1, width)
        wp = quantize_rows(torch.randn(8, 512, generator=g).bfloat16(), width).view(2, 4, 1, width)
        ref_kv, _ = materialize_packed(cp, wp, slots)
        out = torch.empty((1, 256, 512), dtype=torch.uint16, device="npu")
        cp_n, wp_n, sl_n = cp.npu(), wp.npu(), slots.npu()
        lib.quant_stage_probe_launch.restype = ctypes.c_int
        lib.quant_stage_probe_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 5 + [ctypes.c_void_p]
        ref_kv, _ = materialize_packed(cp, wp, slots)
        for base in (0, 128):
            sl = slots[0, base:base + 64]
            ref = ref_kv[0, base:base + 64]
            exp_nz = ref.view(64, 32, 16).permute(1, 0, 2).contiguous()
            out_nz = torch.empty((32, 64, 16), dtype=torch.uint16, device="npu")
            sl_stage_n = sl.contiguous().npu()
            assert lib.quant_stage_probe_launch(
                cp_n.data_ptr(), wp_n.data_ptr(), sl_stage_n.data_ptr(), out_nz.data_ptr(),
                64, 16, 8, width, base, stream) == 0
            torch.npu.synchronize()
            got_nz = out_nz.cpu().view(torch.bfloat16)
            print(f"stage probe width {width} base {base} bit_equal={torch.equal(got_nz, exp_nz)} "
                  f"maxdiff={(got_nz.float()-exp_nz.float()).abs().max().item()}")
            if not torch.equal(got_nz, exp_nz):
                raise AssertionError(f"stage probe mismatch width {width} base {base}")
        rc = lib.quant_gather_launch(
            cp_n.data_ptr(), wp_n.data_ptr(), sl_n.data_ptr(), out.data_ptr(),
            1, 256, 16, 8, width, stream,
        )
        assert rc == 0
        torch.npu.synchronize()
        got = out.cpu().view(torch.bfloat16)
        print(f"gather width {width} bit_equal={torch.equal(got, ref_kv)} maxdiff={(got.float()-ref_kv.float()).abs().max().item()}")
        if not torch.equal(got, ref_kv):
            raise AssertionError(f"gather width {width} mismatch")
    print("DONE")


if __name__ == "__main__":
    main()
