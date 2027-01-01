"""Run the NPU packed-row decode probe against mega.quant.unpack_rows."""

import ctypes
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mega.quant import quantize_rows, unpack_rows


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
    print("DONE")


if __name__ == "__main__":
    main()
