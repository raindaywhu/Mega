"""Single-launch FlashMLA -> DeepGEMM Wo diagnostic, fixed B64/H64 on 950DT.

Two successive device calls share all scratch and swap the long-cache indices.
The independent oracle uses constant rows within each bank, identity RoPE and
signed selection matrices. No installed FlashMLA or DeepGEMM Python is used.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

B = 64
OUT = 5120
ROWS = (0, 1, 63, 64, 127, 128, 511, 512)


def columns():
    # Wv selects a distinct head and lane per output. Wo crosses group boundaries.
    wv = (torch.arange(1024) * 157 + 23) % 4096
    wo = (torch.arange(OUT) * 237 + 17) % 8192
    return wv, wo


def values():
    sw = torch.where(torch.arange(B) % 2 == 0, 1.0, -1.0)
    q = (torch.arange(64) % 9 - 4).float() * 2
    gain = (1 + torch.arange(512) // 32 % 2).float()
    return sw, q, gain


def oracle(lengths, passes):
    """Exact grouped softmax including a zero-logit sink, then two gathers."""
    sw, q, gain = values()
    wv, wo = columns()
    lane = (wo // 1024) * 4096 + wv[wo % 1024]
    logit = q[None, :] / (512**0.5)
    short = 128 * torch.exp(sw[:, None] * logit)
    outputs = []
    for sign in (1, -1)[:passes]:
        long = lengths[:, None] * torch.exp(sign * logit)
        avg = (sw[:, None] * short + sign * long) / (1 + short + long)
        outputs.append(avg[:, lane // 512] * gain[lane % 512])
    return torch.stack(outputs)


def fixture(lengths):
    sw, q, gain = values()
    query = torch.zeros(B, 64, 512, dtype=torch.bfloat16)
    query[:, :, 0] = q
    win = torch.empty(B, 128, 528, dtype=torch.uint8)
    win[:, :, :512] = torch.where(sw > 0, 0x38, 0xB8).byte()[:, None, None]  # E4M3 +/-1
    win[:, :, 512:] = (126 + gain[::32]).byte()  # UE8M0 1 and 2
    long = torch.empty(16, 64, 288, dtype=torch.uint8)
    long[:8, :, :256] = 0x22  # two +1 E2M1 nibbles
    long[8:, :, :256] = 0xAA  # two -1 E2M1 nibbles
    long[:, :, 256:] = torch.where(gain[::16] == 1, 0x38, 0x40).byte()  # E4M3
    indices = torch.arange(1024, dtype=torch.int32).reshape(2, 1, 512).repeat(1, B, 1)
    indices.masked_fill_(torch.arange(512)[None, None, :] >= lengths[None, :, None], -1)
    rope = torch.zeros(1, 64)
    rope[:, :32] = 1
    wv_col, wo_col = columns()
    wv = torch.zeros(8, 1024, 4096, dtype=torch.uint8)
    wv[:, torch.arange(1024), wv_col] = 0x38
    wo = torch.zeros(OUT, 8192, dtype=torch.uint8)
    wo[torch.arange(OUT), wo_col] = 0x38
    tensors = [
        query,
        win,
        torch.arange(B * 128, dtype=torch.int32).view(B, 128),
        torch.zeros(64),
        torch.empty(B, 64),
        long,
        indices,
        torch.zeros(B, dtype=torch.int32),
        rope,
        torch.empty(B, 8, 4096, dtype=torch.uint8),
        torch.empty(8, 64, B, dtype=torch.int16),
        torch.empty(B, 1024, dtype=torch.uint8),
        wv,
        torch.full((8, 64, 1024), 0x7F7F, dtype=torch.int16),
        wo,
        torch.full((128, OUT), 0x7F7F, dtype=torch.int16),
        torch.empty(B, 8192, dtype=torch.uint8),
        torch.empty(128, B, dtype=torch.int16),
        torch.full((2, B, OUT), float("nan"), dtype=torch.bfloat16),
        lengths,
    ]
    return tensors


def compare(actual, expected):
    if actual.shape != expected.shape or not torch.isfinite(actual).all():
        raise ValueError("invalid or unwritten Wo output")
    # Allow E4M3 rounding on the Flash output and BF16 accumulation error.
    # The selection projections are exact on the already quantized values.
    error = (actual.float() - expected).abs()
    bad = error > 0.012 + 0.071 * expected.abs()
    if bad.any():
        i = tuple(bad.nonzero()[0].tolist())
        raise ValueError(f"pass,row,col={i} actual={actual[i].item()} expected={expected[i].item()}")
    return float(error.max())


def run(device, library):
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    torch.set_num_threads(2)
    launch = ct.CDLL(str(library.resolve())).mega_flash_wo_b64
    launch.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_uint, ct.c_void_p]
    launch.restype = ct.c_int
    lengths = torch.full((B,), 512, dtype=torch.int32)
    tensors = [x.to(f"npu:{device}") for x in fixture(lengths)]
    addresses = (ct.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))
    results = []
    for passes, mixed in [(1, False), (2, False), (2, True)]:
        if mixed:
            lengths = torch.tensor(ROWS, dtype=torch.int32).repeat(B // len(ROWS))
            tensors[19].copy_(lengths)
            ids = torch.arange(1024, dtype=torch.int32).view(2, 1, 512).repeat(1, B, 1)
            ids.masked_fill_(torch.arange(512)[None, None, :] >= lengths[None, :, None], -1)
            tensors[6].copy_(ids)
        tensors[18].fill_(float("nan"))
        torch.npu.synchronize()
        print(f"reuse B64 passes={passes} mixed={mixed}", flush=True)
        status = launch(addresses, len(tensors), passes, torch.npu.current_stream().npu_stream)
        if status:
            raise RuntimeError(f"launch failed {status}")
        torch.npu.synchronize()
        y = tensors[18].cpu()
        if passes == 1 and not torch.isnan(y[1]).all():
            raise ValueError("wrote past first output")
        expected = oracle(lengths, passes)
        error = compare(y[:passes], expected)
        if passes == 2:
            try:
                compare(y[0:1].expand_as(expected), expected)
            except ValueError:
                pass
            else:
                raise ValueError("stale second-pass data would pass")
        results.append(dict(passes=passes, mixed=mixed, max_abs=error))
    return dict(cases=results, negative_control=True, model_verified=False, trace_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--library", type=Path, default=Path("build/target40.so"))
    args = parser.parse_args()
    print("REUSE_RESULT=" + json.dumps(run(args.device, args.library)))
