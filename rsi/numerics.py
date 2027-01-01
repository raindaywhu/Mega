"""Frozen numerical check for the first real device function after the control probe."""

import ctypes
import json
import sys


def check_trace(x, weights, taps):
    import torch

    if taps.shape != (40, *x.shape) or taps.dtype != torch.bfloat16:
        raise AssertionError("incorrect tap tensor")
    # Use the observed predecessor per layer to isolate one rounding boundary at a time.
    # Also compare the end of the chain with a separately advanced reference.
    reference = x
    for layer, weight in enumerate(weights):

        def norm(t, w=weight):
            a = t.float()
            return (a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6) * w.float()).bfloat16()

        expected = norm(x if not layer else taps[layer - 1])
        actual = taps[layer]
        error = (actual.float() - expected.float()).abs()
        bad = (~torch.isfinite(actual)) | (error > (expected.float().abs() * 0.009 + 1e-6))
        if bad.any():
            row, col = bad.nonzero()[0].tolist()
            raise AssertionError(
                f"L{layer} row={row} col={col} expected={expected[row, col]} got={actual[row, col]}"
            )
        reference = norm(reference)
    denom = reference.float().norm().clamp_min(1e-10)
    relative = float((reference.float() - taps[-1].float()).norm() / denom)
    if not relative < 0.025:
        raise AssertionError(f"40-layer RMSNorm relative L2={relative}")
    return relative


def run(device, seed):
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(2)
    torch.npu.set_device(device)
    fn = ctypes.CDLL("./build/target40.so").mega_rms40
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint, ctypes.c_void_p]
    gen = torch.Generator().manual_seed(seed)
    errors = []
    for batch in (1, 17, 64):
        dev = f"npu:{device}"
        x, weights, y = [
            torch.empty(shape, dtype=torch.bfloat16, device=dev)
            for shape in ((batch, 5120), (40, 5120), (40, batch, 5120))
        ]
        for repeat in range(2):
            inputs = torch.randn(batch, 5120, generator=gen).bfloat16()
            if batch > 1:
                inputs[-1].zero_()
            values = (0.875 + 0.25 * torch.rand(40, 5120, generator=gen)).bfloat16()
            if repeat:
                values[20].neg_()
            x.copy_(inputs)
            weights.copy_(values)
            y.fill_(float("nan"))
            torch.npu.synchronize()
            code = fn(
                x.data_ptr(), weights.data_ptr(), y.data_ptr(), batch, torch.npu.current_stream().npu_stream
            )
            torch.npu.synchronize()
            if code or not torch.equal(x.cpu(), inputs) or not torch.equal(weights.cpu(), values):
                raise AssertionError(f"launch rc={code} or input modified")
            errors.append(check_trace(inputs, values, y.cpu()))
    return dict(cases=len(errors), max_relative_l2=max(errors), model_verified=False, trace_verified=False)


if __name__ == "__main__":
    print("RMS_RESULT=" + json.dumps(run(int(sys.argv[1]), int(sys.argv[2]))))
