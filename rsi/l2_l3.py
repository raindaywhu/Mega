"""Fixed development check for one real L2 Full -> L3 Reuse device invocation.

The independent test author supplies cases(device, seed) with NPU taps and a
separate CPU reference. Only summaries leave the test process. Numerical taps
cannot prove a launch count, physical topology, or checkpoint provenance.
"""

import json
import runpy
import sys

# All rows belong to active requests. The compressed tap is an actually selected
# C2 row (the first valid TopK entry in this fixture), unpacked for comparison.
SHAPES = {
    "hc2": (4, 5120),
    "in3": (4, 5120),
    "hc3": (4, 5120),
    "kv2": (512,),
    "kv3_read": (512,),
    "topk2": (512,),
    "topk3_read": (512,),
    **{f"window{i}": (512,) for i in (2, 3)},
    **{f"{stage}{i}": (5120,) for stage in ("attn", "moe") for i in (2, 3)},
    **{f"routes{i}": (6,) for i in (2, 3)},
}
LINKS = (("hc2", "in3"), ("kv2", "kv3_read"), ("topk2", "topk3_read"))
CASES = ("base", "changed_l2", "restore")
REL_L2 = 0.025  # Per-row development bound only. Service quality is checked separately.


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_case(actual, reference):
    import torch

    require(set(actual) == set(reference) == set(SHAPES), "missing or unexpected tap")
    batch = reference["hc2"].size(0)
    require(batch > 0, "empty cross-layer fixture")
    peak = 0.0
    for name, dims in SHAPES.items():
        a, b = actual[name], reference[name]
        require(a.shape == b.shape == (batch, *dims), f"bad shape for {name}")
        if name.startswith(("routes", "topk")):
            require(all(x.dtype in (torch.int32, torch.int64) for x in (a, b)), f"noninteger {name}")
            require(torch.equal(a, b), f"wrong IDs in {name}")
            if name.startswith("routes"):
                require(bool(((a >= 0) & (a < 384)).all()), f"expert range {name}")
                require(bool((a.sort().values.diff() != 0).all()), f"duplicate expert in {name}")
            else:
                require(bool((a[:, 0] >= 0).all()), f"no selected row in {name}")
            continue
        require(a.is_floating_point() and b.is_floating_point(), f"bad dtype for {name}")
        x, y = a.float().flatten(1), b.float().flatten(1)
        error = (x - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-8)
        bad = (~torch.isfinite(error)) | (error > REL_L2)
        if bad.any():
            row = int(bad.nonzero()[0, 0])
            raise ValueError(f"{name} row={row} relative L2={float(error[row]):.6g}")
        peak = max(peak, float(error.max()))
    for written, consumed in LINKS:
        for values in (actual, reference):
            require(torch.equal(values[written], values[consumed]), f"broken {written} -> {consumed}")
    for values in (actual, reference):
        require(not torch.equal(values["window2"], values["window3"]), "aliased sliding windows")
    return peak


def verify(cases, device):
    import torch

    base = None
    storage = None
    peak = 0.0
    total = 0
    for expected_name, (name, taps, reference) in zip(CASES, cases, strict=True):
        require(name == expected_name, f"expected {expected_name}")
        require(all(t.device == device for t in taps.values()), "wrong tap device")
        layout = {key: (t.data_ptr(), t.shape) for key, t in taps.items()}
        if storage is None:
            storage = layout
        require(layout == storage, "tap address or shape changed during replay")
        for written, consumed in LINKS:
            require(layout[written][0] != layout[consumed][0], f"aliased taps {written} and {consumed}")
        require(all(t.device.type == "cpu" for t in reference.values()), "CPU reference required")
        # Freeze this observation before the next iteration reuses the device addresses.
        actual = {k: v.detach().cpu().clone() for k, v in taps.items()}
        peak = max(peak, check_case(actual, reference))
        if base is None:
            base = actual
        elif name == "changed_l2":
            for key in ("hc2", "kv2", "topk2", "hc3"):
                require(not torch.equal(base[key], actual[key]), f"non-discriminating L2 edit at {key}")
            # A stale predecessor must fail even if other outputs are correct.
            for _, read in LINKS:
                try:
                    check_case({**actual, read: base[read]}, reference)
                except ValueError:
                    continue
                raise ValueError(f"stale {read} went undetected")
        else:
            require(all(torch.equal(base[k], actual[k]) for k in SHAPES), "restore mismatch")
        total += 1
    return dict(
        cases=total,
        layers=[2, 3],
        max_relative_l2=peak,
        negative_control=True,
        evidence="L2 to L3 state, selected C2 row, TopK, independent windows, Attention and MoE",
        limitations="Development fixture only. No independent launch, EP or checkpoint verification.",
    )


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401

    index, seed = map(int, sys.argv[1:3])
    torch.npu.set_device(index)
    torch.set_num_threads(2)
    driver = runpy.run_path("tests/target40/l2_l3.py", run_name="rsi_independent_test")
    report = verify(driver["cases"](index, seed), torch.device(f"npu:{index}"))
    print("DEV_RESULT=" + json.dumps(report))
