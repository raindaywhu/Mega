"""Independent PyTorch oracle. No access to candidate taps during reference construction."""

# upstream-test: deepgemm/tests/test_attention.py::ref_paged_mqa_logits
# upstream-test: flashmla/tests/quant.py::quantize_k_cache
import runpy
from pathlib import Path

import torch

from mega.target40.kv import KVPair

kv = runpy.run_path(str(Path(__file__).with_name("reference_kv.py")))


def trials(pair, seed):
    d = kv["sample"](pair, seed)
    for name in ("base", "changed_l2", "restore", "window_only"):
        if name in ("changed_l2", "restore"):
            d["proj"][:, 0, 448].neg_()
        if name == "window_only":
            d["length"].zero_()
            d["append"].zero_()
        expected, extra = kv["reference"](d)
        pair.configure(d["length"], d["append"], d["pages"], d["swa_idx"])
        for k in (
            "proj",
            "ring",
            "norm",
            "wk",
            "knorm",
            "rope",
            "window",
            "q",
            "qsf",
            "weight",
            "long",
            "index",
            "swa",
        ):
            pair.data[k].copy_(d[k])
        kv["poison"](pair)
        taps = pair.launch()
        if not pair.on_cpu:
            torch.npu.synchronize()
        for key, value in extra.items():
            got = pair.data[key].cpu()
            if not torch.equal(got, value):
                pos = (got != value).nonzero()[0].tolist()
                raise AssertionError(f"{name} {key} {pos} got={got[tuple(pos)]} ref={value[tuple(pos)]}")
        yield name, taps, expected


def cases(device, seed):
    pair = KVPair(device=f"npu:{device}")
    continuous(pair, seed)
    yield from trials(pair, seed)


def continuous(pair, seed):
    """Four consecutive decode steps. Only the reference may reload its expected state."""
    d = kv["sample"](pair, seed)
    for k in (
        "ring",
        "norm",
        "wk",
        "knorm",
        "rope",
        "window",
        "q",
        "qsf",
        "weight",
        "long",
        "index",
        "swa",
    ):
        pair.data[k].copy_(d[k])
    pages = torch.arange(128, dtype=torch.int32).reshape(2, 64)
    starts = torch.tensor([30, 126, 1022, 0], dtype=torch.int32).repeat(16)
    for step in range(4):
        pos = starts + step
        d["length"].copy_((pos + 1) // 2)
        d["append"].copy_(pos % 2)
        d["swa_idx"].copy_(pages * 128 + pos % 128)
        if step == 1:
            # Include exact cancellation and signed zero. Other requests
            # have a nonzero pooled predecessor across wrap and page advance.
            d["proj"][::4, 0].neg_()
        elif step >= 2:
            d["proj"][:, 0].mul_(0.5)
        pair.configure(d["length"], d["append"], d["pages"], d["swa_idx"])
        pair.data["proj"].copy_(d["proj"])
        kv["poison"](pair)
        expected, extra = kv["reference"](d)
        taps = pair.launch()
        if not pair.on_cpu:
            torch.npu.synchronize()
        for name, value in {**taps, **{k: pair.data[k] for k in extra}}.items():
            ref = expected[name] if name in expected else extra[name]
            if not torch.equal(value.cpu(), ref):
                pos = tuple((value.cpu() != ref).nonzero()[0].tolist())
                raise AssertionError(
                    f"continuous step={step} bad {name} {pos} got={value.cpu()[pos]} ref={ref[pos]}"
                )
        for k in ("ring", "long", "index", "swa"):
            d[k] = extra[k]
