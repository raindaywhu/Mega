"""Numerical smoke test for v2 packed gather. No vendor dispatch or timing."""

import argparse
import json

import torch

from .packed_decode import PackedDecode
from .qsmla_inputs import inputs, prepare
from .verify import compare


def example(fmt, batch, seed, device):
    q, sink, win, cmp, _ = inputs("r4", batch, seed)
    if fmt == "flashmla":
        win.width, cmp.width = 528, 288
    elif fmt != "cann":
        raise ValueError("unknown packed layout")
    kw, gold, _, _ = prepare(q, sink, win, cmp, "cpu", False, False)
    table = kw["cmp_block_table"]
    kw["cmp_block_table"] = (2 * table.unsqueeze(-1) + torch.arange(2, dtype=torch.int32)).flatten(1)
    for name, value in kw.items():
        if isinstance(value, torch.Tensor):
            kw[name] = value.to(device)
    for bank, page in (("cmp_kv", 64), ("ori_kv", 128)):
        width = kw[bank].size(-1)
        data = kw[bank].view(-1, page, 1, width)
        # Pad with poison. A flat offset will cross a poisoned row or the wrong page.
        buf = torch.full((len(data), page + 2, 1, width), 255, dtype=torch.uint8, device=device)
        kw[bank] = buf[:, :page].copy_(data)
    return q.to(device), kw, gold


def check(fmt, batch, seed, device):
    q, kw, gold = example(fmt, batch, seed, device)
    epoch = (1, 1, 7, 2, 2, 1)
    producer = PackedDecode(q, kw)
    consumer = PackedDecode(q, kw)
    slots = producer.mapped_long(epoch)
    actual = consumer(long_slots=slots, epoch=epoch).float().cpu()
    expected = producer().float().cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    metrics = compare(actual, gold, 0.02, 0.02)
    if not metrics["passed"]:
        raise AssertionError(metrics)
    kw["ori_topk_length"].zero_()
    changed = consumer(long_slots=slots, epoch=epoch).float().cpu()
    if not torch.isfinite(changed).all() or torch.equal(changed, actual):
        raise AssertionError("independent window not consumed")
    torch.testing.assert_close(changed, producer().float().cpu(), rtol=0, atol=0)
    return dict(
        layout=fmt,
        batch=batch,
        device=str(q.device),
        seed=seed,
        pitch=[kw[b + "_kv"].stride(0) for b in ("cmp", "ori")],
        **metrics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="assigned logical NPU id, omit for CPU simulation")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cpu"
    if args.device is not None:
        if args.device < 0:
            parser.error("nonnegative device required")
        import torch_npu  # noqa: F401

        device = f"npu:{args.device}"
        torch.npu.set_device(device)
    for fmt in ("cann", "flashmla"):
        print(json.dumps(check(fmt, args.batch, args.seed, device)), flush=True)


if __name__ == "__main__":
    main()
