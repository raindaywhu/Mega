"""Single-card correctness, deterministic replay and matched NPU timing."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path

import torch

from .attention import (
    DEFAULT_SCALE,
    DIM,
    ROOT,
    TILE,
    DualBank,
    PagedAttention,
    dense_reference,
    materialize,
    resolve_slots,
    tiled_reference,
)


def synthetic_inputs(tokens, heads, topk, seed, *, full=False):
    """Small unrelated page pools; topk is the selected width, not context length."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(tokens, heads, DIM, generator=g).bfloat16()
    sink = torch.randn(heads, generator=g)
    pages = max(4, math.ceil(topk / TILE) + 1)
    cmp = torch.randn(tokens * pages, TILE, 1, DIM, generator=g).bfloat16()
    swa = torch.randn(tokens * 2, TILE, 1, DIM, generator=g).bfloat16()
    st = torch.randperm(tokens * 2, generator=g).int().view(tokens, 2)
    ct = torch.randperm(tokens * pages, generator=g).int().view(tokens, pages)
    lens = torch.randint(130, 256, (tokens,), generator=g, dtype=torch.int32)
    lens[-1] = 17 if tokens > 1 else 185
    visible = torch.full_like(lens, pages * TILE - 3)
    logical = torch.stack(
        [torch.randperm(pages * TILE - 3, generator=g)[:topk] for _ in range(tokens)]
    ).int()
    if full:
        lens.clamp_min_(TILE)
    elif tokens > 1:
        logical[-1].fill_(-1)
    if topk and not full:
        # Keep the one live tail entry at K=513. The second query is empty.
        logical[0, 0 if topk > 1 and topk % (2 * TILE) == 1 else -1] = -1
    return q, sink, swa, st, lens, cmp, ct, visible, logical


def synthetic(tokens, heads, topk, seed):
    q, sink, swa, st, lens, cmp, ct, visible, logical = synthetic_inputs(tokens, heads, topk, seed)
    slots = resolve_slots(swa, st, lens, cmp, ct, visible, logical)
    return dict(q=q, compressed=cmp, swa=swa, slots=slots, sink=sink, scale=DEFAULT_SCALE)


def tail_case(tiles):
    """One valid row at every possible lane, followed by two empty controls."""
    if tiles not in (2, 4):
        raise ValueError("use 2 tiles for SWA or 4 for compressed")
    t = TILE + 2
    slots = torch.full((t, tiles * TILE), -1, dtype=torch.int32)
    lanes = torch.arange(TILE)
    slots[lanes, (tiles - 1) * TILE + lanes] = 0
    slots[-1, -TILE:] = TILE  # one beyond the last valid row
    q = torch.zeros(t, 8, DIM, dtype=torch.bfloat16)
    w = torch.ones(1, TILE, 1, DIM, dtype=torch.bfloat16)
    c = w * 2
    # Zero logits and one zero-valued sink split the mass equally.
    expected = torch.zeros_like(q, dtype=torch.float32)
    expected[:TILE] = 0.5 if tiles == 2 else 1.0
    return dict(q=q, compressed=c, swa=w, slots=slots, sink=torch.zeros(8), expected=expected)


def compare(output, gold, atol, rtol):
    delta = (output - gold).abs()
    if not torch.isfinite(delta).all():
        raise AssertionError("nonfinite output or reference")
    return dict(
        max_abs=delta.max().item(),
        mean_abs=delta.mean().item(),
        relative_l2=(delta.norm() / gold.norm().clamp_min(1.0e-12)).item(),
        passed=bool(torch.allclose(output, gold, atol=atol, rtol=rtol)),
    )


def time_plans(variants, args, tokens):
    # Rotate and reverse order to distribute drift. One ctypes call per burst.
    plans = list(variants)
    times = {name: [] for name in plans}
    for _ in range(args.warmup):
        for op, plan in variants.values():
            op.enqueue(plan)
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    for r in range(args.samples):
        shift = r % len(plans)
        order = plans[shift:] + plans[:shift]
        for name in order + order[::-1]:
            op, plan = variants[name]
            start.record()
            op.enqueue(plan, repeat=args.burst)
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop) * 1000.0 / args.burst
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("unusable event timing")
            times[name].append(elapsed)

    def summary(xs):
        mid = statistics.median(xs)
        tail = sorted(xs)[math.ceil(len(xs) * 0.95) - 1]
        return dict(
            p50=mid,
            p95=tail,
            samples=xs,
            query_rows_per_s_p50=tokens * 1.0e6 / mid,
            query_rows_per_s_at_p95_latency=tokens * 1.0e6 / tail,
            ratio_vs_h8_serial=statistics.median(times["h8_serial"]) / mid,
        )

    return {name: summary(xs) for name, xs in times.items()}


def describe_work(c, w, slots, heads, groups):
    bound = torch.full((slots.shape[1],), c.numel() // DIM, dtype=torch.int64)
    bound[TILE : 2 * TILE] = w.numel() // DIM
    valid = (slots >= 0) & (slots < bound)
    selected = int(valid.sum())
    # The kernel can skip exactly one terminal tile per query. Internal
    # all-masked tiles and other trailing tiles still issue QK and PV.
    skipped = int((~valid[:, -TILE:].any(dim=1)).sum())
    active_tiles = slots.numel() // TILE - skipped
    # GM request payload only. L2 reuse, instruction overhead, Q and indices excluded.
    return dict(
        visible_slots=valid.sum(1).tolist(),
        skipped_tail_tiles=skipped,
        valid_fraction=selected / slots.numel(),
        work={
            f"h{n}": dict(
                teams=slots.shape[0] * heads // n,
                selected_kv_request_bytes=selected * DIM * 2 * (heads // n),
                qk_pv_mmad_calls=8 * active_tiles * (heads // n),
            )
            for n in groups
        },
    )


def run_case(data, device, args, result):
    q, c, w, slots, sink = (data[k] for k in ("q", "compressed", "swa", "slots", "sink"))
    if data.get("correctness_only", False) and args.samples:
        raise ValueError("compacted or dequantized captures cannot be benchmarked")
    scale = float(data.get("scale", DEFAULT_SCALE))
    result.update(
        tokens=q.shape[0],
        heads=q.shape[1],
        physical_width=slots.shape[-1],
        scale=scale,
    )
    host = device == "cpu"

    def move(*xs):
        return tuple(x.to(device).contiguous() for x in xs)

    shared = move(q, c, w, slots, sink)
    groups = (8, 16, 32) if q.shape[1] % 32 == 0 else (8, 16) if q.shape[1] % 16 == 0 else (8,)
    variants = {}
    for n in groups:
        op = PagedAttention(*shared, scale=scale, host_test=host, group_heads=n)
        for plan in op.plans:
            variants[f"h{n}_{plan}"] = (op, plan)
    result.update(describe_work(c, w, slots, q.shape[1], groups))
    kv, valid = materialize(c, w, slots)
    gold = dense_reference(q, kv, valid, sink, scale)
    tiled = tiled_reference(q, kv, valid, sink, scale)
    controls = {}
    if not args.paged_only:
        ctrl = DualBank(*move(q, kv, valid, sink), scale=scale, host_test=host)
        controls = {"packed_serial": (ctrl, False), "packed_overlap": (ctrl, True)}
    baseline = None
    checks = result["checks"] = {}
    for name, (call, mode) in (controls | variants).items():
        print(f"check {name} rows={q.shape[0]} heads={q.shape[1]} width={slots.shape[1]}", flush=True)
        call.out.fill_(float("nan"))
        got = call.enqueue(mode).cpu().clone()
        info = checks[name] = {
            "vs_dense": compare(got, gold, 0.01, 0.01),
            "vs_tiled": compare(got, tiled, 0.002, 0.003),
        }
        if name == "h8_serial":
            baseline = got
        if name in variants:
            info["bit_equal_h8_serial"] = torch.equal(got, baseline)
        if "expected" in data:
            expected = data["expected"].float()
            if expected.shape != got.shape:
                raise ValueError("fixture expected must have Q shape")
            info["vs_external"] = compare(got, expected, 0.02, 0.02)
        for _ in range(args.replays):
            call.out.fill_(float("nan"))
            if not torch.equal(call.enqueue(mode).cpu(), got):
                raise AssertionError(f"unstable replay: {name}")
        if not all(v["passed"] if isinstance(v, dict) else v for v in info.values()):
            raise AssertionError(f"accuracy failure: {name}: {info}")
    if not host and args.samples:
        result["event_us"] = time_plans(variants, args, q.shape[0])
        result["lowest_p50"] = min(variants, key=lambda k: result["event_us"][k]["p50"])
        for name, (op, plan) in variants.items():
            if not torch.equal(op.enqueue(plan).cpu(), baseline):
                raise AssertionError(f"post-stress mismatch: {name}")
    result["passed"] = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-test", action="store_true", help="functional only, never emit latency")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--suite", choices=["smoke", "matrix", "throughput", "tail"], default="smoke")
    parser.add_argument("--paged-only", action="store_true", help="omit pre-gathered controls")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--burst", type=int, default=10)
    args = parser.parse_args()
    if (
        min(args.samples, args.warmup, args.replays) < 0
        or not (1 <= args.burst <= 10000)
        or (args.host_test and args.samples)
    ):
        parser.error("invalid counts or CPU timing requested")
    if args.fixture and args.fixture.resolve() == args.output.resolve():
        parser.error("output must differ from fixture")
    cases = [(1, 8, 128), (2, 8, 513)]
    if args.suite == "matrix":
        cases.extend(
            [(1, 8, 0), (4, 8, 512), (8, 8, 512), (16, 8, 512), (32, 8, 512), (8, 16, 1024), (4, 8, 2048),
             (4, 32, 512)]
        )
    if args.suite == "tail":
        if args.samples or args.fixture:
            parser.error("tail is a correctness suite with fixed inputs")
        args.paged_only = True
        cases = [2, 4]
    if args.suite == "throughput":
        cases = [(t, h, 512) for h in (8, 16, 64) for t in (16, 32, 64, 128)]
        cases.extend([(64, 16, 2048), (64, 64, 2048)])
    lib = ROOT / "build" / ("host.so" if args.host_test else "mega.so")
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    info = dict(
        backend="host-functional" if args.host_test else "950DT",
        git=rev.stdout.strip() or "unknown",
        python=platform.python_version(),
        torch=str(torch.__version__),
        seed=args.seed,
        suite=args.suite if not args.fixture else "fixture",
        paged_only=args.paged_only,
        warmup=args.warmup,
        samples=args.samples,
        burst=args.burst,
        replays=args.replays,
        cases=[],
        passed=False,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)

    def write():
        args.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")

    try:
        info["library_sha256"] = hashlib.sha256(lib.read_bytes()).hexdigest()
        torch.set_num_threads(2)
        device = "cpu"
        if not args.host_test:
            import torch_npu

            torch.npu.set_device(args.device)
            device = f"npu:{args.device}"
            info.update(
                torch_npu=str(torch_npu.__version__), device_name=torch.npu.get_device_name(args.device)
            )
        if args.fixture:
            cases = [None]
        for shape in cases:
            result = {"passed": False}
            info["cases"].append(result)
            write()
            if args.fixture:
                data = torch.load(args.fixture, map_location="cpu", weights_only=True)
            elif args.suite == "tail":
                data = tail_case(shape)
                result["tail_bank"] = "swa" if shape == 2 else "compressed"
            else:
                data = synthetic(*shape, args.seed)
                result["requested_topk"] = shape[2]
            run_case(data, device, args, result)
            if "event_us" in result:
                print("p50 us", {k: round(v["p50"], 3) for k, v in result["event_us"].items()}, flush=True)
            write()
        info["passed"] = True
        print("PASS", args.output, flush=True)
    except Exception as exc:
        info["error_type"] = type(exc).__name__
        raise
    finally:
        write()


if __name__ == "__main__":
    main()
