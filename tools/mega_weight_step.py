"""Validate a trusted EP8 fixture and time its fixed, uncaptured L0–39 replay.

Run via scripts/weight_step.sh from the candidate root. Never promote a replay
to trace, generation, quality or service evidence.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

from mega import check_pod
from mega.check_chain import check_rows
from mega.target40 import golden
from mega.target40.backbone import BANKS, C2, POD, Backbone40, check
from rsi.backbone_receipt import validate
from rsi.v10_abba import quantiles

BINARY = Path("build/backbone40.so")
POD_LIB = Path("build/pod_ep8.so")
WARMUPS = 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(bundle):
    return {k: bundle[k] for k in ("checkpoint", "reference", "case_id")}


def inspect_rank(data, counts):
    pages = data["pages"]
    src, ref = data["inputs"], data["expected"]
    if len(src["layers"]) != 40 or len(data["swa"]) != 40:
        raise ValueError("missing layers or SWA")
    for layer in src["layers"]:
        for x, spec in zip(layer["pod"], POD, strict=True):
            check(x, spec, "POD weight or scale")
    for x in data["swa"]:
        check(x, (torch.uint8, 64, 128 * 528), "SWA")
    for layer in BANKS:
        bank = data["banks"][layer]
        check(bank["long"], (torch.uint8, 64 * pages, 64 * 288), "long")
        check(bank["index"], (torch.uint8, 64 * pages, 64 * 68), "index")
        if layer in C2:
            check(bank["ring"], (torch.float32, 64, 32, 2, 512), "ring")
        ids = check(src["pages"][layer], (torch.int32, 64, pages), "pages")
        if ids.min() < 0 or ids.max() >= ids.numel() or ids.unique().numel() != ids.numel():
            raise ValueError("invalid or shared pages")
    pos = check(src["position"], (torch.int32, 64), "position")
    if pos.min() < 0 or pos.max() >= 64 * pages:
        raise ValueError("position outside cache")
    if not golden.cache_evidence(ref) or not golden.route_evidence(ref):
        raise ValueError("need all cache rows and per-token routes")
    ids = check(ref["route_ids"], (torch.int64, 40, 64, 6), "route_ids")
    weights = check(ref["route_weights"], (torch.float32, 40, 64, 6), "route_weights")
    if (
        not torch.isfinite(weights).all()
        or ids.min() < 0
        or ids.max() >= 384
        or (ids.sort().values.diff() == 0).any()
    ):
        raise ValueError("invalid ordered routes")
    counts.scatter_add_(1, ids.flatten(1), torch.ones_like(ids.flatten(1)))
    return check(ref["stats"], (torch.int32, 40, 48), "stats").clone()


def check_group(path, reference_step=None):
    """CPU only. mmap one rank at a time. Inspect packed shapes, not the weight payload."""
    counts = torch.zeros(40, 384, dtype=torch.int64)
    stats = []
    for rank in range(8):
        data = golden.case(path, rank)
        if rank == 0:
            key, pages = identity(data), data["pages"]
        if identity(data) != key or data["pages"] != pages:
            raise ValueError("mixed checkpoint, reference, step or capacity")
        if reference_step and (key != reference_step["provenance"] or pages != reference_step["pages"]):
            raise ValueError("different input from captured golden")
        stats.append(inspect_rank(data, counts))
        del data
    if not torch.equal(counts, torch.cat(stats, dim=1).long()):
        raise ValueError("EP8 reference histograms disagree with ordered routes")
    return dict(status="INPUT_CHECK_ONLY", ranks=8, layers=40, pages=pages)


def reference(folder):
    records = [json.loads((folder / f"rank{i}.json").read_text()) for i in range(8)]
    ref = validate("golden", records, digest(BINARY))
    if ref != json.loads((folder / "summary.json").read_text()):
        raise ValueError("stale golden summary")
    if (
        not ref["routes_checked"]
        or not ref["cache_rows_checked"]
        or any(ref[k] is None for k in ("pipeline", "tiles", "schedule", "inner"))
    ):
        raise ValueError("need v12 golden with per-token routes and written cache rows")
    outputs = [r["cases"][0]["output_sha256"] for r in records]
    if any(not isinstance(h, str) or len(h) != 64 for h in outputs):
        raise ValueError("missing captured output digest")
    ref["evidence"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return ref, outputs


class FixedStep(Backbone40):
    def prepare(self, **kwargs):
        # golden.prepare has already moved the weights. Retain the bindings, not a second copy.
        super().prepare(**kwargs)
        self.bound = kwargs

    def restore(self, data):
        for dst, src in zip(self.swa, data["swa"], strict=True):
            dst.copy_(src)
        for layer in BANKS:
            for key in ("long", "index", "ring") if layer in C2 else ("long", "index"):
                self.banks[layer][key].copy_(data["banks"][layer][key])
        # Rebind the original input, page maps, history, Engram admission and scratch guards.
        super().prepare(**self.bound)


def verify(model, data, output, expected_digest):
    src, ref = data["inputs"], data["expected"]
    out = output.cpu()
    check_rows("uncaptured final", out, ref["result"])
    raw = bytes(out.view(torch.uint8).flatten().tolist())
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise AssertionError("uncaptured output differs from the captured replay")
    if not torch.equal(model.stats.cpu(), ref["stats"]):
        raise AssertionError("uncaptured expert histogram drift")
    cache = golden.cache_rows(model.swa, model.banks, src["position"], src["pages"])
    for layer in range(40):
        golden.check_cache_layer(layer, cache, ref)


def measure(model, data, expected_digest, samples, npu, barrier, clock=time.monotonic_ns):
    if model.taps:
        raise ValueError("capture enabled")
    start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    times, windows = [], []
    for i in range(WARMUPS + samples):
        if i:
            model.restore(data)
        npu.synchronize()
        barrier()
        npu.synchronize()
        # All eight processes share the host monotonic clock. NPU event clocks are local.
        begin_ns = clock()
        start.record()
        output = model.launch()
        end.record()
        end.synchronize()
        done_ns = clock()
        barrier()
        us = start.elapsed_time(end) * 1000.0
        model.finish()
        verify(model, data, output, expected_digest)
        if not math.isfinite(us) or us <= 0 or done_ns <= begin_ns:
            raise ValueError("invalid step duration")
        if i >= WARMUPS:
            times.append(us)
            windows.append([begin_ns, done_ns])
    return times, windows


@contextlib.contextmanager
def ep8_group(case_dir, ref, model_type, *, capture):
    """Share the checked local EP8 setup. Do not retry collectives on a failed group."""
    import torch.distributed as dist

    if tuple(os.getenv(k) for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "TASK_QUEUE_ENABLE")) != (
        "8",
        "8",
        "0",
    ):
        raise RuntimeError("requires a reserved single-node EP8 group and TASK_QUEUE_ENABLE=0")
    rank = int(os.environ["LOCAL_RANK"])
    data = golden.case(case_dir, rank)
    if identity(data) != ref["provenance"] or data["pages"] != ref["pages"]:
        raise ValueError("different input from captured golden")
    package, _ = check_pod.validate_sources()
    import torch_npu  # noqa: F401

    torch.npu.set_device(rank)
    import deep_gemm_pod.mega.inference as pod

    if (
        Path(pod.__file__).resolve()
        != Path(package.locate_file("deep_gemm_pod/mega/inference.py")).resolve()
    ):
        raise RuntimeError("POD import shadowed")
    dist.init_process_group("hccl")
    if dist.get_rank() != rank:
        raise RuntimeError("rank mismatch")
    lib = check_pod.library(POD_LIB)
    model = model_type(
        pages=data["pages"],
        device=torch.device(f"npu:{rank}"),
        rank=rank,
        library=BINARY,
        capture=capture,
        paired=ref["sparse_policy"] == "paired",
        window=bool(ref["schedule"]["window"]),
    )
    roots = []
    for _ in range(ref["roots"]):
        buf = pod.SymmBuffer(
            dist.group.WORLD, 384, 64, 6, 5120, 2304, num_shared_experts=1, input_dtype=torch.int8
        )
        roots.append((buf, check_pod.offsets(buf, rank, lib)))
    yield model, data, roots, dist
    dist.barrier()
    for buf, _ in roots:
        buf.destroy()
    dist.destroy_process_group()


def worker(case_dir, ref, outputs, folder, samples):
    with ep8_group(case_dir, ref, FixedStep, capture=False) as (model, data, roots, dist):
        rank = model.rank
        golden.prepare(model, data, roots)
        times, windows = measure(model, data, outputs[rank], samples, torch.npu, dist.barrier)
    record = dict(
        rank=rank,
        run=folder.name,
        evidence=ref["evidence"],
        binary=ref["binary"],
        pod=digest(POD_LIB),
        capture=False,
        event_us=times,
        host_windows_ns=windows,
    )
    with (folder / f"rank{rank}.json").open("x") as stream:
        json.dump(record, stream)


def summarize(ref, folder, samples):
    rows, windows = [], []
    pod_digest = digest(POD_LIB)
    for rank in range(8):
        row = json.loads((folder / f"rank{rank}.json").read_text())
        xs = row["event_us"]
        spans = row["host_windows_ns"]
        if (
            type(row["rank"]) is not int
            or row["rank"] != rank
            or row["run"] != folder.name
            or row["evidence"] != ref["evidence"]
            or row["binary"] != ref["binary"]
            or row["pod"] != pod_digest
            or row["capture"] is not False
            or not isinstance(xs, list)
            or len(xs) != samples
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in xs)
            or not isinstance(spans, list)
            or len(spans) != samples
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(x) is not int for x in pair)
                or not 0 <= pair[0] < pair[1]
                for pair in spans
            )
        ):
            raise ValueError("invalid or mixed rank timings")
        rows.append(xs)
        windows.append(spans)
    peaks = [max(step) for step in zip(*rows, strict=True)]
    walls, skew = [], []
    previous_end = 0
    for step in zip(*windows, strict=True):
        starts, ends = zip(*step, strict=True)
        if min(starts) < previous_end:
            raise ValueError("overlapping or misaligned EP8 steps")
        walls.append((max(ends) - min(starts)) / 1000)
        skew.append((max(starts) - min(starts)) / 1000)
        previous_end = max(ends)
    return dict(
        status="FIXED_STEP_REPLAY",
        capture=False,
        samples=samples,
        warmups=WARMUPS,
        layers=40,
        batch_per_rank=64,
        ranks=8,
        binary=ref["binary"],
        pod=pod_digest,
        pages=ref["pages"],
        roots=ref["roots"],
        sparse_policy=ref["sparse_policy"],
        pipeline=ref["pipeline"],
        trace_verified=False,
        service_verified=False,
        ep8_wall=dict(**quantiles(walls), total_us=sum(walls), mean_us=sum(walls) / samples),
        max_rank_event=quantiles(peaks),
        launch_skew=quantiles(skew),
        steps_us=dict(ep8_wall=walls, max_rank_event=peaks, launch_skew=skew),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "worker", "summary"))
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--samples", type=int, choices=range(1, 100), metavar="1..99")
    args = parser.parse_args()
    case_dir = Path(os.environ["MEGA_CASE_DIR"])
    if args.mode == "check":
        step = reference(args.golden)[0] if args.golden else None
        print(json.dumps(check_group(case_dir, step)))
        return
    if None in (args.golden, args.folder, args.samples):
        parser.error("need --golden, --folder and --samples")
    ref, outputs = reference(args.golden)
    if args.mode == "worker":
        worker(case_dir, ref, outputs, args.folder, args.samples)
    else:
        result = summarize(ref, args.folder, args.samples)
        with (args.folder / "summary.json").open("x") as stream:
            json.dump(result, stream)
        print(json.dumps({k: v for k, v in result.items() if k != "steps_us"}))


if __name__ == "__main__":
    main()
