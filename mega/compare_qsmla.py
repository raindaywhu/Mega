"""Single-card native QSMLA A/B. The host smoke test never reports NPU times."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
from contextlib import nullcontext
from pathlib import Path

import torch

from .attention import ROOT, PagedAttention
from .qsmla_inputs import Bridge, inputs, original_check, prepare
from .verify import compare


def native_call(q, kw, backend, ops):
    """Match dsa_v41.py metadata + packaged_attention.py compute dispatch."""
    meta = dict(
        cu_seqlens_q=kw["cu_seqlens_q"],
        batch_size=q.shape[0],
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=True,
        ori_topk=kw["ori_sparse_indices"].shape[-1],
        cmp_topk=kw["cmp_sparse_indices"].shape[-1],
    )
    o, c = kw["ori_topk_length"], kw["cmp_topk_length"]
    if backend == "vllm":
        plan = ops.mixed_quant_sparse_flash_mla_metadata(
            o, c, num_heads_q=64, num_heads_kv=1, head_dim=512, quant_mode=1, **meta
        )

        def run():
            return ops.mixed_quant_sparse_flash_mla(q, quant_mode=1, metadata=plan, **kw)[0]
    elif backend == "cann":
        # vLLM passes 1 through for metadata and maps compute 1 -> 4.
        plan = ops.mixed_quant_sparse_flash_mla_metadata.default(
            64, 1, 512, 1, ori_topk_length=o, cmp_topk_length=c, **meta
        )

        def run():
            return ops.mixed_quant_sparse_flash_mla.default(q, 4, rope_head_dim=64, metadata=plan, **kw)[0]
    else:
        raise ValueError("unrecognized backend")
    return run, plan


def stats(xs, batch):
    median = statistics.median(xs)
    tail = sorted(xs)[math.ceil(0.95 * len(xs)) - 1]
    return dict(p50_us=median, p95_us=tail, query_rows_per_s=batch * 1e6 / median, raw_us=xs)


def summarize(times, batch):
    result = {name: stats(samples, batch) for name, samples in times.items()}
    ratios = {}
    for name in ("mega_core", "mega_packed"):
        if name in result:
            ratios[name] = {k: result["native"][k] / result[name][k] for k in ("p50_us", "p95_us")}
    return dict(variants=result, native_over_mega=ratios)


def time_calls(calls, args):
    """Place eviction before timing. A burst is a single sample, not N observations."""
    npu = torch.npu
    flush = None
    if args.flush_mib:
        flush = torch.empty(args.flush_mib * 1024**2, dtype=torch.uint8, device=f"npu:{args.device}")
    start = npu.Event(enable_timing=True)
    stop = npu.Event(enable_timing=True)
    names = list(calls)
    times = {name: [] for name in names}
    for _ in range(args.warmup):
        for run in calls.values():
            run()
    npu.synchronize()
    for i in range(args.samples):
        shift = i % len(names)
        order = names[shift:] + names[:shift]
        for name in order + order[::-1]:
            run = calls[name]
            if flush is not None:
                flush.fill_(i % 251)
            start.record()
            for _ in range(args.burst):
                run()
            stop.record()
            stop.synchronize()
            elapsed = start.elapsed_time(stop) * 1000.0 / args.burst
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("unusable event timer")
            times[name].append(elapsed)
    return summarize(times, args.batch)


def capture(run):
    # Keep graph outputs, the original closures and all bound buffers alive.
    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.current_stream()):
        result = run()

    def replay():
        graph.replay()
        return result

    # A missing raw launch in capture must not pass by returning a stale buffer.
    result.fill_(float("nan"))
    return replay


def validate(calls, refs, record):
    outputs = {}
    for key, run in calls.items():
        val = run()
        dtype = torch.float32 if key in ("mega_core", "legacy_r4") else torch.bfloat16
        if val.dtype != dtype or val.shape != refs[key].shape:
            raise ValueError(f"{key} output ABI: {val.shape} {val.dtype}")
        out = val.detach().cpu().float().clone()
        outputs[key] = out
        record[key] = compare(out, refs[key], 0.02, 0.02)
        if not record[key]["passed"]:
            raise AssertionError(f"{key} failed CPU reference: {record[key]}")
        if not torch.equal(run().detach().cpu().float(), out):
            raise AssertionError(f"{key} changed on replay")
    if "mega_packed" in outputs:
        # Same BF16 values and compact lane positions as the core. Catch address,
        # scale or decoding errors independent of native approximation differences.
        if not torch.equal(outputs["mega_packed"], outputs["mega_core"].bfloat16().float()):
            raise AssertionError("packed bridge and BF16 core disagree")
        if "native" in outputs:
            record["packed_vs_native"] = compare(outputs["mega_packed"], outputs["native"], 0.02, 0.02)
            if not record["packed_vs_native"]["passed"]:
                raise AssertionError("packed comparison failed")
    return outputs


def digest(tensors):
    h = hashlib.sha256()
    for x in tensors:
        x = x.detach().cpu().contiguous()
        h.update(str((tuple(x.shape), x.dtype)).encode())
        h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_case(name, args, device, ops, result, save):
    q, sink, w, c, original = inputs(name, args.batch, args.seed, args.history)
    result.update(
        case=name,
        batch=args.batch,
        heads=64,
        dimension=512,
        window=128,
        topk=512,
        history=args.history if name == "long2" else None,
        ori_pages=w.pages,
        cmp_pages=c.pages,
        effective_rows=dict(ori=int((w.ids >= 0).sum()), cmp=int((c.ids >= 0).sum())),
        logical_sha256=digest([q, sink, w.ids, c.ids, w.length, c.length, w.table, c.table]),
        phase="pack",
        passed=False,
    )
    save()
    print(name, result["effective_rows"], flush=True)
    kw, gold, core, rel = prepare(q, sink, w, c, device, args.writer == "vllm", not args.native_only)
    result.update(kv_relative_l2=rel, phase="native_metadata")
    payload = []
    for bank, prefix in ((w, "ori"), (c, "cmp")):
        phys = bank.physical()[bank.ids >= 0].long().to(device)
        payload.append(kw[prefix + "_kv"].view(-1, bank.width).index_select(0, phys))
    result["selected_payload_sha256"] = digest(payload)
    save()
    calls, refs = {}, {}
    query = core.inputs[0] if core is not None else q.to(device)
    if not args.host_test:
        native, plan = native_call(query, kw, args.backend, ops)
        result["metadata_ints"] = plan.numel()
        calls["native"] = native
        refs["native"] = gold
        torch.npu.synchronize()
        result["phase"] = "native_preflight"
        save()
        validate({"native": native}, refs, result.setdefault("preflight", {}))
        print("Native QSMLA preflight passed", flush=True)
    if core is not None:
        result["phase"] = "mega_bridge"
        save()
        bridge = Bridge(query, kw["sinks"], kw, args.plan)
        calls["mega_core"] = lambda: core.enqueue(args.plan)
        calls["mega_packed"] = bridge
        refs.update(mega_core=gold, mega_packed=gold)
    result["phase"] = "correctness"
    save()
    checked = validate(calls, refs, result.setdefault("checks", {}))
    if args.host_test:
        result.update(phase="complete", passed=True)
        return
    if name == "r4" and core is not None:
        result["phase"] = "legacy_r4"
        save()
        legacy, legacy_gold = original_check(original, device)

        def legacy_call():
            return legacy.enqueue("pingpong")

        validate({"legacy_r4": legacy_call}, {"legacy_r4": legacy_gold}, result["checks"])
        # Exactly the old repeated C ABI. Distinct from the interleaved comparison.
        if not args.flush_mib:
            for _ in range(args.warmup):
                legacy_call()
            torch.npu.synchronize()
            xs = []
            a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            for _ in range(2 * args.samples):
                a.record()
                legacy.enqueue("pingpong", repeat=args.burst)
                b.record()
                b.synchronize()
                xs.append(a.elapsed_time(b) * 1000 / args.burst)
            if not all(math.isfinite(x) and x > 0 for x in xs):
                raise ValueError("legacy timer")
            result["legacy_r4"] = stats(xs, args.batch)
    modes = ["eager", "graph"] if args.mode == "both" else [args.mode]
    for mode in modes:
        result["phase"] = mode
        save()
        bench = calls if mode == "eager" else {key: capture(fn) for key, fn in calls.items()}
        if mode == "graph":
            # A final cast alone could replay a stale raw kernel result. Perturb
            # the shared Q buffer and verify that each captured path consumes it.
            query.zero_()
            for key, fn in bench.items():
                changed = fn().cpu().float()
                if not torch.isfinite(changed).all() or torch.equal(changed, checked[key]):
                    raise AssertionError(f"graph ignored changed Q: {key}")
            query.copy_(q)
        for name2, fn in bench.items():
            if not torch.equal(fn().cpu().float(), checked[name2]):
                raise AssertionError(f"capture or pre-timing mismatch: {name2}")
        timing = time_calls(bench, args)
        for key, fn in bench.items():
            if not torch.equal(fn().cpu().float(), checked[key]):
                raise AssertionError(f"post-stress mismatch: {key}")
        result[mode] = timing
        print(name, mode, {k: round(x["p50_us"], 2) for k, x in timing["variants"].items()}, flush=True)
        save()
    result.update(phase="complete", passed=True)


def versions():
    out = {}
    for pkg in ("vllm", "vllm-ascend", "cann-ops-transformer", "cannbotdsl", "torch-npu"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "unknown"
    return out


def parse(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("r4", "full", "long2", "both"), default="both")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32, 64, 96, 128), default=64)
    parser.add_argument("--history", type=int, choices=(131072, 262144), default=131072)
    parser.add_argument("--mode", choices=("graph", "eager", "both"), default="both")
    parser.add_argument("--writer", choices=("vllm", "fixture"), default="vllm")
    parser.add_argument("--backend", choices=("vllm", "cann"), default="vllm")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--plan", choices=PagedAttention.plans, default="pingpong")
    parser.add_argument("--seed", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--burst", type=int, default=10)
    parser.add_argument("--flush-mib", type=int, default=0)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--host-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.samples < 1 or args.warmup < 1 or not 1 <= args.burst <= 10000:
        parser.error("invalid sample, warmup or burst counts")
    if args.flush_mib < 0 or (args.flush_mib and args.burst != 1):
        parser.error("eviction requires --burst 1 and positive --flush-mib")
    if args.host_test and (args.native_only or args.case == "long2"):
        parser.error("host test supports compact inputs and cannot measure native")
    if args.host_test:
        args.writer = "fixture"
        args.backend = "host-functional"
    return args


def main():
    args = parse()
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    info = dict(
        schema=1,
        cann_runtime=os.environ.get("MEGA_CANN_VERSION", "unknown"),
        runner_stack=os.environ.get("MEGA_STACK_ID", "unknown"),
        git=rev.stdout.strip() or "unknown",
        python=platform.python_version(),
        torch=str(torch.__version__),
        versions=versions(),
        config={k: v for k, v in vars(args).items() if k != "output"},
        passed=False,
        cases=[],
        phase="setup",
    )

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)

    save()
    try:
        torch.set_num_threads(2)
        ops = None
        device = "cpu"
        if not args.native_only:
            file = ROOT / "build" / ("host.so" if args.host_test else "mega.so")
            info["library_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        if not args.host_test:
            if os.environ.get("TASK_QUEUE_ENABLE") != "0":
                raise RuntimeError("use scripts/qsmla.sh to order direct launches with PyTorch")
            import torch_npu

            torch.npu.set_device(args.device)
            torch.npu.config.allow_internal_format = False
            device = f"npu:{args.device}"
            props = torch.npu.get_device_properties(args.device)
            info.update(
                device_name=torch.npu.get_device_name(args.device),
                torch_npu=str(torch_npu.__version__),
                cubes=getattr(props, "cube_core_num", None),
                vectors=getattr(props, "vector_core_num", None),
            )
            if "950DT" not in info["device_name"].upper():
                raise RuntimeError("run on Ascend 950DT")
            if not args.native_only and (not info["cubes"] or not info["vectors"]):
                raise RuntimeError("cannot determine 1C2V residency limit")
            if args.writer == "vllm":
                importlib.import_module("vllm_ascend.vllm_ascend_C")
            importlib.import_module("cann_ops_transformer")
            ops = (
                importlib.import_module("vllm_ascend.ops.packaged_attention")
                if args.backend == "vllm"
                else torch.ops.cann_ops_transformer
            )
            info["schemas"] = {
                op: str(getattr(torch.ops.cann_ops_transformer, op).default._schema)
                for op in ("mixed_quant_sparse_flash_mla", "mixed_quant_sparse_flash_mla_metadata")
            }
            info["dispatcher_file"] = getattr(ops, "__file__", None) if args.backend == "vllm" else None
            if info["dispatcher_file"]:
                info["dispatcher_sha256"] = hashlib.sha256(
                    Path(info["dispatcher_file"]).read_bytes()
                ).hexdigest()
            info["modes"] = dict(metadata=1, compute=4, rope_head_dim=64)
        info["phase"] = "running"
        with (
            torch.inference_mode(),
            nullcontext() if args.host_test else torch.npu.stream(torch.npu.Stream()),
        ):
            for name in ["r4", "full"] if args.case == "both" else [args.case]:
                result = {}
                info["cases"].append(result)
                run_case(name, args, device, ops, result, save)
                save()
        info.update(passed=True, phase="complete")
        print("PASS", path, flush=True)
    except Exception as e:
        info.update(error_type=type(e).__name__, error=str(e)[:800])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
