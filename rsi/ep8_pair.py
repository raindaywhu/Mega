"""One manual native vs extracted comparison on the existing EP8 allocation."""

import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

from mega import check_pod
from rsi import ep8_reference as ref


def check_roots(roots):
    # The locked public property exposes expert_recv_stats, never the semaphore words.
    spans = []
    for buf in roots:
        mirror = buf.expert_recv_count
        if (
            mirror.dtype != torch.int32
            or mirror.shape != (8, 48)
            or not mirror.is_contiguous()
            or mirror.device != buf.buffer.device
            or mirror.data_ptr() - buf.buffer.data_ptr() != 41216
            or buf.buffer.nbytes != 299892736
            or len(buf.handle.buffer_ptrs) != 8
        ):
            raise ValueError("unexpected POD receive mirror or layout")
        for p in buf.handle.buffer_ptrs:
            if type(p) is not int or p <= 0 or p % 32 or p + buf.buffer.nbytes > 1 << 64:
                raise ValueError("bad POD peer mapping")
            spans.append((p, p + buf.buffer.nbytes))
    spans.sort()
    if len(spans) != 16 or any(a[1] > b[0] for a, b in zip(spans[:-1], spans[1:], strict=True)):
        raise ValueError("need two independent POD roots")


def arguments(root, delta, w, y, stats):
    tensors = [y, stats, root.buffer, delta, *(t for pair in w for t in pair)]
    if len(tensors) != 12 or not all(
        t.device == y.device and t.is_contiguous() and t.data_ptr() and t.data_ptr() % 32 == 0
        for t in tensors
    ):
        raise ValueError("invalid stage ABI")
    return (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))


def run(path, digest):
    import torch.distributed as dist

    if tuple(os.getenv(k) for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "TASK_QUEUE_ENABLE")) != (
        "8",
        "8",
        "0",
    ):
        raise RuntimeError("requires one reserved EP8 group")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError("POD binary mismatch")
    package, sources = check_pod.validate_sources()
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    import deep_gemm_pod.mega.inference as pod

    if (
        Path(pod.__file__).resolve()
        != Path(package.locate_file("deep_gemm_pod/mega/inference.py")).resolve()
    ):
        raise RuntimeError("POD import shadowed")
    lib = check_pod.library(path)
    dist.init_process_group("hccl")
    if dist.get_rank() != rank or dist.get_world_size() != 8:
        raise RuntimeError("unexpected EP8 rank assignment")

    def report(where, **fields):
        if rank == 0:
            print(
                json.dumps(dict(scope="synthetic_l0_pod_only", step=where, **fields), sort_keys=True),
                flush=True,
            )

    report("setup", pod=sources["commit"][:12], matched=sources["matched"], binary=digest[:12])
    pair(pod, lib, dist, device, rank, report)
    dist.destroy_process_group()
    report("pair_exact")


def pair(pod, lib, dist, device, rank, report):
    def vote(side, flags):
        tally = torch.tensor([int(ok) for ok in flags.values()], device=device, dtype=torch.int32)
        dist.all_reduce(tally, op=dist.ReduceOp.SUM)
        passed = dict(zip(flags, tally.cpu().tolist(), strict=True))
        report(side + "_checked", ranks_passing=passed)
        return all(n == 8 for n in passed.values())

    inputs, gate = ref.inputs(rank)
    roots = [
        pod.SymmBuffer(
            dist.group.WORLD, 384, 64, 6, 5120, 2304, num_shared_experts=1, input_dtype=torch.int8
        )
        for _ in range(2)
    ]
    # Do not let an ordinary local layout rejection send other ranks into MoE.
    try:
        check_roots(roots)
        deltas = [check_pod.offsets(b, rank, lib) for b in roots]
        ok = True
    except ValueError:
        ok = False
    if not vote("layout", dict(layout=ok)):
        raise RuntimeError("EP8 layout rejected")
    w = check_pod.weights(rank, device)
    y = torch.empty(64, 5120, dtype=torch.bfloat16, device=device)
    stats = torch.zeros(48, dtype=torch.int32, device=device)

    try:
        args = arguments(roots[1], deltas[1], w, y, stats)
        ok = True
    except ValueError:
        ok = False
    if not vote("abi", dict(abi=ok)):
        raise RuntimeError("EP8 stage arguments rejected")

    def launch(side):
        idx = 0 if side == "native" else 1
        b = roots[idx]
        for name, view in b.mhc_outputs(64, use_a4=True).items():
            view.view(torch.uint8).copy_(inputs[name].view(torch.uint8))
        b.topk_idx.copy_(gate["topk_idx"])
        b.topk_weights.copy_(gate["topk_weights"])
        # Poison only the reporting mirror, so unwritten zeros cannot pass.
        b.expert_recv_count.fill_(-1)
        stats.zero_()
        y.fill_(float("nan"))
        torch.npu.synchronize()
        dist.barrier()
        report(side + "_enter")
        if side == "native":
            pod.fp8_fp4_mega_moe(
                y, w[0], w[1], b, w[2], w[3], stats, activation_clamp=10.0, low_latency=False, y_fp4=b.x_A4
            )
        else:
            if lib.mega_pod_ep8(args, len(args), rank, 64, torch.npu.current_stream().npu_stream):
                raise RuntimeError("standalone POD launch rejected")
        torch.npu.synchronize()
        dist.barrier()
        return y.cpu(), b.expert_recv_count.cpu(), stats.cpu()

    ref.compare(rank, launch, vote)
    dist.barrier()
    for b in reversed(roots):
        b.destroy()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
