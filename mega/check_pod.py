"""Opt-in single-node EP8 differential on an isolated 950DT allocation.

Run via torchrun, never from a one-device RSI worker. This diagnostic uses
the public POD package to allocate and initialize a symmetric HCCL root.
"""

import ctypes as ct
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch

from .pod import expert_inputs, native_weights


def route(rank, case):
    # Six distinct choices per row. In case 1 rank 0 has no local input but
    # must serve 448 rows per hot expert, crossing the 256-row tile boundary.
    if case == 1:
        return torch.arange(6).repeat(64 if rank else 0, 1)
    return (torch.arange(384).reshape(64, 6) + 17 * rank + case * 7) % 384


def expected_counts(rank, case):
    assignments = torch.cat([route(r, case) for r in range(8)]).flatten()
    return torch.bincount(assignments, minlength=384).reshape(8, 48)[rank].int()


def weights(rank, device):
    # Generate one original matrix at a time, then replicate routed data on
    # device. Vary UE8M0 per expert and vary matrix data per rank.
    gen = torch.Generator().manual_seed(151 + rank)

    def raw(n, k, shared):
        if shared:
            data = torch.randn(n, k, generator=gen).to(torch.float8_e4m3fn)
        else:
            data = torch.randint(-128, 128, (1, n, k // 2), dtype=torch.int8, generator=gen)
        sf = torch.full((*data.shape[:-1], k // 32), 121 if shared else 119, dtype=torch.uint8)
        return data, sf.view(torch.int16)

    result = []
    for shared in (False, True):
        pair = native_weights(raw(4608, 5120, shared), raw(5120, 2304, shared), shared=shared)
        for w, sf in pair:
            data = w.view(torch.int8).to(device)
            if not shared:
                data = data.expand(48, -1, -1, -1).contiguous()
                sf = (
                    sf.view(torch.uint8) + torch.arange(48, dtype=torch.uint8)[:, None, None, None] % 3
                ).view(torch.int16)
            result.append((data.view(w.dtype), sf.to(device)))
    return result


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.mega_pod_layout.argtypes = [ct.POINTER(ct.c_uint64), ct.c_uint]
    lib.mega_pod_ep8.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_uint, ct.c_uint, ct.c_void_p]
    return lib


def offsets(buf, rank, lib):
    base = buf.buffer.data_ptr()
    peers = list(buf.handle.buffer_ptrs)
    if len(peers) != 8 or peers[rank] != base or len(set(peers)) != 8 or not all(peers):
        raise ValueError("invalid POD peer table")
    views = [
        buf.x,
        buf.x_sf,
        buf.x_A4,
        buf.x_A4_sf,
        buf.topk_idx,
        buf.topk_weights,
        buf.l1_acts,
        buf.l2_acts,
        buf.shared_l2_acts,
    ]
    values = [buf.buffer.nbytes] + [v.data_ptr() - base for v in views]
    rc = lib.mega_pod_layout((ct.c_uint64 * len(values))(*values), len(values))
    if rc or not all(v.is_contiguous() for v in views):
        raise ValueError(f"unexpected registered workspace layout, field={rc}")
    return torch.tensor([ptr - base for ptr in peers], dtype=torch.int64, device=buf.buffer.device)


def validate_sources():
    from rsi import remote, upstream

    dist = importlib.metadata.distribution("deep-gemm-pod")
    paths = {
        k.removeprefix("pod/deep_gemm/"): v
        for k, v in upstream.HASHES.items()
        if k.startswith("pod/deep_gemm/")
    }
    result = remote.pod_comparison(dist, {"pins": upstream.PINS, "pod_headers": paths})
    if not result["total"] or result["differences"]:
        raise RuntimeError(
            f"unknown POD ABI, use the pinned public build in an isolated environment: {result}"
        )
    return dist, result


def run():
    import torch.distributed as dist

    if (
        os.getenv("TASK_QUEUE_ENABLE") != "0"
        or os.getenv("LOCAL_WORLD_SIZE") != "8"
        or os.getenv("WORLD_SIZE") != "8"
    ):
        raise RuntimeError("requires TASK_QUEUE_ENABLE=0 and torchrun on one reserved EP8 node")
    package, sources = validate_sources()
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
    path = Path("build/pod_ep8.so")
    lib = library(path)
    binary = hashlib.sha256(path.read_bytes()).hexdigest()
    dist.init_process_group("hccl")
    if dist.get_rank() != rank:
        raise RuntimeError("requires global rank equal to local rank")
    buf = pod.SymmBuffer(
        dist.group.WORLD, 384, 64, 6, 5120, 2304, num_shared_experts=1, input_dtype=torch.int8
    )
    peer_delta = offsets(buf, rank, lib)
    w = weights(rank, device)
    stats = torch.zeros(48, dtype=torch.int32, device=device)
    y = torch.empty(64, 5120, dtype=torch.bfloat16, device=device)
    tensors = [y, stats, buf.buffer, peer_delta, *(t for pair in w for t in pair)]
    if not all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in tensors):
        raise ValueError("expected contiguous, aligned device storage")
    args = (ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))
    report = []
    for case in range(3):
        ids = route(rank, case)
        rows = len(ids)
        gen = torch.Generator().manual_seed(804 + 8 * case + rank)
        inputs = expert_inputs(torch.randn(64, 5120, generator=gen).bfloat16())
        outputs = []
        for native in (True, False):
            for name, view in buf.mhc_outputs(64, use_a4=True).items():
                view.view(torch.uint8).copy_(inputs[name].view(torch.uint8))
            buf.topk_idx.fill_(-1)
            buf.topk_weights.fill_(1 / 6)
            if rows:
                buf.topk_idx[:rows].copy_(ids)
            stats.zero_()
            y.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()
            if native:
                pod.fp8_fp4_mega_moe(
                    y[:rows],
                    w[0],
                    w[1],
                    buf,
                    w[2],
                    w[3],
                    stats,
                    activation_clamp=10.0,
                    low_latency=False,
                    y_fp4=buf.x_A4[:rows],
                )
            else:
                rc = lib.mega_pod_ep8(args, len(tensors), rank, rows, torch.npu.current_stream().npu_stream)
                if rc:
                    raise RuntimeError(f"mega_pod_ep8 launch {rc}")
            torch.npu.synchronize()
            dist.barrier()
            outputs.append((y[:rows].cpu(), stats.cpu()))
        ref, got = outputs
        expected = expected_counts(rank, case)
        if not all(torch.equal(hist, expected) for _, hist in outputs):
            raise AssertionError(f"rank {rank}, case {case}: incorrect expert counts")
        if rows and (not torch.isfinite(ref[0]).all() or not ref[0].count_nonzero()):
            raise AssertionError("degenerate or nonfinite reference")
        torch.testing.assert_close(got[0], ref[0], atol=0, rtol=0)
        report.append(dict(case=case, rows=rows, received=int(expected.sum())))
    dist.barrier()
    print(
        json.dumps(
            dict(
                scope="ep8_stage_only",
                rank=rank,
                wheel=package.version,
                sources=sources,
                binary=binary,
                exact=report,
            )
        ),
        flush=True,
    )
    buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
