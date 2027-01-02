"""Reserved EP8 only. Differential for the single-launch L2 -> L3 device candidate.

The MoE replay and v6 attention replay are external controls, never timed
as part of the fused launch. Rank inputs are synthetic, always B64.
"""

import ctypes as ct
import hashlib
import json
import os
import runpy
from pathlib import Path

import torch

from mega import check_pod
from mega.pod import expert_inputs
from mega.target40.attention import AttentionPair, AttentionV7
from mega.target40.kv import PTR
from mega.v41 import gate_top6, pack_mhc_activation, shifted_mhc

BF = torch.bfloat16
STATE = ("residual", "pre", "post", "comb")


def state(gen):
    return dict(
        residual=torch.randn(64, 4, 5120, generator=gen).bfloat16(),
        pre=torch.full((64, 4, 1), 0.25),
        post=torch.ones(64, 4, 1),
        comb=torch.eye(4).repeat(64, 1, 1),
    )


def hc_fixture(gen):
    return dict(
        fn=torch.randn(24, 20480, generator=gen) * 0.001,
        scales=torch.tensor([0.75, 0.5, 0.25]),
        bases=torch.linspace(-0.2, 0.2, 24),
        gamma=torch.ones(5120, dtype=BF),
        **state(gen),
        y=torch.empty(64, 5120, dtype=BF),
        workspace=torch.empty(53248, dtype=torch.uint8),
    )


def fixture(rank, layer):
    gen = torch.Generator().manual_seed(411 + layer)
    # Spread the six active experts across ranks. Their BF16 dot products
    # affect weights. Bias margins keep this fixture away from rank ties.
    router = torch.zeros(384, 5120, dtype=BF)
    bias = torch.zeros(384)
    for i in range(6):
        idx = (48 * (i + rank + layer) + i) % 384
        router[idx, (i + 1) * 89] = 0.03125
        bias[idx] = 3 + i
    return (
        dict(
            moe=torch.empty(64, 5120, dtype=BF),
            stats=torch.zeros(48, dtype=torch.int32),
            router=router,
            bias=bias,
            gate_tmp=torch.empty(64, 384),
        ),
        hc_fixture(gen),
        hc_fixture(gen),
    )


def check_rows(key, got, expected, limit=0.025):
    a = got.cpu().float().reshape(64, -1)
    b = expected.cpu().float().reshape(64, -1)
    rel = (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1.0e-8)
    if not torch.isfinite(rel).all() or rel.max() > limit:
        raise AssertionError(f"{key} max relative L2 {float(rel.max())}")
    return float(rel.max())


def hc_ref(x, src, h, layout):
    return shifted_mhc(
        x=x,
        residual=src["residual"],
        shifted_prev_mix=src["pre"],
        post_mix=src["post"],
        comb_res_mix=src["comb"],
        fn=h["fn"],
        mix_scales=h["scales"],
        mix_bases=h["bases"],
        rmsnorm_weight=h["gamma"],
        hc_mult=4,
        hc_norm_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_post_scale=2.0,
        sinkhorn_eps=1e-6,
        num_sinkhorn_iters=20,
        rmsnorm_eps=1e-6,
        rmsnorm_scale=1.0,
        sf_layout=layout,
    )


def check_hc(x, src, h, layout):
    ref = hc_ref(x.cpu(), src, {k: h[k].cpu() for k in ("fn", "scales", "bases", "gamma")}, layout)
    new = dict(
        zip(STATE, ("new_residual", "new_prev_mix", "new_post_mix", "new_comb_res_mix"), strict=True)
    )
    for k, out in {**new, "y": "y_bf16"}.items():
        check_rows(k, h[k], ref[out])
    # Isolate each edge of the chain to localize the first drift.
    return {k: h[k].cpu() for k in STATE}


def routes(y, e):
    logits = y.float() @ e["router"].cpu().float().T
    return gate_top6(
        logits, e["bias"].cpu(), torch.arange(384)[:, None], torch.ones(384, dtype=torch.int64)
    )[0]


def check_bits(key, actual, expected):
    if not torch.equal(actual.view(torch.uint8).cpu(), expected.contiguous().view(torch.uint8)):
        raise AssertionError("incorrect data or SF layout " + key)


def run():
    import torch.distributed as dist

    if (os.getenv("WORLD_SIZE"), os.getenv("LOCAL_WORLD_SIZE"), os.getenv("TASK_QUEUE_ENABLE")) != (
        "8",
        "8",
        "0",
    ):
        raise RuntimeError("requires one reserved EP8 group and TASK_QUEUE_ENABLE=0")
    package, _ = check_pod.validate_sources()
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
    dist.init_process_group("hccl")
    if dist.get_rank() != rank:
        raise RuntimeError("rank must equal local rank")
    lib = check_pod.library(Path("build/pod_ep8.so"))
    binary = Path("build/chain_ep8.so")
    pair = AttentionV7(reserve_scores=True, device=device, library=binary)
    pair.lib.mega_chain_validate.argtypes = [PTR, ct.c_uint, ct.c_uint]
    pair.lib.mega_chain_ep8.argtypes = [
        *pair.lib.mega_attention_v7.argtypes[:-1],
        PTR,
        ct.c_uint,
        ct.c_uint,
        ct.c_void_p,
    ]
    w = check_pod.weights(rank, device)

    def transfer(d):
        return {k: v.to(device) for k, v in d.items()}

    init = transfer(state(torch.Generator().manual_seed(42 + rank)))
    tensors = list(init.values())
    data = []
    for layer in range(2):
        buf = pod.SymmBuffer(
            dist.group.WORLD, 384, 64, 6, 5120, 2304, num_shared_experts=1, input_dtype=torch.int8
        )
        delta = check_pod.offsets(buf, rank, lib)
        e, h, p = map(transfer, fixture(rank, layer))
        data.append((buf, e, h, p))
        tensors.extend(
            [buf.buffer, delta, *(x for weight in w for x in weight), *e.values(), *h.values(), *p.values()]
        )
    final = torch.empty_like(pair.z["x"][1])
    sf = torch.empty_like(pair.z["xs"][1])
    tensors.extend([final, sf])
    args = (ct.c_uint64 * len(tensors))(*(t.data_ptr() for t in tensors))
    if not all(t.device == device and t.is_contiguous() for t in tensors) or pair.lib.mega_chain_validate(
        args, len(tensors), rank
    ):
        raise RuntimeError("chain ABI rejected on rank " + str(rank))
    driver = runpy.run_path("tests/target40/l2_l3_attn.py")
    report = []
    base = None
    for name, extra, expected in driver["trials"](pair, 804 + rank, prepare_only=True):
        # Bad injected L3 input must never reach QKV.
        pair.z["x"][1].fill_(127)
        pair.z["xs"][1].zero_()
        for _buf, e, h, p in data:
            e["stats"].zero_()
            e["moe"].fill_(float("nan"))
            for group in (h, p):
                for key in (*STATE, "y"):
                    group[key].fill_(float("nan"))
        torch.npu.synchronize()
        dist.barrier()
        rc = pair.lib.mega_chain_ep8(
            pair.host,
            len(pair.host),
            pair.mirror.data_ptr(),
            *pair.args,
            pair.zt,
            len(pair.zt),
            pair.partial.data_ptr(),
            pair.partial.nbytes,
            args,
            len(args),
            rank,
            torch.npu.current_stream().npu_stream,
        )
        if rc:
            raise RuntimeError(f"chain launch failed {rc}")
        torch.npu.synchronize()
        dist.barrier()
        wo = pair.z["out"].cpu()
        for key in ("mapped", "used", "index", "long", "ring"):
            check_bits(key, pair.data[key], extra[key])
        check_bits("topk", pair.data["topk2"], expected["topk2"])
        check_rows("wo2", wo[0], expected["attn2"])
        if not torch.isnan(pair.data["logits"].cpu()).all():
            raise AssertionError("full scores written")
        src = {k: t.cpu() for k, t in init.items()}
        for layer, (buf, e, h, p) in enumerate(data):
            src = check_hc(wo[layer], src, h, "row")
            y = h["y"].cpu()
            inputs = expert_inputs(y)
            for k, view in buf.mhc_outputs(64, use_a4=True).items():
                check_bits(k, view, inputs[k])
            ref = routes(y, e)
            check_bits("gate IDs", buf.topk_idx, ref["topk_idx"])
            check_rows("gate weights", buf.topk_weights, ref["topk_weights"], 0.002)
            out = torch.empty_like(e["moe"])
            stats = torch.zeros_like(e["stats"])
            dist.barrier()
            pod.fp8_fp4_mega_moe(
                out,
                w[0],
                w[1],
                buf,
                w[2],
                w[3],
                stats,
                activation_clamp=10.0,
                low_latency=False,
                y_fp4=buf.x_A4,
            )
            torch.npu.synchronize()
            torch.testing.assert_close(e["moe"].cpu(), out.cpu(), atol=0, rtol=0)
            check_bits("expert counts", e["stats"], stats.cpu())
            if not out.cpu().count_nonzero():
                raise AssertionError("degenerate MoE")
            src = check_hc(out, src, p, "col")
            x, scale = pack_mhc_activation(p["y"].cpu(), "col")
            check_bits("column FP8", final if layer else pair.z["x"][1], x)
            check_bits("column SF", sf if layer else pair.z["xs"][1], scale.T)
        # Re-enter the diagnostic attention path with the actual produced L3
        # input. The fixture writes the same ring slot on this duplicate pass.
        ctrl = AttentionPair.launch(pair)
        torch.npu.synchronize()
        for layer in range(2):
            check_bits("attention replay", ctrl[f"attn{layer + 2}"], wo[layer])
        # A perturbation to only L2 must flow through the L3 activation
        # and both output boundaries. A repeated input must be reproducible.
        outputs = (pair.z["x"][1].cpu(), wo[1], src["residual"])
        if name == "base":
            base = outputs
        if name in ("changed_l2", "restore"):
            if any(torch.equal(x, y) != (name == "restore") for x, y in zip(base, outputs, strict=True)):
                raise AssertionError(f"broken L2 -> L3 dependency in {name}")
        report.append(name)
    dist.barrier()
    print(
        json.dumps(
            dict(
                rank=rank,
                synthetic=True,
                cases=report,
                binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
            )
        ),
        flush=True,
    )
    for buf, *_ in data:
        buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
