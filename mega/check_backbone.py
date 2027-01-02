"""Reserved EP8 only. Exercise the full mixed kernel, with explicitly synthetic inputs."""

import ctypes as ct
import hashlib
import json
import os
import runpy
from pathlib import Path

import torch

from mega import check_chain, check_pod
from mega.target40.backbone import (
    ATT,
    BANKS,
    BF,
    C2,
    ENGRAM,
    HC,
    I32,
    INDEXED,
    POD,
    Backbone40,
    cached_rows,
)


def fetch(ids):
    codes = (ids[:, None] * 11 + torch.arange(256) * 7) % 31 - 15
    return ids, codes.to(torch.int8), torch.full((ids.numel(), 8), 1.0 / 128)


def fetch_mx(ids):
    _, codes, _ = fetch(ids)
    return (
        ids,
        codes.to(torch.float8_e4m3fn),
        torch.full((ids.numel(), 8), 120, dtype=torch.uint8).view(torch.int16),
    )


def fixture(model, roots, pod, *, populate=True):
    """Weights tied only for the structural test. CPU ABI replay need not touch large matrices."""
    d = model.device
    rank = model.rank
    z = model.base.z
    if populate:
        runpy.run_path("tests/target40/l2_l3_attn.py")["init"](model.base, 804 + rank)
    gen = torch.Generator().manual_seed(123 + rank)
    proj = torch.empty(25600, 6144, dtype=BF, device=d)
    if populate:
        host = torch.zeros_like(proj, device="cpu")
        row = torch.arange(25600)
        host[row, (row * 17 + 3) % 6144] = 1
        proj.copy_(host)
    mx = torch.empty(25600, 6144, dtype=torch.uint8, device=d)
    if populate:
        mx.copy_(host.to(torch.float8_e4m3fn).view(torch.uint8))
    norm = torch.ones(512, dtype=BF, device=d)
    knorm = torch.ones(128, dtype=BF, device=d)
    wk = torch.eye(128, 512, dtype=BF).to(d)
    layers = []
    for layer in range(40):
        e, h, p = check_chain.fixture(rank, layer)

        def weights(src):
            return {k: src[k].to(d) for k in HC}

        w = dict(
            ffn=weights(h), attention=weights(p), router=e["router"].to(d), bias=e["bias"].to(d), pod=pod
        )
        idx = int(layer not in INDEXED)
        for k in ATT:
            if k == "wb":
                w[k] = z[k][36864:] if idx else z[k][:36864]
            elif k == "wb_sf":
                w[k] = (z[k][36864 * 20 :] if idx else z[k][: 36864 * 20]).view(20, -1)
            else:
                w[k] = z[k][idx]
        if layer in BANKS:
            w.update(norm=norm, knorm=knorm, wk=wk)
        if layer in INDEXED:
            w["project"] = z["c2_weight"] if layer in C2 else z["c2_weight"][1024:]
            if layer == 20:
                w["project"] = torch.cat((z["c2_weight"][:512], z["c2_weight"][1024:]))
        if layer in ENGRAM:
            w["engram"] = dict(
                factors=torch.tensor([11 + layer * 2, 13, 17, 19]),
                moduli=torch.full((24,), 1009, dtype=I32),
                origins=torch.arange(24, dtype=I32) * 1009,
                fetch=fetch,
                projection=proj,
                qk=torch.ones(4, 5120, device=d),
            )
        if layer == 14:
            w["engram"].update(
                fetch=fetch_mx,
                projection=mx.view(torch.float8_e4m3fn),
                projection_sf=torch.full((96, 25600), 0x7F7F, dtype=torch.int16, device=d),
            )
        layers.append(w)
    # Both append parities, a partial C1 page, row-specific physical maps.
    pos = model.pages * 64 - 1 - torch.arange(64, dtype=I32) % 13
    pages = {s: torch.randperm(64 * model.pages, dtype=I32, generator=gen).reshape(64, -1) for s in BANKS}
    return dict(
        embedding=torch.randn(64, 5120, generator=gen).bfloat16().to(d),
        token=torch.randint(1000, (64,), dtype=I32, generator=gen),
        history=torch.randint(1000, (64, 3), dtype=I32, generator=gen),
        mask=torch.zeros(64, dtype=I32),
        position=pos,
        pages=pages,
        rope={s: z["rotation"] for s in BANKS},
        rotation=[z["rotation"]] * 40,
        layers=layers,
        roots=roots,
        final_weight=torch.ones(5120, dtype=BF, device=d),
    )


def replay_host(library):
    from types import SimpleNamespace

    d = torch.device("cpu")
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(BF)
        model = Backbone40(pages=9, device=d, rank=3, library=library)
        assert all(t.dtype == torch.float32 for t in (model.gate_tmp, *model.init[1:4]))
    finally:
        torch.set_default_dtype(prev_dtype)
    # Descriptor-only stage spies never access the POD buffer or packed weights.
    roots = [(SimpleNamespace(buffer=torch.empty(32)), torch.zeros(8, dtype=torch.int64)) for _ in range(2)]
    pod = [torch.empty(shape, dtype=dt) for dt, *shape in POD]
    kw = fixture(model, roots, pod, populate=False)
    kw["position"] = torch.arange(64, dtype=I32) + 480
    model.prepare(**kw)
    assert model.rows.shape == (40, 126)
    assert torch.equal(model.mirror[:, :54], model.rows[:, :54])
    assert model.warm["mapped"].max() == -1 and model.warm["used"].max() == 0
    for s, t in model.banks.items():
        assert torch.equal(t["length"], (kw["position"] + 1) // (2 if s in C2 else 1))
    # Independent of bank(): verify both the launch rows and the device
    # mirror. Comparing bank lengths alone missed a previous all-L20 alias.
    for layer, source in enumerate([2] * 8 + [8] * 6 + [14] * 6 + [20] * 20):
        for key, tensor in model.banks[source].items():
            col = list(model.t).index(key)
            assert model.rows[layer, col] == tensor.data_ptr(), (layer, key)
            assert model.mirror[layer, col] == tensor.data_ptr(), (layer, key)
        assert model.rows[layer, 18] == model.swa[layer].data_ptr()
    lib = model.lib
    ptr, num = ct.c_void_p, ct.c_uint
    lib.replay40.argtypes = [ptr, num, num, ptr, num, ptr]
    lib.replay40.restype = None
    lib.replay40(
        model.rows.data_ptr(),
        126,
        3,
        model.records.data_ptr(),
        model.records.nbytes,
        model.base.partial.data_ptr(),
    )
    # Exercise the separate golden pointer mapping with the *same* ABI.
    trace = Backbone40(pages=9, device=d, rank=3, library=library, capture=True)
    trace.prepare(**kw)
    assert trace.rows[2:, 20].unique().numel() == 8
    assert trace.rows[:, 21].unique().numel() == 9
    for offset in (54 + 26, 54 + 30 + 10, 54 + 30 + 19):
        assert trace.rows[:, offset].unique().numel() == 40
    lib.replay40(
        trace.rows.data_ptr(),
        128,
        3,
        trace.records.data_ptr(),
        trace.records.nbytes,
        trace.base.partial.data_ptr(),
    )

    # Exercise fixed-cohort admission without pretending to execute POD.
    # Supply the exact completion state that the device would have to write.
    def host_completion(error):
        model.ready = False
        model._pending = True
        model.ext["history"].copy_(model._next_history)
        model.ext["error"].fill_(error)
        model.finish()

    def must_reject(action):
        try:
            action()
        except RuntimeError:
            return
        raise AssertionError("invalid step accepted")

    new = dict(
        embedding=-kw["embedding"],
        token=kw["token"] + 5,
        mask=kw["mask"],
        rotation=[torch.full((64, 64), float(i)) for i in range(40)],
        rope=kw["rope"],
    )
    before = model.records.clone()
    mirror = model.mirror.clone()
    must_reject(lambda: model.advance(**new))
    host_completion(0)
    model.advance(**new)
    assert model.ready and torch.equal(model.records, before) and torch.equal(model.mirror, mirror)
    assert torch.equal(model.rotations, torch.stack(new["rotation"]))
    for config, dst in model._tables.values():
        check = cached_rows(new["token"], model.ext["history"], new["mask"], config, d)
        assert torch.equal(check["tags"], dst["tags"][:4096])
        live = check["tags"] != -1
        offsets = dst["tags"][4096:][live].long()
        assert len(offsets) == dst["packed_mx"][2]
        for k in ("codes", "scales"):
            assert torch.equal(check[k][live], dst[k][offsets])
    for src, t in model.banks.items():
        assert torch.equal(t["length"], (kw["position"] + 2) // (2 if src in C2 else 1))
    must_reject(lambda: host_completion(9))
    must_reject(lambda: model.advance(**new))
    for col, diff, rc in [(0, 1, -2), (54 + 27, 32, -3), (16, 32, -4), (18, 0, -5), (22, 32, -6)]:
        bad = model.rows.clone()
        if diff:
            bad[39, col] += diff
        else:
            bad[39, col] = bad[38, col]
        assert (
            lib.mega_pack40(bad.data_ptr(), 126, 3, 9, 1024, model.records.data_ptr(), model.records.nbytes)
            == rc
        )
    try:
        model.prepare(**{**kw, "roots": roots[:1] * 2})
    except ValueError:
        assert not model.ready
    else:
        raise AssertionError("aliased roots accepted")


def check_last(model):
    h, pre, post, comb = (x.cpu().float() for x in model.ffn[:4])
    x = model.moe.cpu().float()
    mixed = (comb.transpose(-1, -2) @ h + post[:, :, None] * x[:, None, :]).bfloat16()
    raw = (pre[:, :, None] * mixed.float()).sum(1).bfloat16().float()
    ref = (
        raw
        * torch.rsqrt(raw.square().mean(1, keepdim=True) + 1e-6)
        * model.ext["final_weight"].cpu().float()
    ).bfloat16()
    check_chain.check_rows("L39 HC post", model.ext["material"], mixed, 0.01)
    return check_chain.check_rows("final norm", model.ext["result"], ref, 0.01)


def run(mode, folder):
    import torch.distributed as dist

    if tuple(os.getenv(k) for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "TASK_QUEUE_ENABLE")) != (
        "8",
        "8",
        "0",
    ):
        raise RuntimeError("requires one reserved EP8 group and TASK_QUEUE_ENABLE=0")
    package, _ = check_pod.validate_sources()
    import deep_gemm_pod.mega.inference as pod
    import torch_npu  # noqa: F401

    if (
        Path(pod.__file__).resolve()
        != Path(package.locate_file("deep_gemm_pod/mega/inference.py")).resolve()
    ):
        raise RuntimeError("POD import shadowed")
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    d = torch.device(f"npu:{rank}")
    dist.init_process_group("hccl")
    if dist.get_rank() != rank:
        raise RuntimeError("rank mismatch")
    lib = check_pod.library(Path("build/pod_ep8.so"))
    binary = Path("build/backbone40.so")
    from mega.target40 import golden

    data = golden.case(os.environ["MEGA_CASE_DIR"], rank) if mode == "golden" else None
    pages = data["pages"] if data else int(os.getenv("MEGA_PAGES", "10"))
    policy = os.getenv("MEGA_SPARSE", "paired")
    if policy not in ("paired", "serial"):
        raise ValueError("MEGA_SPARSE must be paired or serial")
    window = os.getenv("MEGA_V9_WINDOW", "1")
    if window not in ("0", "1"):
        raise ValueError("MEGA_V9_WINDOW must be 0 or 1")
    model = Backbone40(
        window=window == "1",
        pages=pages,
        device=d,
        rank=rank,
        library=binary,
        capture=data is not None,
        paired=policy == "paired",
    )
    from rsi.tpot41 import check_policy, loaded_revision

    target_revision = loaded_revision(model.lib, os.getenv("MEGA_TPOT41_B64", "0"))
    policy12 = model.lib.mega_v12_policy()
    pipeline = dict(wo=policy12 // 100, qa=policy12 // 10 % 10, lead=policy12 % 10)
    for k, v in pipeline.items():
        key = "MEGA_V12_" + k.upper()
        if key in os.environ and os.environ[key] != str(v):
            raise ValueError(f"{key} does not match compiled v12 policy")
    policy11 = model.lib.mega_v11_policy()
    inner = dict(hc=policy11 // 100, qkv=policy11 // 10 % 10, wv=policy11 % 10)
    for k, v in inner.items():
        key = "MEGA_V11_" + k.upper()
        if key in os.environ and os.environ[key] != str(v):
            raise ValueError(f"{key} does not match compiled v11 policy")
    binary_tiles = model.lib.mega_v10_policy()
    tiles = dict(q=binary_tiles // 1000, w=binary_tiles // 10 % 100, hc=binary_tiles % 10)
    for k, v in tiles.items():
        key = "MEGA_V10_" + k.upper()
        if key in os.environ and os.environ[key] != str(v):
            raise ValueError(f"{key} does not match compiled v10 policy")
    samples = int(os.getenv("MEGA_V10_SAMPLES", "0"))
    if not 0 <= samples <= 99 or (samples and data is not None):
        raise ValueError("timing requires uncaptured synthetic EP8")
    measured = []
    compiled = model.lib.mega_v9_policy()
    schedule = dict(
        sync=compiled // 100, peaks=compiled // 10 % 10, ahead=compiled % 10, window=int(window)
    )
    if target_revision:
        check_policy(schedule, tiles, inner, pipeline)
    for k, v in schedule.items():
        key = "MEGA_V9_" + k.upper()
        if key in os.environ and os.environ[key] != str(v):
            raise ValueError(f"{key} does not match binary or admission policy")
    roots = []
    nroots = int(os.getenv("MEGA_ROOTS", "2"))
    if nroots not in (2, 40):
        raise ValueError("use 2 or 40 symmetric roots")
    for _ in range(nroots):
        buf = pod.SymmBuffer(
            dist.group.WORLD, 384, 64, 6, 5120, 2304, num_shared_experts=1, input_dtype=torch.int8
        )
        roots.append((buf, check_pod.offsets(buf, rank, lib)))
    provenance = {}
    if data is not None:
        provenance = {k: data[k] for k in ("checkpoint", "reference", "case_id")}
        golden.prepare(model, data, roots)
        torch.npu.synchronize()
        dist.barrier()
        model.launch()
        torch.npu.synchronize()
        dist.barrier()
        model.finish()
        report = [golden.compare(model, data)]
    else:
        kw = fixture(model, roots, [x for w in check_pod.weights(rank, d) for x in w])
        original = kw["layers"][0]["attention"]["gamma"]
        report = []
        kw["position"].sub_(1)
        next_step = dict(
            embedding=-kw["embedding"],
            token=kw["token"] + 1,
            mask=kw["mask"],
            rotation=kw["rotation"],
            rope=kw["rope"],
        )
        for name in ("base", "repack", "changed_l0", "restore", "advance"):
            if name == "advance":
                model.advance(**next_step)
            elif name == "repack":
                history = torch.cat([kw["token"][:, None], kw["history"][:, :2]], 1)
                model.prepare(**{**kw, **next_step, "position": kw["position"] + 1, "history": history})
            else:
                for t in model.banks.values():
                    for k in ("long", "index", "ring"):
                        if k in t:
                            t[k].zero_()
                for x in model.swa:
                    x.zero_()
                kw["layers"][0]["attention"]["gamma"] = -original if name == "changed_l0" else original
                model.prepare(**kw)
            torch.npu.synchronize()
            dist.barrier()
            result = model.launch()
            torch.npu.synchronize()
            dist.barrier()
            model.finish()
            stats = model.stats.cpu()
            # Fixture router margins select one local expert per i across source ranks.
            expected = torch.zeros_like(stats)
            expected[:, :6] = 64
            if not torch.equal(stats, expected):
                raise AssertionError(
                    f"wrong expert histogram on layers {torch.where((stats != expected).any(1))[0].tolist()}"
                )
            out = result.cpu()
            if (
                not torch.isfinite(out).all()
                or not (out.float().norm(dim=1) > 0).all()
                or model.ext["error"].cpu().any()
            ):
                raise AssertionError("degenerate decode or Engram miss")
            rel = check_last(model)
            if name == "base":
                base = out
            elif name == "repack":
                second = out
            elif name == "advance":
                if not torch.equal(second, out):
                    raise AssertionError("fixed-cohort advance diverged from full repack")
            elif torch.equal(base, out) != (name == "restore"):
                raise AssertionError(f"failed L0 -> L39 dependency or replay in {name}")
            report.append(
                dict(
                    case=name,
                    final_relative_l2=rel,
                    routes=stats.sum(1).tolist(),
                    output_sha256=hashlib.sha256(
                        bytes(out.view(torch.uint8).flatten().tolist())
                    ).hexdigest(),
                )
            )
        # Identical synthetic step, fresh cache/history, no trace writes.
        # Admission, tensor resets, host checks and rank barriers are untimed.
        if samples:
            start = torch.npu.Event(enable_timing=True)
            stop = torch.npu.Event(enable_timing=True)
            for i in range(samples + 2):
                for bank_data in model.banks.values():
                    for k in ("long", "index", "ring"):
                        if k in bank_data:
                            bank_data[k].zero_()
                for swa in model.swa:
                    swa.zero_()
                model.prepare(**kw)
                torch.npu.synchronize()
                dist.barrier()
                start.record()
                output = model.launch()
                stop.record()
                stop.synchronize()
                us = start.elapsed_time(stop) * 1000.0
                model.finish()
                if not torch.equal(output.cpu(), base) or not torch.equal(model.stats.cpu(), expected):
                    raise AssertionError(f"timed synthetic replay drift at {i}")
                if i >= 2:
                    measured.append(us)
    dist.barrier()
    record = json.dumps(
        dict(
            rank=rank,
            synthetic=data is None,
            sparse_policy=policy,
            tpot41_target=target_revision,
            schedule=schedule,
            tiles=tiles,
            inner=inner,
            pipeline=pipeline,
            event_us=measured,
            engram_rows={str(k): dict(hits=w.hits, fetched=w.fetched) for k, w in model.windows.items()},
            roots=nroots,
            pages=model.pages,
            cases=report,
            provenance=provenance,
            binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
        )
    )
    (folder / f"rank{rank}.json").write_text(record + "\n")
    print(record, flush=True)
    for buf, _ in roots:
        buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("ep8", "golden"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.mode, args.folder)
