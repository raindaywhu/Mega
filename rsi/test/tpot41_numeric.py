"""Numerical CPU differential for a compiled TPOT41 loop. Synthetic data only."""

import ctypes as ct
import hashlib

import torch

from mega.check_backbone import fixture
from mega.target40.backbone import BF, ENGRAM, POD, Backbone40, admission
from rsi.test.ep8_root_replay import _root
from tools import mega_hc_replay as ref


@torch.no_grad()
def replay(path, pipe, capture):
    """Run real lookup/inject/collapse VFs and CPU HC at the C++ stage boundaries."""
    model = Backbone40(
        pages=9, device=torch.device("cpu"), rank=3, library=path, window=pipe, capture=capture
    )
    pod = [torch.empty(shape, dtype=dt) for dt, *shape in POD]
    data = fixture(model, [_root(3, i) for i in range(2)], pod, populate=False)
    data["mask"][::3] = 1
    for layer in ENGRAM:
        table = data["layers"][layer]["engram"]
        # Distinguish the two projection lifetimes and all four streams.
        weight = table["projection"]
        bits = weight.view(torch.uint8) if layer == 14 else weight
        bits.zero_()
        rows = torch.arange(25600)
        bits[rows, (rows * 17 + layer) % 6144] = 0x40 if layer == 14 else 1
        _, _, ids = admission(data["token"], data["history"], data["mask"], table)
        ids, codes, scales = table["fetch"](ids)
        table.update(ids=ids, codes=codes, scales=scales)
    model.prepare(**data)
    # Resolve only known local tensors. Never use a pointer from disk or a device.
    tensors = {t.data_ptr(): t for row in model.refs for t in row if isinstance(t, torch.Tensor)}
    gen = torch.Generator().manual_seed(4103)
    expected = dict(
        wo=torch.randn(40, 64, 5120, generator=gen).bfloat16(),
        moe=torch.randn(40, 64, 5120, generator=gen).bfloat16(),
        hc_attn_input=torch.empty(40, 64, 5120, dtype=BF),
        residual=model.taps["residual"] if capture else torch.empty(40, 64, 4, 5120, dtype=BF),
        result=model.ext["result"],
    )
    ids, weights, visits, failures = [], [], [], []

    def stage(kind, layer, ptr):
        visits.append((kind, layer))
        w = data["layers"][layer]
        if kind == 2:
            table = w["engram"]
            x, proj, weight = (tensors[ptr[i]] for i in range(3))
            if ptr[3]:
                codes = x.view(torch.uint8).flatten()[: 64 * 6144].view(64, 6144)
                x = ref.mx_rows(codes.view(torch.float8_e4m3fn), tensors[ptr[3]].T)
            torch.testing.assert_close(x.float(), ref.embedding(data, table), rtol=0, atol=0)
            proj.copy_(ref.project(x.float(), weight, table.get("projection_sf")))
            return
        if kind == 3:
            tensors[ptr[0]].view(64, 5120).copy_(expected["moe"][layer])
            return
        x, h, pre, post, comb, new_h, new_pre, new_post, new_comb, y, fn = (
            tensors[ptr[i]] for i in range(11)
        )
        hc = w["attention" if kind == 0 else "ffn"]
        assert fn.data_ptr() == hc["fn"].data_ptr()
        if kind == 1:
            # Without capture the ABI retains the two-layer Wo workspace.
            # decode40 binds only layers[0] of the pair at each iteration.
            assert x.numel() == (1 if capture else 2) * 64 * 5120
            x = x.view(-1, 64, 5120)[0]
            x.copy_(expected["wo"][layer])
        state = dict(residual=h, pre=pre.unsqueeze(-1), post=post.unsqueeze(-1), comb=comb)
        nxt, result = ref.advance(x, state, hc, "col" if kind == 0 else "row")
        for dst, key in zip((new_h, new_pre, new_post, new_comb), ref.check_chain.STATE, strict=True):
            dst.copy_(nxt[key].reshape_as(dst))
        y.copy_(result)
        if kind == 0:
            expected["hc_attn_input"][layer].copy_(y)
        else:
            if not capture:
                expected["residual"][layer].copy_(new_h)
            gate = ref.check_chain.routes(y, w)
            ids.append(gate["topk_idx"])
            weights.append(gate["topk_weights"])

    # ctypes cannot propagate exceptions across the C ABI. Preserve the first one.
    hook = ct.CFUNCTYPE(None, ct.c_uint, ct.c_uint, ct.POINTER(ct.c_size_t))

    @hook
    def callback(*args):
        if not failures:
            try:
                stage(*args)
            except Exception as exc:
                failures.append(exc)

    lib = model.lib
    p, n = ct.c_void_p, ct.c_uint
    lib.set_numeric.argtypes = [p]
    lib.set_numeric.restype = None
    lib.replay40.argtypes = [p, n, n, p, n, p]
    lib.replay40.restype = None
    lib.set_numeric(callback)
    try:
        lib.replay40(
            model.rows.data_ptr(),
            model.rows.shape[1],
            3,
            model.records.data_ptr(),
            model.records.nbytes,
            model.base.partial.data_ptr(),
        )
    finally:
        lib.set_numeric(None)
    if failures:
        raise failures[0]
    order = []
    for layer in range(40):
        if layer == 1 and pipe:
            order += [(2, 14), (2, 1)]
        elif layer in ENGRAM and not pipe:
            order.append((2, layer))
        order += [(0, layer), (1, layer), (3, layer)]
    assert visits == order and not model.ext["error"].any()
    assert torch.equal(model.ext["history"], torch.cat([data["token"][:, None], data["history"][:, :2]], 1))
    expected.update(route_ids=torch.stack(ids), route_weights=torch.stack(weights))
    # Independent serial state transitions, without the C++ descriptors. HC and
    # Gate math are shared references. Wo and EP8 outputs are supplied observations.
    bundle = dict(inputs=data, expected=expected)
    result = ref.replay(bundle)
    assert set(result) == {"hc_attn_input", "residual", "route_weights", "result"}
    expected["moe"][0, 0].zero_()
    try:
        ref.replay(bundle)
    except ref.Drift as exc:
        assert exc.args == (1, "hc_attn_input")
    else:
        raise AssertionError("corrupt L0 handoff escaped numerical replay")
    fields = ("hc_attn_input", "residual", "route_ids", "route_weights", "result")
    # Compare every BF16/FP32 bit across capture and schedule choices, not just error maxima.
    return result, {k: hashlib.sha256(expected[k].view(torch.uint8).numpy()).digest() for k in fields}
