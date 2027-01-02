"""Independent, fixed-shape oracle with exact selection matrices, signed rotations and a sink."""
# upstream-test: deepgemm/tests/experimental/test_v41_flash.py::qkv_reference
# upstream-test: deepgemm/tests/experimental/test_v41_flash.py::check_o_proj_reference

import ctypes as ct
import runpy
from pathlib import Path

import torch

from mega.quant import unpack_rows
from mega.target40.attention import AttentionPair, AttentionV7
from mega.target40.kv import B, KVPair

kv = runpy.run_path(str(Path(__file__).with_name("reference_kv.py")))


def init(pair, seed):
    z = pair.z
    gen = torch.Generator().manual_seed(seed + 7)
    x = (torch.randint(0, 2, (2, B, 5120), generator=gen) * 2 - 1).float()
    x[:, :, 0] = 1
    z["x"].copy_(x.to(torch.float8_e4m3fn).view(torch.uint8))
    for k in ("xs", "wa_sf", "wb_sf", "wv_sf", "o_sf"):
        z[k].fill_(0x7F7F)
    for k in ("qw", "kw"):
        z[k].fill_(1)
    # Each input and output matrix has a different permutation per layer.
    # Build on CPU to avoid relying on any particular NPU advanced indexing.
    columns = []
    for layer in range(2):
        a = (torch.arange(1792) * 13 + layer * 32) % 5120
        a[0] = 0
        q = (torch.arange(64) * 17 + 31 + layer) % 1280
        v = (torch.arange(1024) * 157 + 23 + layer * 11) % 4096
        o = (torch.arange(5120) * 237 + 17 + layer * 29) % 8192
        columns.append((a, q, v, o))
        for k, col in (("wa", a), ("wv", v), ("o", o)):
            m = torch.zeros_like(z[k][layer], device="cpu")
            m[..., torch.arange(len(col)), col] = 56
            z[k][layer].copy_(m)
        w = torch.zeros(64, 512, 1280, dtype=torch.uint8)
        w[:, 0, 0] = 72  # E4M3 4, Q-A norm has factor 2
        w[torch.arange(64), 448, q] = 56
        z["wb"][layer * 36864 : layer * 36864 + 32768].copy_(w.flatten(0, 1))
    iq = torch.zeros(32, 128)
    iq[torch.arange(9), torch.arange(9)] = 1
    iq[9:, 0::32] = torch.tensor([0.5, 2.0, 4.0, 8.0])
    extra = torch.zeros(4096, 1280, dtype=torch.uint8)
    extra[:, 0] = (iq.flatten() * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    z["wb"][32768:36864].copy_(extra)
    rotation = torch.zeros(B, 64)
    rotation[:, :32] = 1
    rotation[:, 0] = 0
    rotation[:, 32] = 1
    z["pos"].copy_(torch.arange(B, dtype=torch.int32))
    z["rotation"].copy_(rotation)
    sink = torch.arange(128).reshape(2, 64) % 5 * 0.25
    z["sink"].copy_(sink)
    z["c2_x"].copy_(x[0])
    c2_col = (torch.arange(1024) * 19 + 57) % 5120
    c2_col[448] = c2_col[960] = 0
    weights = torch.zeros(1056, 5120, dtype=torch.bfloat16)
    weights[torch.arange(1024), c2_col] = 1
    weights[448, 0] = 3
    weights[960, 0] = 20
    weights[1024:1033, 0] = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1, 16384]) * 64
    z["c2_weight"].copy_(weights)
    return x, columns, rotation, sink, c2_col, iq


def projected(d, setup):
    x, cols, rotation, _, _, _ = setup
    queries = []
    for layer, (a, q, _, _) in enumerate(cols):
        # +/-1 rows have RMS rounding to exactly one. QKV writer quantizes
        # after a 90 degree rotation of the first pair of RoPE channels.
        down = x[layer, :, a]
        d["window"][layer] = kv["rotate"](down[:, 1280:], rotation)
        query = torch.zeros(B, 64, 512)
        query[:, :, 0] = 8
        query[:, :, 449] = 2 * down[:, q]
        queries.append(query)
    return queries


def bank(extra, layer):
    mapped = extra["mapped"].long()
    window = extra["swa"][B * layer : B * (layer + 1), : 128 * 528].reshape(-1, 528)
    short = unpack_rows(window).reshape(B, 128, 512)
    ids = mapped.clamp_min(0)
    pages = extra["long"][:, : 64 * 288].view(-1, 64, 288)
    selected = unpack_rows(pages[ids // 64, ids % 64].reshape(-1, 288)).reshape(B, 512, 512)
    return torch.cat((short, selected), 1).float()


def reference(d, setup):
    q = projected(d, setup)
    ref, extra = kv["reference"](d)
    _, cols, _, sink, _, _ = setup
    for layer in range(2):
        values = bank(extra, layer)
        logits = torch.bmm(q[layer], values.transpose(1, 2)) / (512**0.5)
        valid = (d["length"] * 2 + 1 - d["append"]).clamp_max(128)
        logits[:, :, :128].masked_fill_(torch.arange(128) >= valid[:, None, None], -torch.inf)
        logits[:, :, 128:].masked_fill_(extra["mapped"][:, None, :] < 0, -torch.inf)
        probs = torch.cat((logits, sink[layer][None, :, None].expand(B, -1, 1)), 2).softmax(2)
        out = torch.bmm(probs[:, :, :640], values)
        first = out[:, :, 448].clone()
        out[:, :, 448] = out[:, :, 449]
        out[:, :, 449] = -first

        # Both selected projection matrices have a single unit entry per row.
        # The second MX cast preserves representable values unless a new
        # group contains values with very different exponents.
        def requant(v):
            g = v.unflatten(-1, (-1, 32))
            s = torch.exp2((g.abs().amax(-1, keepdim=True).clamp_min(1.0e-4) / 448).log2().ceil())
            return ((g / s).to(torch.float8_e4m3fn).float() * s).reshape_as(v)

        v, o = cols[layer][2:]
        wv = requant(out.reshape(B, 8, 4096))[:, :, v]
        ref[f"attn{2 + layer}"] = requant(wv.bfloat16().float()).flatten(1)[:, o].bfloat16()
    return ref, extra


def host_math(pair):
    # This portable path reads the actual matrices, page buffers and pointer
    # mapping. It cannot exercise Cube, FlashMLA or grid synchronization.
    from mega.v41 import pack_mhc_activation

    z = pair.z

    def f8(x):
        return x.view(torch.float8_e4m3fn).float()

    def mx(x):
        y, s = pack_mhc_activation(x.bfloat16(), "row")
        return y.float() * torch.exp2(s.view(torch.uint8).float() - 127).repeat_interleave(32, 1)

    qs = []
    for layer in range(2):
        proj = f8(z["x"][layer]) @ f8(z["wa"][layer]).T
        a, k = proj.split([1280, 512], dim=1)
        qa = mx(torch.nn.functional.rms_norm(a, (1280,), z["qw"][layer].float(), eps=1.0e-6) * 2)
        wb = z["wb"][:36864] if layer == 0 else z["wb"][36864:]
        raw = qa @ f8(wb).T
        if layer == 0:
            z["q_out"].copy_(raw)
        q = raw[:, :32768].reshape(B * 64, 512)
        qs.append(kv["rotate"](q, z["rotation"].repeat_interleave(64, 0)).reshape(B, 64, 512).float())
        k = torch.nn.functional.rms_norm(k, (512,), z["kw"][layer].float(), eps=1.0e-6)
        pair.data["window"][layer] = kv["rotate"](k, z["rotation"])
    c2 = z["c2_x"].float() @ z["c2_weight"].float().T
    if isinstance(pair, AttentionV7):
        fn = pair.lib.host_v7
        fn.argtypes = [ct.POINTER(ct.c_uint64), *([ct.c_uint] * 5), *([ct.c_void_p] * 6)]
        fn.restype = None
        scores = torch.empty_like(pair.data["logits"])
        fn(
            pair.host,
            *pair.args,
            c2.data_ptr(),
            z["q_out"].data_ptr(),
            z["rotation"].data_ptr(),
            z["pos"].data_ptr(),
            pair.partial.data_ptr() if pair.online else None,
            scores.data_ptr(),
        )
        taps = {"topk2": pair.data["topk2"]}
    else:
        fn = pair.lib.host_prepare
        fn.argtypes = [ct.POINTER(ct.c_uint64), *([ct.c_void_p] * 4)]
        fn.restype = None
        fn(pair.host, c2.data_ptr(), z["q_out"].data_ptr(), z["rotation"].data_ptr(), z["pos"].data_ptr())
        taps = KVPair.launch(pair)
    for layer in range(2):
        values = bank(pair.data, layer)
        values = torch.cat((values, torch.zeros(B, 1, 512)), dim=1)
        mask = torch.zeros(B, 64, 641)
        mask[:, :, :128].masked_fill_(z["sw_ids"][layer, :, None, :] < 0, -torch.inf)
        mask[:, :, 128:640].masked_fill_(pair.data["mapped"][:, None, :] < 0, -torch.inf)
        mask[:, :, -1] = z["sink"][layer]
        context = torch.nn.functional.scaled_dot_product_attention(qs[layer], values, values, mask)
        inv = z["rotation"].clone()
        inv[:, 32:].neg_()
        # Flash rotates the FP32 accumulator before its first FP8 cast.
        # Rounding to BF16 here moves E4M3 midpoint decisions.
        a = context[:, :, 448::2].clone()
        c = inv[:, :32].unsqueeze(1)
        s = inv[:, 32:].unsqueeze(1)
        other = context[:, :, 449::2].clone()
        context[:, :, 448::2] = a * c - other * s
        context[:, :, 449::2] = a * s + other * c
        blocks = context.view(-1, 32)
        mant, exp = torch.frexp(blocks.abs().amax(1, keepdim=True).clamp_min(1.0e-4) / 448)
        scale = torch.exp2((exp - (mant == 0.5).int()).float())
        v = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view(B, 8, 4096)
        mid = torch.bmm(v.transpose(0, 1), f8(z["wv"][layer]).transpose(1, 2)).transpose(0, 1)
        z["out"][layer].copy_(mx(mid.reshape(B, 8192)) @ f8(z["o"][layer]).T)
        taps[f"attn{layer + 2}"] = z["out"][layer]
    return taps


def trials(pair, seed, *, prepare_only=False):
    setup = init(pair, seed)
    d = kv["sample"](pair, seed)
    # The 32 extra Q-B heads share Q-A. Rotate then encode with the
    # indexer's lower-code tie rule, separate from the long KV path.
    queries = kv["rotate"](setup[5], setup[2][:32])
    packed, sf = kv["pack_key"](queries)
    d["q"].copy_(packed)
    d["qsf"].copy_(sf.view(torch.int16).T[:, None, :])
    d["proj"].copy_(setup[0][0, :, setup[4]].reshape(B, 2, 512))
    d["proj"][:, 0, 448] = 3
    d["proj"][:, 1, 448] = 20
    # Independent 128-row rings with masked short prefixes. Poisoned padding is not valid history.
    history = d["swa"][:, : 128 * 528].view(128, 128, 528)
    history[:, :, :512] = torch.where(torch.arange(128)[:, None, None] % 3 == 0, 184, 56).byte()
    history[:, :, 512:] = 127
    for name in ("base", "changed_l2", "restore", "window_only"):
        if name in ("changed_l2", "restore"):
            d["proj"][:, 0, 448].neg_()
            pair.z["c2_weight"][448, 0].fill_(-3 if name == "changed_l2" else 3)
        if name == "window_only":
            d["length"].zero_()
            d["append"].zero_()
        pos = 2 * d["length"] - d["append"]
        pages = torch.arange(2 * B, dtype=torch.int32).view(2, B) * 128
        d["swa_idx"].copy_(pages + pos % 128)
        # Ring order is immaterial once Q/K have been rotated.
        r = torch.arange(128, dtype=torch.int32)
        ids = pages[:, :, None] + r
        pair.z["sw_ids"].copy_(ids.masked_fill(r > pos[:, None], -1))
        expected, extra = reference(d, setup)
        pair.configure(d["length"], d["append"], d["pages"], d["swa_idx"])
        for key in ("proj", "q", "qsf", "weight"):
            if key != "proj" or not isinstance(pair, AttentionV7):
                extra[key] = d[key]
            pair.data[key].fill_(float("nan") if d[key].is_floating_point() else 0x55)
        pair.z["projected"].fill_(float("nan"))
        pair.z["q_out"].fill_(float("nan"))
        for k in ("ring", "norm", "wk", "knorm", "rope", "long", "index", "swa"):
            pair.data[k].copy_(d[k])
        kv["poison"](pair)
        pair.data["window"].fill_(float("nan"))
        pair.z["out"].fill_(float("nan"))
        if prepare_only:
            yield name, extra, expected
            continue
        taps = host_math(pair) if pair.on_cpu else pair.launch()
        if not pair.on_cpu:
            torch.npu.synchronize()
        for key, value in extra.items():
            if not torch.equal(pair.data[key].cpu(), value):
                raise AssertionError(f"{name}: wrong {key} after attention")
        if isinstance(pair, AttentionV7):
            if not torch.isnan(pair.data["proj"].cpu()).all():
                raise AssertionError("unexpected projection copy")
            if pair.online and not torch.isnan(pair.data["logits"].cpu()).all():
                raise AssertionError("online path wrote full scores")
            expected = {key: expected[key] for key in ("topk2", "attn2", "attn3")}
        yield name, taps, expected


def cases(device, seed):
    yield from trials(AttentionPair(device=f"npu:{device}"), seed)
