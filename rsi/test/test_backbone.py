"""Numerical tests for device SIMT bodies. No DeepGEMM instruction simulation."""

import ctypes as ct
import runpy
import subprocess
from pathlib import Path

import pytest
import torch

from mega.check_backbone import fetch
from mega.quant import quantize_rows
from mega.target40.backbone import BF, EXT, I32, B, alloc, cached_rows, sparse_metadata
from mega.target40.kv import KVPair

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def vf(tmp_path_factory):
    lib = tmp_path_factory.mktemp("vf") / "backbone.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-shared",
            "-fPIC",
            "-Icsrc",
            "tests/host/backbone.cpp",
            "tests/host/kv_pair.cpp",
            "-o",
            str(lib),
        ],
        cwd=ROOT,
        check=True,
    )
    obj = ct.CDLL(str(lib))
    p, n = ct.c_void_p, ct.c_uint
    for func, args in [
        (obj.blocks, [p, n, n]),
        (obj.select_sparse, [p, n, n]),
        (obj.engram, [p, n]),
        (obj.hc_tail, [p] * 6 + [n]),
        (obj.c1, [p] * 5 + [n]),
    ]:
        func.argtypes = args
        func.restype = None
    return obj


def table(data, ext):
    return (ct.c_uint64 * 54)(*(x.data_ptr() for x in [*data.values(), *ext.values()]))


def test_sparse_descriptors():
    for length in (1, 512, 513, 16384, 16385, 524288):
        raw = sparse_metadata(length)
        n = min(32, (length + 511) // 512)
        splits = raw[128:].view(-1, 10)
        assert len(splits) == B * n
        for b, (lo, hi) in enumerate(raw[:128].view(B, 2).tolist()):
            assert lo == b * n and hi == lo + n
            for j, (page, c, query, num, start, pad, out, *tail) in enumerate(splits[lo:hi].tolist()):
                assert (query, num, page, start, pad) == (b, n, b * 256 + j * 8, 64 * j, 0)
                assert [c & 15, (c >> 4) & 127, (c >> 11) & 7] == [1, 64, 1]
                assert bool(c & 16384) == (j == 0) and bool(c & 32768) == (j == n - 1)
                assert (out & 65535, out >> 16) == (j * 512, 512) and not any(tail)


@pytest.mark.parametrize("length", [0, 1, 511, 512, 513, 16384, 16385, 32763, 65537, 524288])
def test_select_blocks_and_restore(vf, length):
    stride = max(512, (length + 511) // 512 * 512)
    pages = stride // 64
    # Row zero only. No need to reserve 64 full-length caches.
    dummy = torch.empty(1)
    d = dict.fromkeys(range(28), dummy)
    d[7] = torch.tensor([length], dtype=I32)
    d[9] = torch.arange(pages - 1, -1, -1, dtype=I32)
    d[19] = torch.full((stride,), float("nan"), dtype=BF)
    d[20] = torch.empty(512, dtype=I32)
    d[21] = torch.empty_like(d[20])
    d[27] = torch.empty(1, dtype=I32)
    ext = alloc(EXT, "cpu")
    ptr = table(d, ext)
    gen = torch.Generator().manual_seed(410)
    dense = torch.randint(-7, 8, (length,), generator=gen).bfloat16()
    if length:
        dense[-1] = 100 if length != 16385 else -100
    d[19][:length] = dense
    vf.blocks(ptr, pages, stride)
    peaks = torch.nn.functional.pad(dense, (0, -length % 8), value=-torch.inf).reshape(-1, 8).amax(1)
    ids = peaks.argsort(descending=True, stable=True)[:2048].sort().values
    expected = torch.nn.functional.pad(ids, (0, 2048 - len(ids)), value=-1)
    assert torch.equal(ext["blocks"][0], expected)

    def mapped(x):
        return (pages - 1 - x // 64) * 64 + x % 64

    assert torch.equal(ext["starts"][0], mapped(expected.clamp_min(0) * 8))
    logical = (ids[:, None] * 8 + torch.arange(8)).flatten()
    logical = logical[logical < length]
    assert ext["valid"][0] == len(logical)
    scores = torch.randint(-3, 4, (len(logical),), generator=gen).bfloat16()
    d[19].fill_(1000)
    d[19][: len(scores)] = scores
    vf.select_sparse(ptr, pages, stride)
    top = logical[scores.argsort(descending=True, stable=True)[:512]]
    assert d[27].item() == len(top)
    for k, target in [(20, top), (21, mapped(top))]:
        assert torch.equal(d[k], torch.nn.functional.pad(target, (0, 512 - len(target)), value=-1))


def test_c1_append_then_refresh(vf):
    pair = KVPair(pages=2, padding=(0, 0, 0), library=vf._name)
    ref = runpy.run_path(str(ROOT / "tests/target40/reference_kv.py"))
    d = pair.data
    ext = alloc(EXT, "cpu")
    ptr = table(d, ext)
    gen = torch.Generator().manual_seed(51)
    x = torch.randint(-3, 4, (64, 544), generator=gen).float()
    q = torch.randint(-3, 4, (64, 36864), generator=gen).bfloat16()
    d["norm"].fill_(1)
    d["knorm"].fill_(1)
    d["wk"].copy_(torch.eye(128, 512))
    d["rope"].zero_()
    d["rope"][:, 32:] = 1
    pos = torch.arange(B, dtype=I32)
    d["pages"].copy_(torch.randperm(128, dtype=I32, generator=gen).reshape(64, 2))
    d["length"].copy_(pos + 56)
    d["index"].fill_(37)
    d["long"].fill_(37)

    def call(p, full):
        vf.c1(ptr, p.data_ptr(), q.data_ptr(), d["rope"].data_ptr(), pos.data_ptr(), full)

    call(x, 1)

    def rms(a):
        return torch.nn.functional.rms_norm(a.float(), (a.size(-1),), eps=1e-6).bfloat16()

    latent = rms(x[:, :512])
    long = quantize_rows(ref["rotate"](latent, d["rope"]), 288)
    keys, sf = ref["pack_key"](ref["rotate"](rms(latent[:, :128]), d["rope"]))
    ix = d["length"] - 1
    page = d["pages"][pos, ix // 64]
    row = ix % 64
    assert torch.equal(d["long"].view(-1, 64, 288)[page, row], long)
    assert torch.equal(d["index"][:, :4096].view(-1, 64, 64)[page, row], keys)
    assert torch.equal(d["index"][:, 4096:].view(-1, 64, 4)[page, row], sf)
    old = [d[k].clone() for k in ("long", "index")]
    gain = -x[:, 512:].contiguous()
    call(gain, 0)
    assert all(torch.equal(d[k], v) for k, v in zip(("long", "index"), old, strict=True))
    assert torch.equal(d["weight"], (gain / 64).bfloat16())
    key, sf = ref["pack_key"](
        ref["rotate"](q[:, 32768:].reshape(-1, 128), d["rope"].repeat_interleave(32, 0))
    )
    assert torch.equal(d["q"].view(-1, 64), key)
    assert torch.equal(ext["row_sf"].view(-1, 2).view(torch.uint8), sf)


def test_engram_and_final(vf):
    ext = alloc(EXT, "cpu")
    gen = torch.Generator().manual_seed(41)
    token = torch.randint(2048, (64,), dtype=I32, generator=gen)
    hist = torch.randint(2048, (64, 3), dtype=I32, generator=gen)
    mask = torch.arange(64, dtype=I32) % 7 == 0
    factors = torch.tensor([13, 15, 17, 19])
    config = dict(
        factors=factors,
        origins=torch.arange(24, dtype=I32) * 1009,
        moduli=torch.full((24,), 1009, dtype=I32),
        fetch=fetch,
    )
    cache = cached_rows(token, hist, mask.int(), config, "cpu")
    with pytest.raises(ValueError, match="reordered"):
        cached_rows(token, hist, mask.int(), {**config, "fetch": lambda ids: fetch(ids.flip(0))}, "cpu")
    ext.update(cache, token=token, history=hist.clone(), mask=mask.int())
    ptr = table(dict.fromkeys(range(28), token), ext)
    vf.engram(ptr, 1)
    for b in range(64):
        z = int(token[b]) * 13
        for j, factor in enumerate([15, 17, 19]):
            z ^= int(hist[b, j]) * factor
            ids = torch.arange(j * 8, j * 8 + 8) * 1009 + z % 1009
            _, codes, _ = fetch(ids)
            expected = (codes.float() / 128).flatten() * (not mask[b])
            assert torch.equal(ext["emb"][b, j * 2048 : (j + 1) * 2048], expected)
    assert not ext["error"][1].any()
    ext["tags"].fill_(-1)
    vf.engram(ptr, 0)
    assert torch.equal(ext["error"][0].ne(0).all(1), ~mask)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    h, x = rand(64, 4, 5120).bfloat16(), rand(64, 5120).bfloat16()
    pre, mix, comb = rand(64, 4), rand(64, 4), rand(64, 4, 4)
    ext["qk"].copy_(rand(4, 5120))
    ext["eproj"].copy_(rand(64, 25600))
    ext["final_weight"].copy_(rand(5120))
    args = [ptr, *(v.data_ptr() for v in (h, x, pre, mix, comb))]
    vf.hc_tail(*args, 0)
    y = (comb.transpose(-1, -2) @ h.float() + mix[:, :, None] * x.float()[:, None]).bfloat16().float()
    k, v = ext["eproj"].bfloat16().float().split([20480, 5120], 1)
    k = k.reshape_as(y)

    def norm(a):
        return torch.nn.functional.rms_norm(a, (5120,), eps=1e-6)

    score = (norm(k) * norm(y) * ext["qk"]).sum(-1) / 5120**0.5
    gate = (score.abs().clamp_min(1e-6).sqrt().copysign(score)).sigmoid().masked_fill(mask[:, None], 0)
    expected = (y + gate[:, :, None] * v[:, None, :]).bfloat16()
    torch.testing.assert_close(ext["material"], expected, atol=0.002, rtol=0.009)
    assert torch.equal(ext["history"], hist)
    vf.hc_tail(*args, 1)
    raw = (pre[:, :, None] * y).sum(1).bfloat16().float()
    ref = (norm(raw) * ext["final_weight"]).bfloat16()
    torch.testing.assert_close(ext["result"], ref, atol=0.002, rtol=0.009)
    assert torch.equal(ext["history"], torch.cat([token[:, None], hist[:, :2]], 1))


def test_v8_stage_lifetimes():
    import json

    from rsi import mpmd

    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    edges = {s["id"]: s["reads"] for s in stages}
    assert edges["L39.flash"]["selection"] == "L36.select"
    assert edges["L24.score"]["key"] == "L20.pack" and edges["L36.score"]["compact"] == "L24.score"
    assert edges["L14.inject"]["moe"] == "L13.ep8" and edges["collapse"]["state"] == "L39.ep8"
    assert len([s for s in edges if s.endswith(".ep8")]) == 40
    with pytest.raises(ValueError):
        mpmd.backbone_grid({**spec, "layers": 39})


def test_packed_lookup_hands_column_scales_to_projection(vf):
    token = torch.arange(64, dtype=I32)
    hist = (torch.arange(192, dtype=I32) * 13).view(64, 3)
    mask = torch.zeros(64, dtype=I32)
    mask[9] = 1

    def read(ids):
        codes = ((ids[:, None] + torch.arange(256)) % 23 - 11).to(torch.float8_e4m3fn)
        scales = (ids[:, None] % 10 + torch.arange(8) + 110).byte().view(torch.int16)
        return ids, codes, scales

    table_config = dict(
        projection_sf=True,
        fetch=read,
        factors=torch.tensor([1, 3, 7, 9]),
        moduli=torch.full((24,), 1031, dtype=I32),
        origins=torch.arange(24, dtype=I32) * 1031,
    )
    ext = alloc(EXT, "cpu")
    ext.update(token=token, mask=mask, history=hist, **cached_rows(token, hist, mask, table_config, "cpu"))
    ptr = table(dict.fromkeys(range(28), token), ext)
    vf.engram(ptr, 1)
    data = ext["emb"].view(torch.uint8).flatten()[: 64 * 6144].view(64, 6144)
    for b in range(64):
        key = b
        for j, factor in enumerate([3, 7, 9]):
            key ^= int(hist[b, j]) * factor
            _, codes, scales = read(torch.arange(j * 8, j * 8 + 8) * 1031 + key % 1031)
            if b == 9:
                codes.view(torch.uint8).zero_()
                scales.fill_(0x7F7F)
            assert torch.equal(data[b, j * 2048 : (j + 1) * 2048], codes.view(torch.uint8).flatten())
            assert torch.equal(ext["emb_sf"][32 * j : 32 * (j + 1), b], scales.flatten())
    assert not ext["error"][1].any()


def test_rank_group_cannot_mix_synthetic_and_reference():
    from rsi.backbone_receipt import validate

    def group():
        return [
            dict(
                rank=r,
                synthetic=True,
                roots=2,
                pages=10,
                binary="a",
                provenance={},
                cases=[
                    dict(
                        case=name,
                        final_relative_l2=0.0,
                        routes=[384] * 40,
                        output_sha256=str(name == "changed_l0"),
                    )
                    for name in ("base", "changed_l0", "restore")
                ],
            )
            for r in range(8)
        ]

    records = group()
    assert validate("ep8", records, "a")["status"] == "SYNTHETIC_PASS"
    with pytest.raises(ValueError):
        validate("golden", records, "a")
    with pytest.raises(ValueError):
        validate("ep8", records[:7], "a")
    records[-1]["cases"][1]["routes"][15] = 385
    with pytest.raises(ValueError):
        validate("ep8", records, "a")
    records = group()
    for r in records:
        r.update(synthetic=False, provenance=dict(checkpoint="cp", reference="ref", case_id="id"))
        r["cases"] = [
            dict(
                case="golden",
                layers=[dict(wo=0, moe=0, residual=0)] * 40,
                final_relative_l2=0.0,
                routes=[384] * 40,
            )
        ]
    assert validate("golden", records, "a")["status"] == "REFERENCE_MATCH"
    records[4]["cases"][0]["layers"][29]["wo"] = float("nan")
    with pytest.raises(ValueError):
        validate("golden", records, "a")


def test_golden_reports_first_bad_layer():
    from types import SimpleNamespace

    from mega.target40 import golden

    def rows(*shape):
        return torch.ones(1).expand(*shape)

    taps = dict(
        wo=rows(40, 64, 16),
        residual=rows(40, 64, 4, 16),
        moe=rows(40, 64, 16),
        mapped=torch.ones(8, 64, 512, dtype=I32),
        used=torch.ones(8, 64, dtype=I32),
        topk2=torch.ones(8, 64, 512, dtype=I32),
    )
    model = SimpleNamespace(
        taps=taps,
        ext=dict(
            error=torch.zeros(1), result=rows(64, 16).bfloat16(), history=torch.zeros(64, 3, dtype=I32)
        ),
        stats=torch.zeros(40, 48, dtype=I32),
    )
    data = dict(
        inputs=dict(token=torch.zeros(64, dtype=I32), history=model.ext["history"]),
        expected=dict(
            **{k: v.clone() for k, v in taps.items()}, stats=model.stats, result=model.ext["result"]
        ),
    )
    assert len(golden.compare(model, data)["layers"]) == 40
    data["expected"]["mapped"][5, 11, 0] = -1
    with pytest.raises(AssertionError, match="L28 mapped"):
        golden.compare(model, data)
    data["expected"]["wo"][14, 3].zero_()
    with pytest.raises(AssertionError, match="L14 wo"):
        golden.compare(model, data)


def test_bundle_round_trip_stores_requested_rows_only(tmp_path):
    from mega.target40 import golden
    from mega.target40.backbone import ENGRAM

    layers = [{} for _ in range(40)]
    for layer in ENGRAM:
        layers[layer]["engram"] = dict(
            factors=torch.tensor([1, 3, 7, 9]),
            moduli=torch.full((24,), 1031, dtype=I32),
            origins=torch.arange(24, dtype=I32) * 1031,
            fetch=fetch,
        )
    ids = torch.zeros(64, dtype=I32)
    fields = dict(
        position=ids,
        token=ids,
        mask=ids,
        history=torch.zeros(64, 3, dtype=I32),
        layers=layers,
        pages={},
        embedding=torch.arange(10000)[:8],
        rotation=[],
        rope={},
        final_weight=ids,
    )
    args = dict(
        rank=0,
        pages=9,
        checkpoint="ck",
        reference="ref",
        case_id="s1",
        inputs=fields,
        swa=[ids] * 40,
        banks={},
        expected={},
    )
    golden.save_case(tmp_path, **args)
    with pytest.raises(FileExistsError):
        golden.save_case(tmp_path, **args)
    data = golden.case(tmp_path, 0)
    assert data["inputs"]["embedding"].untyped_storage().nbytes() == 64
    for layer in ENGRAM:
        rows = data["inputs"]["layers"][layer]["engram"]
        assert rows["codes"].shape == (24, 256) and "fetch" not in rows
