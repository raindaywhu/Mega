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
        (obj.dual, [p, n, n, p]),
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
        raw = sparse_metadata(length, paired=False)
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


@pytest.mark.parametrize("length", [0, 1, 511, 512, 513, 16384, 16385, 32763, 65537, 131072, 524288])
def test_select_blocks_and_restore(vf, length):
    stride = max(512, (length + 511) // 512 * 512)
    pages = stride // 64
    # Row zero only. No need to reserve 64 full-length caches.
    dummy = torch.empty(1)
    d = dict.fromkeys(range(28), dummy)
    d[7] = torch.tensor([length], dtype=I32)
    d[9] = torch.arange(pages - 1, -1, -1, dtype=I32)
    d[15] = torch.tensor([0, 0, 1, 0], dtype=I32)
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

    # Poison the old full plane. The online path can touch only ceil(n/8)
    # entries and must reproduce both independent stable rankings.
    ext["blocks"].fill_(-2)
    d[19].fill_(float("nan"))
    vf.dual(ptr, pages, stride, dense.data_ptr())
    assert torch.equal(d[19][: len(peaks)], peaks)
    assert d[19][len(peaks) :].isnan().all()
    assert torch.equal(ext["blocks"][0], expected)
    top = dense.argsort(descending=True, stable=True)[:512]
    for k, target in [(20, top), (21, mapped(top))]:
        assert torch.equal(d[k], torch.nn.functional.pad(target, (0, 512 - len(target)), value=-1))
    assert d[27].item() == len(top)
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
    dense_sf = d["qsf"].clone()
    q.mul_(2)
    call(gain, 0)
    assert torch.equal(d["qsf"], dense_sf)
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
    cached_rows(token, hist, mask.int(), config, "cpu")
    with pytest.raises(ValueError, match="reordered"):
        cached_rows(token, hist, mask.int(), {**config, "fetch": lambda ids: fetch(ids.flip(0))}, "cpu")
    from mega.target40.backbone import EngramWindow

    w = EngramWindow(config)
    compact = w.load(token, hist, mask.int(), "cpu")
    n = len(w.ids)
    assert w.fetched == n and w.hits == 0
    before = compact["codes"].data_ptr()
    w.load(token, hist, mask.int(), "cpu", compact)
    assert w.fetched == 0 and w.hits == n and compact["codes"].data_ptr() == before
    ext.update(compact, token=token, history=hist.clone(), mask=mask.int())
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
    w.load(token, hist, torch.ones_like(token), "cpu", compact)
    assert w.fetched == w.hits == 0 and (ext["tags"] == -1).all()
    # The previous payload remains allocated but its tags are retired.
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


def test_v9_stage_lifetimes():
    import json

    from rsi import mpmd

    spec = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]["mega_backbone40"]
    stages = mpmd.backbone_grid(spec)
    edges = {s["id"]: s["reads"] for s in stages}
    assert edges["L39.flash"]["selection"] == "L36.select"
    assert edges["L24.score"]["L20.key"] == "L20.pack" and edges["L36.score"]["compact"] == "L24.score"
    assert edges["L14.inject"]["moe"] == "L13.ep8" and edges["collapse"]["state"] == "L39.ep8"
    assert len(stages) == 319
    assert edges["L14.inject"]["future"] == "L14.engram"
    assert list(edges).index("L14.engram") < list(edges).index("L1.engram")
    for policy, ahead, expected in (
        (0, False, 319),
        (1, False, 302),
        (2, False, 262),
        (3, False, 222),
        (3, True, 220),
    ):
        program = mpmd.backbone_grid(spec, ahead=ahead)
        scopes = mpmd.v9_scopes(program, policy, ahead)
        assert sum(v in ("grid", "cube", "vector") for v in scopes.values()) == expected
        for tile in (64, 128):
            assert mpmd.v9_visibility(program, scopes, tile) == (
                40 * 4 * (384 // tile) * 10 if policy >= 2 else 0
            )
    for name in ("L2.pack", "L1.wo", "L14.score", "L20.select", "L38.ep8", "L39.expert_hc"):
        with pytest.raises(ValueError, match="unpublished|missing stripe"):
            mpmd.v9_visibility(stages, {**scopes, name: "pipe"})
    for layer in range(2, 40):
        src = min(20, 2 + 6 * ((layer - 2) // 6))
        assert edges[f"L{layer}.flash"][f"L{src}.long"] == f"L{src}.pack"
    assert len([s for s in edges if s.endswith(".ep8")]) == 40
    with pytest.raises(ValueError):
        mpmd.backbone_grid({**spec, "layers": 39})


@pytest.mark.parametrize("compact", [False, True])
def test_packed_lookup_hands_column_scales_to_projection(vf, compact):
    from mega.target40.backbone import EngramWindow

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
    if compact:
        window = EngramWindow(table_config)
        cache = window.load(token, hist, mask, "cpu")
        foreign = token.clone()
        foreign[:16] += 1
        window.load(foreign, hist, mask, "cpu", cache)
        window.load(token, hist, mask, "cpu", cache)
        assert window.hits and window.fetched
    else:
        cache = cached_rows(token, hist, mask, table_config, "cpu")
    ext.update(token=token, mask=mask, history=hist, **cache)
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
                sparse_policy="paired",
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
                    for name in ("base", "repack", "changed_l0", "restore", "advance")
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
    from rsi.tpot41 import REVISION

    records[-1]["tpot41_target"] = REVISION
    with pytest.raises(ValueError, match="mixed TPOT41"):
        validate("ep8", records, "a")
    for r in records:
        r.update(
            tpot41_target=REVISION,
            schedule=dict(sync=0, peaks=0, ahead=0, window=0),
            tiles=dict(q=0, w=0, hc=0),
            inner=dict(hc=0, qkv=0, wv=0),
            pipeline=dict(wo=0, qa=0, lead=0),
        )
    assert validate("ep8", records, "a")["tpot41_target"] == REVISION
    records[0]["schedule"]["sync"] = 1
    with pytest.raises(ValueError, match="v9-grid or v12-pipe"):
        validate("ep8", records, "a")
    for r in records:
        r.update(
            schedule=dict(sync=3, peaks=1, ahead=1, window=1),
            tiles=dict(q=1, w=64, hc=1),
            inner=dict(hc=1, qkv=1, wv=1),
            pipeline=dict(wo=2, qa=1, lead=4),
        )
    assert validate("ep8", records, "a")["tpot41_target"] == REVISION
    records[0]["pipeline"]["lead"] = 2
    with pytest.raises(ValueError, match="v9-grid or v12-pipe"):
        validate("ep8", records, "a")
    records[0]["pipeline"]["lead"] = 4
    records[-1]["tpot41_target"] = None
    with pytest.raises(ValueError, match="mixed TPOT41"):
        validate("ep8", records, "a")
    records = group()
    records[-1]["schedule"] = dict(sync=3, peaks=1, ahead=1, window=1)
    with pytest.raises(ValueError, match="mixed v9"):
        validate("ep8", records, "a")
    records = group()
    records[-1]["cases"][4]["output_sha256"] = "wrong"
    with pytest.raises(ValueError):
        validate("ep8", records, "a")
    records = group()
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
    ids = torch.arange(64 * 6).view(1, 64, 6).repeat(40, 1, 1)
    weights = torch.full((40, 64, 6), 0.25)
    taps.update(route_ids=ids, route_weights=weights)
    data["expected"].update(route_ids=ids.clone(), route_weights=weights.clone())
    assert golden.compare(model, data)["routes_checked"]
    # Same expert histogram, two tokens traded all routes.
    ids[16, :2] = ids[16, :2].flip(0)
    with pytest.raises(AssertionError, match="L16 route_ids"):
        golden.compare(model, data)
    ids[16, :2] = ids[16, :2].flip(0)
    weights[30, 7, 3] = 0
    with pytest.raises(AssertionError, match="L30 route_weights"):
        golden.compare(model, data)
    weights[30, 7, 3] = 0.25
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


def test_banks_are_independent():
    from mega.target40.backbone import bank

    assert list(map(bank, range(40))) == [2] * 8 + [8] * 6 + [14] * 6 + [20] * 20
    for invalid in (-1, 40):
        with pytest.raises(ValueError):
            bank(invalid)


@pytest.mark.parametrize(
    "lengths",
    [
        [1] * 64,
        [513] * 64,
        [16384] * 64,
        [524288] * 64,
        [524288] + [1] * 63,
        [1, 512, 513, 1537, 16383, 16384, 16385, 524288] * 8,
        [(17 * i % 32 + 1) * 512 for i in range(64)],
    ],
)
def test_sparse_ownership(lengths):
    # Decode the physical FIRST pages, VF map offsets, UB-relative scatter
    # and final GM stores independently of the Python planner.
    raw = sparse_metadata(lengths)
    recs = raw[128:].view(-1, 10).tolist()
    counts = [min(32, (n + 511) // 512) for n in lengths]
    expected = {(b, j) for b in range(64) for j in range(counts[b])}
    loads, ops, stores = [], set(), set()
    for lo, hi, lo2, hi2 in raw[:128].view(32, 4).tolist():
        assert hi == lo2 == hi2
        loads.append(hi - lo)
        own = [0, 0]
        while lo < hi:
            base, size = recs[lo][2:4]
            assert 0 < size <= hi - lo and 0 <= base <= 60 and base % 4 == 0
            scatters = [set() for _ in range(4)]
            for i, rec in enumerate(recs[lo : lo + size]):
                page, ctl, q0, jump, m0, m1, *ranges = rec
                assert (q0, jump) == (base, size)
                assert ((ctl >> 4) & 127, (ctl >> 11) & 7) == (64, 4)
                assert bool(ctl & 16384) == (i == 0) and bool(ctl & 32768) == (i + 1 == size)
                assert (ctl & 15) in (1, 2, 4, 8)
                q = (ctl & 15).bit_length() - 1
                sub = q // 2
                own[sub] += 1
                if len(set(counts)) == 1:
                    assert sub == i % 2  # opposite to FIRST gather
                b, j = divmod(page, 256)
                assert b == base + q and j % 8 == 0
                tile = (b, j // 8)
                assert tile not in ops
                ops.add(tile)
                mapped = (m0, m1)[sub] & 65535
                assert mapped // 2048 == q % 2 and mapped % 2048 == j * 8
                begin = recs[lo][6 + q] & 65535
                scatters[q].add((mapped % 2048 * 8 - begin) // 512)
            for q, word in enumerate(ranges):
                start, end = recs[lo][6 + q] & 65535, (word & 65535) + (word >> 16)
                assert start % 512 == end % 512 == 0 and 0 <= start <= end <= 16384
                assert scatters[q] == set(range((end - start) // 512))
                for j in range(start // 512, end // 512):
                    assert (base + q, j) not in stores
                    stores.add((base + q, j))
            lo += size
        if len(set(counts)) == 1:
            assert own == [counts[0]] * 2
    assert ops == stores == expected
    assert max(loads) - min(loads) <= 1


def test_cache_bytes_use_physical_pages_and_separate_scale_plane():
    from mega.target40 import golden
    from mega.target40.backbone import BANKS, C2

    g = torch.Generator().manual_seed(7)

    def raw(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)

    pos = torch.arange(64, dtype=I32) + 96
    pages = {src: torch.randperm(192, dtype=I32, generator=g).view(64, 3) for src in BANKS}
    swa = [raw(64, 128 * 528) for _ in range(40)]
    banks = {src: dict(long=raw(192, 64 * 288), index=raw(192, 4352)) for src in BANKS}
    for src in C2:
        banks[src]["ring"] = torch.randn(64, 32, 2, 512, generator=g)
    ref = golden.cache_rows(swa, banks, pos, pages)
    assert golden.cache_evidence(ref)
    with pytest.raises(ValueError):
        golden.cache_evidence({"index_step": ref["index_step"]})
    for b, n in enumerate(pos.tolist()):
        for layer in (0, 1, 39):
            assert torch.equal(ref["swa_step"][layer, b], swa[layer][b].view(128, 528)[n % 128])
        for k, src in enumerate(BANKS):
            if k < 3:
                assert torch.equal(ref["ring_step"][k, b], banks[src]["ring"][b, n % 32])
                if n % 2 == 0:
                    assert not ref["long_step"][k, b].any() and not ref["index_step"][k, b].any()
                    continue
            j = n if k == 3 else n // 2
            page = pages[src][b, j // 64]
            off = j % 64
            assert torch.equal(ref["long_step"][k, b], banks[src]["long"][page].view(64, 288)[off])
            raw_page = banks[src]["index"][page]
            assert torch.equal(ref["index_step"][k, b, :64], raw_page[64 * off : 64 * off + 64])
            assert torch.equal(ref["index_step"][k, b, 64:], raw_page[4096 + 4 * off : 4100 + 4 * off])
    got = {k: v.clone() for k, v in ref.items()}
    got["index_step"][1, 5, 67] ^= 1
    with pytest.raises(AssertionError, match="L8 index_step differs at request 5"):
        golden.check_cache_layer(8, got, ref)


def test_profile_ladder(tmp_path):
    import os
    import shutil

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/v9.sh", scripts / "v9.sh")
    (scripts / "v8.sh").write_text(
        'echo "$MEGA_V9_SYNC$MEGA_V9_PEAKS$MEGA_V9_AHEAD$MEGA_V9_WINDOW"\n[[ $MEGA_V9_PROFILE != "${STOP:-}" ]]\n'
    )
    cmd = ["bash", str(scripts / "v9.sh"), "ep8", "matrix"]
    profiles = ["0000", "1000", "2000", "3000", "3100", "3110", "3111"]
    assert subprocess.check_output(cmd, text=True).splitlines() == profiles
    stopped = subprocess.run(cmd, text=True, capture_output=True, env={**os.environ, "STOP": "gate"})
    assert stopped.returncode and stopped.stdout.splitlines() == profiles[:3]
