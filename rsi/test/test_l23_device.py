"""Portable differential for the production SIMT phases and the two-layer ABI."""

import ctypes as ct
import runpy
import subprocess
from pathlib import Path

import pytest
import torch

from mega.target40.attention import AttentionPair
from mega.target40.kv import KVPair
from rsi.l2_l3 import verify

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    so = tmp_path_factory.mktemp("kv") / "kv.so"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            "-O2",
            "-Icsrc",
            "tests/host/kv_pair.cpp",
            "-o",
            str(so),
        ],
        cwd=ROOT,
        check=True,
    )
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield so
    torch.set_num_threads(old)


@pytest.mark.parametrize("stage,owner", [("l2_l3_kv", KVPair), ("l2_l3_attn", AttentionPair)])
def test_cross_layer(lib, stage, owner):
    drv = runpy.run_path(str(ROOT / f"tests/target40/{stage}.py"))
    result = verify(drv["trials"](owner(library=lib), 804), torch.device("cpu"), stage)
    assert result["cases"] == 4 and result["negative_control"]


def test_long_stable_signed_topk_and_bad_page(lib):
    pair = KVPair(pages=1, library=lib)
    d = pair.data
    # Allocate long-history inputs only for the one request passed to host_sort.
    pages = 2048
    stride = 64 * pages
    gen = torch.Generator().manual_seed(7)
    d["pages"] = torch.randperm(pages, dtype=torch.int32, generator=gen)[None]
    d["long"] = torch.zeros(pages, pair.pitch, dtype=torch.uint8)
    d["logits"] = torch.randint(-7, 8, (1, stride), generator=gen).bfloat16()
    d["logits"][0, :4] = torch.tensor([0.0, -0.0, 0.0, -0.0])
    d["logits"][0, -1] = 100
    table = (ct.c_uint64 * len(d))(*(x.data_ptr() for x in d.values()))
    for n in (0, 1, 4, 511, 512, 513, 1024, 65537, stride):
        d["length"][0] = n
        pair.lib.host_sort(table, pages, pair.pitch, stride)
        ids = d["logits"][0, :n].argsort(descending=True, stable=True)[:512]
        mapped = d["pages"][0, ids // 64] * 64 + ids % 64
        assert torch.equal(d["topk2"][0, : len(ids)], ids)
        assert torch.equal(d["mapped"][0, : len(ids)], mapped)
        assert (d["mapped"][0, len(ids) :] == -1).all()
        assert (d["topk2"][0, len(ids) :] == -1).all()
        assert d["used"][0] == len(ids)
    assert d["topk2"][0, 0] == stride - 1
    d["mapped"][0, 0] = (d["mapped"][0, 0] + 64) % stride
    pair.lib.host_consume(table, pages, pair.pitch, 0)
    assert d["topk3_read"][0, 0] == -2
    assert torch.equal(d["topk3_read"][0, 1:], d["topk2"][0, 1:])


def test_validate_before_launch(lib):
    pair = KVPair(pages=1, library=lib)
    n = torch.ones(64, dtype=torch.int32)
    p = torch.arange(64, dtype=torch.int32)[:, None]
    slots = torch.arange(128, dtype=torch.int32).reshape(2, 64) * 128
    pair.configure(n, n, p, slots)
    for args in [(n * 65, n, p, slots), (n * 0, n, p, slots), (n, n, p * 0, slots), (n, n, p, slots * 0)]:
        with pytest.raises(ValueError):
            pair.configure(*args)
        with pytest.raises(ValueError):
            pair.launch()
    with pytest.raises(ValueError):
        KVPair(padding=(1, 0, 0), library=lib)


def test_production_plan_and_reuse():
    import json

    from rsi import device, mpmd

    plan = json.loads((ROOT / "mega/target40/mpmd.json").read_text())
    assert {k: v["physical_units"] for k, v in mpmd.verify(plan).items()} == {
        "mega_kv_pair": 96,
        "mega_attention_pair": 96,
        "mega_attention_v7_lean": 96,
        "mega_attention_v7_online": 96,
        "mega_chain_ep8": 96,
        "mega_backbone40": 96,
    }
    stages = plan["entries"]["mega_attention_pair"]
    stages[-1]["reads"]["sf"] = "flash2"
    with pytest.raises(ValueError, match="stale"):
        mpmd.verify(plan)
    stages[-1]["reads"]["sf"] = "flash3"
    stages[-1]["after"] = ["windows"]
    with pytest.raises(ValueError, match="contention|unpublished"):
        mpmd.verify(plan)
    files = {p.relative_to(ROOT).as_posix(): p.read_text() for p in (ROOT / "csrc/target40").glob("*.hpp")}
    for path in (device.PORTS, "csrc/target40.asc"):
        files[path] = (ROOT / path).read_text()
    for gate in json.loads((ROOT / "rsi/mission.json").read_text())["gates"][:2]:
        proof = device.audit_calls(files, gate)
        assert proof["kv"]["port"] and proof["score"]["sites"]


def test_distinct_midpoint_rules(lib):
    # vllm-ascend index uses lower-code ties, FlashMLA long uses even codes.
    x = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.0])
    x = torch.cat([x, -x])
    index = torch.empty(16, dtype=torch.uint8)
    kv = torch.empty_like(index)
    fn = ct.CDLL(str(lib)).host_index_codes
    fn.argtypes = [ct.c_void_p] * 3
    fn.restype = None
    fn(x.data_ptr(), index.data_ptr(), kv.data_ptr())
    assert index.tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10, 11, 12, 13, 14, 0]
    assert kv.tolist() == [0, 2, 2, 4, 4, 6, 6, 0, 8, 10, 10, 12, 12, 14, 14, 8]


def test_continuous_ring(lib):
    driver = runpy.run_path(str(ROOT / "tests/target40/l2_l3_kv.py"))
    driver["continuous"](KVPair(library=lib), 9307)


def test_locked_paged_logits_and_compressor(lib):
    from rsi import upstream, upstream_check

    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("run python3 rsi/upstream.py sync for pinned operators")
    files = upstream.read_bundle(upstream.DEFAULT)
    env = {"torch": torch}
    upstream_check.extract(files, "deepgemm/tests/test_attention.py", ["ref_paged_mqa_logits"], env)
    upstream_check.extract(
        files,
        "vllm/vllm_ascend/ops/triton/compressor/compressor_triton.py",
        ["_ints", "compressor_ref"],
        env,
    )
    driver = runpy.run_path(str(ROOT / "tests/target40/l2_l3_kv.py"))
    pair = KVPair(library=lib)
    d = pair.data
    _, _, _ = next(driver["trials"](pair, 804))
    decode = driver["kv"]["unpack_key"]
    q = decode(d["q"], d["qsf"].permute(1, 2, 0).contiguous().view(torch.uint8))
    k = decode(d["index"][:, :4096].view(-1, 64, 64), d["index"][:, 4096:4352].view(-1, 64, 4))
    scores = env["ref_paged_mqa_logits"](
        q[:, None], k, d["weight"], d["length"][:, None], d["pages"], pair.stride
    )
    active = torch.arange(pair.stride) < d["length"][:, None]
    assert torch.equal(d["logits"][active], scores.bfloat16()[active])
    # Isolate vLLM's C2 pool and state update with exact +/-1 rows. Its
    # stand-alone reference uses 1e-20, which rounds identically here.
    sample = driver["kv"]["sample"](pair, 804)
    x = torch.tensor([1.0, -1.0]).repeat(64, 1).reshape(64, 1, 2)
    wkv = torch.tensor([[1.0, 0.0]]).repeat(512, 1)
    wgate = wkv.flip(1)
    sample["ring"][:, :, :, :] = torch.tensor([1.0, -1.0]).view(1, 1, 2, 1)
    sample["proj"].copy_(sample["ring"][:, 0])
    state = sample["ring"].clone().flatten(2)
    sample["length"].fill_(64)
    sample["append"].fill_(1)
    pooled = env["compressor_ref"](
        x, wkv, wgate, state, 2, sample["norm"], start_pos=torch.full((64,), 127)
    )
    pair.configure(*(sample[k] for k in ("length", "append", "pages", "swa_idx")))
    for name in ("proj", "norm", "knorm", "ring", "wk", "rope", "index", "long"):
        d[name].copy_(sample[name])
    pair.launch()
    assert torch.equal(state, d["ring"].flatten(2))
    from mega.quant import quantize_rows

    packed = quantize_rows(driver["kv"]["rotate"](pooled[:, 0], d["rope"]), 288)
    assert torch.equal(packed, d["long"][d["pages"][:, 0].long(), 63 * 288 : 64 * 288])


def test_online_streams_reentry_and_long_ids(lib):
    from mega.target40.kv import score_partition

    pair = KVPair(pages=1, library=lib)
    pair.lib.host_online.argtypes = [ct.POINTER(ct.c_uint64), ct.c_uint, ct.c_uint, ct.c_void_p]
    d = pair.data
    partial = torch.full((192, 520), -1, dtype=torch.int64)
    gen = torch.Generator().manual_seed(411)
    for lengths in (
        [524288, 0, 1, 511, 512, 513, 65537, 4095] + [0] * 56,
        [7501 + i * 87 for i in range(64)],
        [513, 511, 512, 1, 0, 6143, 4096, 65537] * 8,
        [1] * 5 + [0] * 59,
        [0] * 64,
    ):
        d["length"].copy_(torch.tensor(lengths))
        d["partition"].copy_(score_partition(d["length"]))
        pages = max(1, (max(lengths) + 63) // 64)
        d["pages"] = torch.randperm(64 * pages, dtype=torch.int32, generator=gen).reshape(64, pages)
        stride = pages * 64
        logits = torch.empty(64, stride, dtype=torch.bfloat16)
        d["logits"] = logits
        for b, n in enumerate(lengths):
            if not n:
                continue
            row = logits[b, :n]
            if b % 5 == 1:
                row.zero_()
                row[::2] = -0.0
            elif b % 5 in (2, 3):
                row.copy_(torch.arange(n) * (1 if b % 5 == 2 else -1))
            else:
                row.copy_(torch.randint(-37, 28, (n,), generator=gen))
                row[-1] = 100
        t = (ct.c_uint64 * len(d))(*(x.data_ptr() for x in d.values()))
        pair.lib.host_online(t, pages, stride, partial.data_ptr())
        for b, n in enumerate(lengths):
            ids = logits[b, :n].argsort(descending=True, stable=True)[:512]
            mapped = d["pages"][b, ids // 64] * 64 + ids % 64
            assert torch.equal(d["topk2"][b, : len(ids)], ids)
            assert torch.equal(d["mapped"][b, : len(ids)], mapped)
            assert d["used"][b] == len(ids)
            assert (d["mapped"][b, len(ids) :] == -1).all()
            assert (d["topk2"][b, len(ids) :] == -1).all()
        if not any(lengths):
            assert not partial[:, 0].any()


def test_v7_projection_and_attention_ab(lib):
    compare = runpy.run_path(str(ROOT / "tests/target40/v7.py"))["compare"]
    assert compare("cpu", library=lib)["cases"] == 8


def test_v7_compact_owner_and_timing_fixture(lib):
    from mega import bench_v7
    from mega.target40.attention import AttentionV7

    pair = AttentionV7(pages=8, library=lib)
    bench_v7.prepare(pair, 804)
    assert pair.ready and pair.data["logits"].nbytes == 32 and pair.partial.nbytes == 798720
    with pytest.raises(ValueError, match="materialized scores"):
        AttentionPair.launch(pair)
    with pytest.raises(ValueError, match="materialized scores"):
        KVPair.launch(pair)
