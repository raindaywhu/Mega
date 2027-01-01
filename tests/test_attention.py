import subprocess
from pathlib import Path

import pytest
import torch

from mega import DualBank, dense_reference, pack_selected, prepare_decode, tiled_reference


@pytest.fixture(scope="session", autouse=True)
def build_host():
    subprocess.run(
        ["bash", "scripts/build.sh", "host"], cwd=Path(__file__).resolve().parents[1], check=True
    )
    torch.set_num_threads(2)


def data(t=1, h=8, s=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, 512, generator=g).bfloat16()
    kv = torch.randn(t, s, 512, generator=g).bfloat16()
    mask = torch.rand(t, s, generator=g) > 0.21
    kv[~mask] = float("nan")
    sink = torch.randn(h, generator=g)
    return q, *pack_selected(kv, mask), sink


def check_both(inputs, scale=512**-0.5):
    op = DualBank(*inputs, scale=scale, host_test=True)
    serial = op.enqueue(False).clone()
    actual = op.enqueue(True).clone()
    assert torch.equal(serial, actual)
    assert torch.isfinite(actual).all()
    # The host MMAD accumulates in increasing K order. A BLAS reduction
    # can land on the opposite side of the BF16 weight rounding boundary.
    expected = tiled_reference(*inputs, scale, serial_dot=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-4)
    torch.testing.assert_close(actual, dense_reference(*inputs, scale), atol=0.01, rtol=0.01)
    return actual


@pytest.mark.parametrize(
    "t,h,s",
    [
        (1, 8, 0),
        (1, 8, 1),
        (1, 8, 127),
        (1, 8, 128),
        (1, 8, 129),
        (2, 16, 255),
        (3, 8, 256),
        (1, 32, 257),
        (2, 8, 640),
        (1, 8, 2176),
    ],
)
def test_boundaries(t, h, s):
    check_both(data(t, h, s))


@pytest.mark.parametrize("sink", [-1000.0, 0.0, 1000.0])
def test_one_sink_and_masked_tile(sink):
    q, kv, mask, s = data(2, 8, 512)
    q.zero_()
    kv.fill_(1)
    mask.zero_()
    mask[0, 128] = 1
    mask[0, 511] = 1
    s.fill_(sink)
    got = check_both((q, kv, mask, s))
    torch.testing.assert_close(got[0], torch.full_like(got[0], float(2 / (2 + s[0].exp()))))
    assert got[1].count_nonzero() == 0


def test_running_max_switch_and_buffer_reuse():
    q, k, m, s = data(s=768)
    q.fill_(1)
    m.fill_(1)
    k[:, :128].fill_(-20)
    k[:, 128:256].fill_(15)
    k[:, 512:640].fill_(20)
    op = DualBank(q, k, m, s, scale=0.125, host_test=True)
    for i in range(4):
        op.out.fill_(float("nan"))
        op.scratch.fill_(float("nan"))
        got = op.enqueue(bool(i % 2))
        torch.testing.assert_close(got, tiled_reference(q, k, m, s, 0.125), atol=1e-4, rtol=1e-4)
        q.neg_()


def test_logical_to_physical_and_invalid_pages():
    cache = torch.arange(3 * 128).view(3, 128, 1, 1).expand(-1, -1, 1, 512).bfloat16().contiguous()
    table = torch.tensor([[2, 0], [1, -1]], dtype=torch.int32)
    seq = torch.tensor([130, 2])
    ids = torch.tensor([[[128, 1, -1, 129, 130]], [[2, 128, 300, -2, 3]]], dtype=torch.int32)
    kv, valid = prepare_decode(
        cache, table, seq, cache, table, torch.tensor([130, 132]), ids, topk_lengths=torch.tensor([3, 5])
    )
    assert kv.shape == (2, 256, 512)
    assert valid.sum(1).tolist() == [130, 4]
    assert kv[0, :5, 0].float().tolist() == [0.0, 256.0, 0.0, 0.0, 0.0]
    assert torch.equal(kv[0, 128:, 0], torch.cat((cache[2, 2:, 0, 0], cache[0, :2, 0, 0])))
    assert kv[1, 254:, 0].float().tolist() == [128.0, 129.0]
    q, _, _, s = data(t=2)
    check_both((q, kv, valid, s))


@pytest.mark.parametrize("seed", [1, 13])
def test_long_indices_and_visible_prefix(seed):
    cache = torch.randn(4, 128, 1, 512, generator=torch.Generator().manual_seed(seed)).bfloat16()
    table = torch.tensor([[3, 2, 1, 0]])
    seq = torch.tensor([511])
    ids = torch.arange(385)[None, :]
    kv, valid = prepare_decode(cache, table, seq, cache, table, torch.tensor([384]), ids)
    assert valid.sum() == 512 and kv.shape[1] == 768
    assert torch.equal(kv[0, 256:384], cache[2, :, 0])
    q, _, _, s = data()
    check_both((q, kv, valid, s))


def test_bad_cache_no_reinterpretation():
    pages = torch.zeros(1, 128, 1, 512, dtype=torch.uint8)
    table = torch.tensor([[0]])
    with pytest.raises(ValueError):
        prepare_decode(pages, table, table[0], pages, table, table[0], table)


def test_no_implicit_fallback():
    with pytest.raises(ValueError, match="host_test"):
        DualBank(*data())


@pytest.mark.parametrize("field", ["q", "kv", "sink", "align", "mask", "scale", "strided", "grad"])
def test_bad_abi(field):
    q, k, m, s = data()
    scale = 1.0
    if field == "q":
        q = q[:, :4]
    if field == "kv":
        k = k[:, :128]
    if field == "sink":
        s = s.double()
    if field == "align":
        s = torch.zeros(9)[1:]
    if field == "mask":
        m = m.bool()
    if field == "scale":
        scale = float("nan")
    if field == "strided":
        q = q.transpose(1, 2).contiguous().transpose(1, 2)
    if field == "grad":
        q.requires_grad_()
    with pytest.raises(ValueError):
        DualBank(q, k, m, s, scale=scale, host_test=True)


@pytest.mark.parametrize("s", [256, 512, 768, 1280, 2304])
@pytest.mark.parametrize("heads", [8, 16])
def test_paged_static_schedules(s, heads):
    from mega import PagedAttention, materialize

    g = torch.Generator().manual_seed(s)
    q, _, _, sink = data(2, 16)
    c = torch.randn(17, 128, 1, 512, generator=g).bfloat16()
    w = torch.randn(5, 64, 1, 512, generator=g).bfloat16()
    ids = torch.randint(-5, 17 * 128 + 7, (2, s), generator=g, dtype=torch.int32)
    ids[0, 128:256] = torch.arange(128) + 75
    ids[1, 128:256] = -1
    ids[1, 0] = -2147483648
    ids[0, -1] = 2147483647
    kv, mask = materialize(c, w, ids)
    expected = tiled_reference(q, kv, mask, sink, serial_dot=True)
    control = DualBank(q, kv, mask, sink, host_test=True).enqueue().clone()
    golden = dense_reference(q, kv, mask, sink)
    op = PagedAttention(q, c, w, ids, sink, host_test=True, group_heads=heads)
    for name in op.plans:
        op.out.fill_(float("nan"))
        got = op.enqueue(name).clone()
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=3e-4)
        torch.testing.assert_close(got, control, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(got, golden, atol=0.01, rtol=0.01)
        if name == "serial":
            first = got
        else:
            assert torch.equal(first, got)
    ids.fill_(-1)
    assert op.enqueue().count_nonzero() == 0
    with pytest.raises(ValueError):
        op.enqueue("unknown")
    ids.resize_(1, s)
    with pytest.raises(RuntimeError, match="buffer changed"):
        op.enqueue()


def test_plan_expansion():
    from plans.generate import HEADER, generate, verify

    assert HEADER.read_text() == generate()
    # With one KV slot, issuing Q1 ahead of P0 deadlocks.
    with pytest.raises(ValueError, match="deadlocked"):
        verify(1, "Q0 Q1 P0 P1", "F0 F1 U0 U1", 3)


def test_group_reuse_and_empty_compressed():
    from mega import PagedAttention
    from mega.verify import synthetic

    kwargs = synthetic(2, 32, 0, 7)
    a = PagedAttention(**kwargs, host_test=True)
    b = PagedAttention(**kwargs, host_test=True, group_heads=16)
    assert a.teams == b.teams * 2 == 8
    first = a.enqueue("serial").clone()
    assert torch.equal(first, b.enqueue("streamed", repeat=3))
    assert torch.equal(first, a.enqueue("paired"))
    assert kwargs["slots"][1].ge(0).sum().item() == 17
    with pytest.raises(ValueError):
        b.enqueue(repeat=0)
    c = PagedAttention(**kwargs, host_test=True, group_heads=32)
    assert c.teams == b.teams // 2 == 2
    assert torch.equal(first, c.enqueue("pingpong"))
    with pytest.raises(ValueError):
        PagedAttention(**kwargs, host_test=True, group_heads=12)
    with pytest.raises(ValueError):
        PagedAttention(**synthetic(1, 8, 2, 1), host_test=True, group_heads=16)


def test_rows64_shares_kv_across_two_halves():
    from mega import PagedAttention
    from mega.verify import synthetic

    kwargs = synthetic(2, 64, 0, 7)
    a = PagedAttention(**kwargs, host_test=True, group_heads=8)
    first = a.enqueue("serial").clone()
    d = PagedAttention(**kwargs, host_test=True, group_heads=64)
    assert a.teams == 8 * d.teams == 16
    for plan in d.plans:
        assert torch.equal(first, d.enqueue(plan))
    kwargs["slots"].fill_(-1)
    assert d.enqueue("pingpong").count_nonzero().item() == 0


def test_repeated_streamed_wraps():
    from mega import PagedAttention
    from mega.verify import synthetic

    args = synthetic(1, 16, 2945, 2)
    op = PagedAttention(**args, host_test=True, group_heads=16)
    expected = op.enqueue("serial").clone()
    assert torch.equal(expected, op.enqueue("streamed", repeat=2))


def test_packed_row_formats():
    from mega.replay import unpack_rows

    fp4 = torch.zeros((2, 320), dtype=torch.uint8)
    fp4[0, :4] = torch.tensor([0x21, 0x43, 0x65, 0xF7])
    fp4[1, 8] = 0xBA
    fp4[:, 256:].view(torch.bfloat16).fill_(2)
    fp4[1, 256:].view(torch.bfloat16)[1] = 0.5
    x = unpack_rows(fp4)
    assert x[0, :8].tolist() == [1, 2, 3, 4, 6, 8, 12, -12]
    assert x[1, 16:18].tolist() == [-0.5, -0.75]
    fp8 = torch.zeros((1, 544), dtype=torch.uint8)
    fp8[0, :512] = 0x38
    fp8[0, 512:].view(torch.bfloat16).copy_(torch.arange(16))
    assert unpack_rows(fp8)[0].tolist() == torch.arange(16).repeat_interleave(32).tolist()
    with pytest.raises(ValueError):
        unpack_rows(fp8[:, :512])


def test_packed_page_roundtrip_matches_bf16_kernel():
    from mega import PagedAttention
    from mega.attention import DIM, dense_reference, materialize
    from mega.quant import dequant_pages, materialize_packed, quantize_rows
    from mega.verify import synthetic

    args = synthetic(1, 8, 64, 5)
    c, w, slots, sink = (args[k] for k in ("compressed", "swa", "slots", "sink"))

    def pack(x, width):
        return quantize_rows(x.reshape(-1, DIM), width).view(*x.shape[:2], 1, width)

    pc, pw = pack(c, 320), pack(w, 544)
    dc, dw = dequant_pages(pc, 320), dequant_pages(pw, 544)
    kv, valid = materialize_packed(pc, pw, slots)
    ref_kv, ref_valid = materialize(dc, dw, slots)
    assert torch.equal(kv, ref_kv) and torch.equal(valid, ref_valid)
    got = PagedAttention(args["q"], dc, dw, slots, sink, host_test=True, group_heads=8).enqueue(
        "serial"
    )
    gold = dense_reference(args["q"], kv, valid, sink, args["scale"])
    assert torch.allclose(got, gold, atol=0.01, rtol=0.01)
    packed_kv, packed_mask = materialize(pc, pw, slots)
    assert torch.equal(packed_kv, kv) and torch.equal(packed_mask, valid)
    got_packed = PagedAttention(
        args["q"], pc, pw, slots, sink, host_test=True, group_heads=8
    ).enqueue("serial")
    assert torch.equal(got_packed, got)


def test_qsmla_capture_replay():
    from types import SimpleNamespace

    from mega import PagedAttention, materialize
    from mega.replay import capture_qsmla

    t = 2
    table = torch.tensor([[1], [0]])
    lens = torch.tensor([100, 16])
    swa = SimpleNamespace(block_table=table, seq_lens=lens, query_start_loc=torch.arange(3))
    cmp = SimpleNamespace(block_table=table, cache_seq_lens=lens)
    metadata = SimpleNamespace(swa=swa, attention=cmp)
    c = torch.zeros((2, 128, 1, 320), dtype=torch.uint8)
    w = torch.zeros((2, 128, 1, 544), dtype=torch.uint8)
    c[..., 256:].view(torch.bfloat16).fill_(1)
    w[..., 512:].view(torch.bfloat16).fill_(1)
    w[1, 35, 0, :512] = 0x38
    c[0, 7, 0, :256] = 0x44
    indices = torch.tensor([[[35, 36, 37]], [[7, 7, -1]]])
    lengths = torch.tensor([[1], [2]])
    q = torch.zeros(t, 8, 512, dtype=torch.bfloat16)
    y = torch.empty_like(q, dtype=torch.float).fill_(1 / 3)
    y[1] = 4 / 5
    args = (q, w, c, metadata, indices, lengths, indices, lengths, torch.zeros(8), 1, y)
    fixture = capture_qsmla(*args)
    assert fixture.pop("correctness_only")
    expected = fixture.pop("expected")
    got = PagedAttention(**fixture, host_test=True).enqueue("streamed")
    torch.testing.assert_close(got, expected)
    assert materialize(fixture["compressed"], fixture["swa"], fixture["slots"])[1].sum() == 6
    swa.query_start_loc = torch.tensor([0, 2, 2])
    with pytest.raises(ValueError, match="one real query"):
        capture_qsmla(*args)


def test_work_counts():
    from mega.verify import describe_work, synthetic

    data = synthetic(4, 16, 512, 1024)
    work = describe_work(data["compressed"], data["swa"], data["slots"], 16, (8, 16))["work"]
    assert work["h8"]["selected_kv_request_bytes"] == 2 * work["h16"]["selected_kv_request_bytes"]
    assert work["h8"]["qk_pv_mmad_calls"] == 384
