from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mega.compare_qsmla import native_call, parse, summarize
from mega.packed_decode import PackedDecode
from mega.qsmla_inputs import inputs, prepare, writer
from mega.verify import synthetic


@pytest.fixture(scope="module", autouse=True)
def setup_host():
    import subprocess

    from mega.attention import ROOT

    torch.set_num_threads(2)
    subprocess.run(["bash", "scripts/build.sh", "host"], cwd=ROOT, check=True)


def test_distribution_and_original_rng():
    _, _, w, c, raw = inputs("r4", 4, 1024)
    baseline = synthetic(4, 64, 512, 1024)
    for k in ("q", "sink", "slots", "compressed", "swa"):
        assert torch.equal(raw[k], baseline[k])
    assert (w.ids >= 0).sum(1).tolist() == [128, 128, 128, 17]
    assert (c.ids >= 0).sum(1).tolist() == [511, 512, 512, 0]
    _, _, w, c, _ = inputs("full", 4, 1024)
    assert (w.ids >= 0).all() and (c.ids >= 0).all()


@pytest.mark.parametrize("history", [131072, 262144])
def test_long_indices_without_giant_allocations(history):
    _, _, w, c, raw = inputs("long2", 4, 1024, history)
    assert raw is None and (w.ids[:, -1] == history - 1).all()
    assert c.pages == 4 * history // 256
    assert (c.ids < history // 2).all() and (c.length == history // 2).all()
    for bank in (w, c):
        rows = bank.physical()
        assert rows.min() >= 0 and rows.max() < bank.pages * 128
        assert rows.numel() == rows.unique().numel()


def test_vllm_writer(monkeypatch):
    op = Mock()
    monkeypatch.setattr(torch.ops._C_ascend, "kv_compress_epilog_v2", op, raising=False)
    for width, dtype, group, mode in [
        (544, torch.float8_e4m3fn, 32, "mxfp8_bf16"),
        (320, torch.uint8, 16, "mxfp4_bf16"),
    ]:
        pool = torch.empty(1, 128, 1, width, dtype=torch.uint8)
        x = torch.ones(5, 512, dtype=torch.bfloat16)
        writer(pool, x, torch.arange(5), width)
        assert op.call_args.args[0].dtype == dtype
        assert op.call_args.args[0].data_ptr() == pool.data_ptr()
        assert op.call_args.kwargs == dict(
            quant_group_size=group, quant_mode=mode, round_scale=True, x_scale=1.0
        )


@pytest.mark.parametrize("backend", ["cann", "vllm"])
def test_dispatch_and_bridge(backend):
    q, s, w, c, _ = inputs("r4", 2, 123)
    kw, ref, core, rel = prepare(q, s, w, c, "cpu", False, True)
    assert kw["ori_kv"].shape == (4, 128, 1, 544) and kw["cmp_kv"].shape == (10, 128, 1, 320)
    assert kw["ori_topk_length"].tolist() == [[128], [17]]
    assert kw["cmp_topk_length"].tolist() == [[511], [0]]
    assert kw["ori_sparse_indices"].shape == (2, 1, 128) and kw["cmp_sparse_indices"].shape == (2, 1, 512)
    assert kw["cu_seqlens_q"].tolist() == [0, 1, 2]
    assert rel["cmp"] < 0.3
    a = Mock(return_value=(ref.bfloat16(), None))
    meta = Mock(return_value=torch.zeros(1024, dtype=torch.int32))

    def wrap(f):
        return SimpleNamespace(default=f) if backend == "cann" else f

    ops = SimpleNamespace(
        mixed_quant_sparse_flash_mla=wrap(a), mixed_quant_sparse_flash_mla_metadata=wrap(meta)
    )
    run, plan = native_call(q, kw, backend, ops)
    assert torch.equal(run(), ref.bfloat16())
    assert a.call_args.kwargs["metadata"] is plan
    if backend == "cann":
        assert meta.call_args.args == (64, 1, 512, 1)
        assert a.call_args.args[1] == 4 and a.call_args.kwargs["rope_head_dim"] == 64
    else:
        assert meta.call_args.kwargs["quant_mode"] == a.call_args.kwargs["quant_mode"] == 1
    assert meta.call_args.kwargs["cmp_topk"] == 512
    op = PackedDecode(q, kw, "pingpong")
    actual = op()
    assert op.op.group_heads == core.group_heads == 64
    assert torch.equal(op.slots, core.inputs[3])
    assert torch.equal(actual, core.enqueue("pingpong").bfloat16())
    torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)


def test_summary_and_guards():
    s = summarize(
        {"native": [80.0, 100.0, 120.0], "mega_core": [50.0, 50.0, 50.0], "mega_packed": [200.0] * 3}, 64
    )
    assert s["native_over_mega"]["mega_core"]["p50_us"] == 2
    assert s["native_over_mega"]["mega_packed"]["p50_us"] == 0.5
    assert s["variants"]["native"]["query_rows_per_s"] == 640000
    with pytest.raises(SystemExit):
        parse(["--output", "x", "--flush-mib", "256", "--burst", "2"])
    with pytest.raises(SystemExit):
        parse(["--host-test", "--native-only", "--output", "x"])


def test_report_keeps_core_and_packed_separate():
    from plans.qsmla_report import summarize as aggregate

    def fake(seed):
        rows = {
            k: {"raw_us": [t] * 40} for k, t in (("native", 100), ("mega_core", 60), ("mega_packed", 170))
        }
        checks = {k: {"passed": True} for k in (*rows, "packed_vs_native")}
        cfg = dict(
            seed=seed,
            case="full",
            native_only=False,
            host_test=False,
            writer="vllm",
            backend="vllm",
            burst=1,
            samples=20,
        )
        case = dict(
            case="full",
            checks=checks,
            passed=True,
            graph={"variants": rows},
            mega_abi="mega_paged_q",
            group_heads=64,
            packed_widths=[320, 544],
        )
        return dict(
            schema=2,
            git="test",
            library_sha256="test",
            torch="test",
            torch_npu="test",
            versions={},
            modes={},
            schemas={},
            device_name="mock",
            cubes=32,
            vectors=64,
            runner_stack="mock",
            cann_runtime="mock",
            dispatcher_sha256="test",
            cases=[case],
            config=cfg,
            passed=True,
        )

    out = aggregate([fake(i) for i in range(3)], "graph")["cases"]["full"]
    assert out["enough_for_single_call_screen"]
    assert not out["all_runs_faster_with_no_p95_regression"]
    for bad in (
        fake(1) | {"schema": 1},
        fake(0),
        fake(1) | {"library_sha256": "diff"},
        fake(2) | {"passed": False},
    ):
        with pytest.raises(ValueError):
            aggregate([fake(0), bad], "graph")


def test_packed_repeat_uses_current_tables_counts_and_ids():
    q, s, w, c, _ = inputs("full", 2, 1024)
    kw, _, core, _ = prepare(q, s, w, c, "cpu", False, True)
    op = PackedDecode(q, kw)
    op()
    assert torch.equal(op.slots, core.inputs[3])
    # Make the single live CMP id point to a different valid page and offset.
    kw["ori_topk_length"].zero_()
    kw["cmp_topk_length"].fill_(1)
    kw["cmp_sparse_indices"][:, 0, 0] = 128 + 3
    kw["cmp_block_table"][:, 1] = torch.tensor([2, 4], dtype=torch.int32)
    op()
    assert op.slots[:, 0].tolist() == [259, 515]
    assert (op.slots[:, 1:] == -1).all()
    # Invalid page identifiers must never become arbitrary GM reads.
    kw["cmp_block_table"][:, 1] = torch.tensor([-1, 2000000000], dtype=torch.int32)
    assert op().count_nonzero() == 0
    assert (op.slots == -1).all()


def test_packed_rejects_reversed_row_formats():
    q, s, w, c, _ = inputs("full", 1, 1)
    kw, _, _, _ = prepare(q, s, w, c, "cpu", False, False)
    kw["ori_kv"], kw["cmp_kv"] = kw["cmp_kv"], kw["ori_kv"]
    with pytest.raises(ValueError, match="ori"):
        PackedDecode(q, kw)
