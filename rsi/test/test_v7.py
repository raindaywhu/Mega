"""Offline v7 controls. These cannot certify the CANN build or physical event ordering."""

import json
from pathlib import Path

import pytest
import torch

from mega import bench_v7, check_chain
from mega.v41 import pack_mhc_activation
from rsi import device, mpmd, remote, upstream

ROOT = Path(__file__).resolve().parents[2]


def test_b64_chain_fixture_and_injection():
    g = torch.Generator().manual_seed(411)
    state = check_chain.state(g)
    x = torch.randn(64, 5120, generator=g).bfloat16()
    for layer in range(2):
        e, h, p = check_chain.fixture(3, layer)
        assert [len(v) for v in (e, h, p)] == [5, 10, 10]
        assert h["workspace"].nbytes == 53248
        for layout, dst in (("row", h), ("col", p)):
            ref = check_chain.hc_ref(x, state, dst, layout)
            for k, other in (
                ("residual", "new_residual"),
                ("pre", "new_prev_mix"),
                ("post", "new_post_mix"),
                ("comb", "new_comb_res_mix"),
                ("y", "y_bf16"),
            ):
                dst[k].copy_(ref[other])
            new = check_chain.check_hc(x, state, dst, layout)
            if layout == "row":
                routes = check_chain.routes(dst["y"], e)
                assert routes["topk_idx"].unique().numel() == 6
                torch.testing.assert_close(routes["topk_weights"].sum(1), torch.full((64,), 1.5))
                assert routes["topk_weights"].std() > 0
            else:
                _, sf = pack_mhc_activation(dst["y"], "col")
                check_chain.check_bits("col", sf.T.contiguous(), ref["y_sf"].T)
                with pytest.raises(AssertionError):
                    check_chain.check_bits("bad", sf.T.contiguous().reshape(64, -1), ref["y_sf"].T)
            with pytest.raises(AssertionError):
                check_chain.check_hc(-x, state, dst, layout)
            state = new
            x = dst["y"]


def test_select_control_does_not_certify_tied_ids():
    scores = torch.zeros(64, 640, dtype=torch.bfloat16)
    scores[:, 639] = 5
    ids = torch.arange(128, 640).expand(64, -1).clone()
    assert bench_v7.validate_select(scores, ids) == 64
    ids[0, -1] = 2
    with pytest.raises(ValueError, match="larger"):
        bench_v7.validate_select(scores, ids)
    ids[0, -1] = 128
    with pytest.raises(ValueError, match="invalid"):
        bench_v7.validate_select(scores, ids)


def test_device_provenance_v7():
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("run python3 rsi/upstream.py sync")
    pkg = device.package(upstream.read_bundle(upstream.DEFAULT))
    src = pkg["files"]["include/deep_gemm/mqa_logits.hpp"]
    assert src.count("kv::online::feed") == 1 and src.count("kv::online::flush") == 1
    assert "kNumScoreStages==3" in src and "if constexpr (kOnline) return;" in src
    assert "Kernel<CONFIG, ALGO_CONFIG>::run" in pkg["files"]["include/deepselect/kernel_body.h"]
    with pytest.raises(ValueError):
        device.online_mqa(src)
    inputs = {p.relative_to(ROOT).as_posix(): p.read_text() for p in (ROOT / "csrc/target40").glob("*.hpp")}
    inputs["csrc/target40.asc"] = (ROOT / "csrc/target40.asc").read_text()
    assert len(device.audit_calls(inputs, dict(reuse=["hc", "hc_a4", "ep", "gate"]))) == 4


def test_v7_preflight_does_not_accept_v6_receipt(monkeypatch, tmp_path):
    def call(args, *_, limit):
        assert args[1] == "tests/target40/v7.py"
        assert limit is None
        return 0, "DEV_RESULT=" + json.dumps(
            dict(cases=count, negative_control=True, evidence={"stage": "v7"})
        )

    monkeypatch.setattr(remote, "call", call)
    count = 4
    assert remote.pair_check(tmp_path, 0, "v7")["status"] == "EDGE_FAIL"
    count = 8
    assert remote.pair_check(tmp_path, 0, "v7")["status"] == "EDGE_PASS"


def test_ep8_schedule_rejects_stale_layer_input():
    entries = json.loads((ROOT / "mega/target40/mpmd.json").read_text())["entries"]
    assert [
        len(entries[k]) for k in ("mega_attention_pair", "mega_attention_v7_online", "mega_chain_ep8")
    ] == [13, 10, 18]
    plan = entries["mega_chain_ep8"]
    next(s for s in plan if s["id"] == "qkv3")["reads"]["sf3"] = "expert_hc2"
    with pytest.raises(ValueError, match="stale"):
        mpmd.verify(mpmd.expand_grid(plan))
