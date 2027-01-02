"""Host geometry and logical BF16 input packing. No device instructions or launch."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

from rsi import check_pod_ub as pod

ROOT = Path(__file__).resolve().parents[2]


def test_locked_geometry(tmp_path, monkeypatch, capsys):
    reuse = Path(os.environ.get("MEGA_TEST_REUSE", ROOT / "build/reuse"))
    include = Path("include/deep_gemm_pod")
    bundle = None
    if not (reuse / include / "common.hpp").exists():
        if not (pod.upstream.DEFAULT / "files.json").exists():
            pytest.skip("requires pinned POD source bank or generated headers")
        bundle = pod.device.generate(pod.upstream.read_bundle(pod.upstream.DEFAULT))
    for name in pod.HEADERS:
        dst = tmp_path / "build/reuse" / include / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        if bundle is None:
            shutil.copyfile(reuse / include / name, dst)
        else:
            dst.write_text(bundle[(include / name).as_posix()])
    for name in ("ep8_w4a4.hpp", "chain_entry.hpp"):
        path = Path("csrc/target40") / name
        (tmp_path / path).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / path, tmp_path / path)

    def check(limit, rc):
        monkeypatch.setattr(sys, "argv", ["check", "--root", str(tmp_path), "--limit", str(limit)])
        if rc == 2:
            with pytest.raises(SystemExit) as err:
                pod.main()
            output = capsys.readouterr()
            assert err.value.code == 2 and not output.out and str(tmp_path) not in output.err
            return
        assert pod.main() == rc
        return json.loads(capsys.readouterr().out)

    stage = tmp_path / "build/reuse" / include / "mega_moe.hpp"
    bounded = pod.upstream.digest(stage.read_text()) == pod.BOUNDED_SHA
    result = check(225792, 0 if bounded else 1)
    assert result["status"] == "HOST_LAYOUT_ONLY" and result["final_reserved_end"] == 143360
    old = result["locked"]
    assert old["reserved_end"] == 261696 and old["margin"] == -25152
    assert old["chunks"] == [
        dict(channel=0, width=2944, start=179264, end=220480),
        dict(channel=2944, width=2176, start=220480, end=250944),
    ]
    model = result["capped_model"]
    if bounded:
        assert result["active_layout"] == model
        assert check(222271, 1)["active_layout"]["margin"] == -1
        assert check(222272, 0)["active_layout"]["margin"] == 0
        assert check(226240, 0)["active_layout"] == {**model, "margin": 3968}
        original = pod.headers(tmp_path / "build/reuse")["mega_moe.hpp"]
        assert pod.upstream.digest(original) == pod.STAGE_SHA
    else:
        assert result["active_layout"] == old
    assert [v["width"] for v in model["chunks"]] == [1536, 1536, 1536, 512]
    assert model["packed_end"] == 222272 and model["margin"] == 3520
    assert check(226240, 0 if bounded else 1)["capped_model"]["packed_end"] == 225856
    assert check(250944, 0)["locked"]["margin"] == 0
    assert check(179264, 1)["capped_model"] is None
    check(0, 2)
    stage.write_text(stage.read_text() + "// drift")
    check(225792, 2)


@pytest.mark.parametrize("early_calls", [0, 1, None])
@pytest.mark.parametrize("width,limit", [(2944, 262144), (1536, 225792)])
def test_b64_resume(early_calls, width, limit):
    inputs = torch.randn(7, 5120, generator=torch.Generator().manual_seed(77)).bfloat16()
    ref = inputs[0].float()
    for row in inputs[1:]:
        ref += row.float()
    out = torch.empty_like(inputs[0])
    scratch = torch.full((limit // 2 + 16,), -99, dtype=torch.bfloat16)
    cursor = 0
    for span in pod.chunks(179264, width, early_calls=early_calls):
        begin, end, n = span["start"], span["end"], span["width"]
        assert 0 <= begin < end <= limit and span["channel"] == cursor and n % 128 == 0
        if early_calls is None or cursor < early_calls * 2 * width:
            assert begin >= 179264
        else:
            assert begin == 0 and cursor == early_calls * 2 * width
        block = scratch[begin // 2 : end // 2].view(7, n)
        block.copy_(inputs[:, cursor : cursor + n])
        acc = torch.zeros(n)
        for row in block:
            acc.add_(row.float())
        block[0].copy_(acc)
        out[cursor : cursor + n] = block[0]
        cursor += n
    assert cursor == 5120 and torch.equal(out, ref.bfloat16())
    assert (scratch[limit // 2 :] == -99).all()
    if early_calls is None:
        assert (scratch[: 179264 // 2] == -99).all()
