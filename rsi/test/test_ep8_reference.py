import pytest
import torch

from rsi import ep8_reference as ref
from rsi import upstream


def sample(rank):
    counts = ref.expected(rank)
    return torch.ones((64, 5120), dtype=torch.bfloat16), counts, counts.sum(0, dtype=torch.int32)


def test_l0_distribution():
    assert ref.audit() == dict(
        scope="cpu_fixture_only",
        words=3072,
        routes=3072,
        l0_nonempty=48,
        l0_empty=3024,
        uniform_nonempty=3072,
        hot_nonempty=42,
        hot_routes=2688,
    )
    for r in range(8):
        assert ref.expected(r).sum(0).tolist() == [64] * 6 + [0] * 42
    with pytest.raises(ValueError):
        ref.expected(8)


def test_locked_public_counts_view():
    if not (upstream.DEFAULT / "files.json").exists():
        pytest.skip("requires verified POD source bundle")
    bank = upstream.read_bundle(upstream.DEFAULT)
    api = "".join(bank["pod/csrc/apis/mega_moe.hpp"].split())
    assert (
        "expert_recv_count=slice_buffer(buffer,workspace.expert_recv_stats.offset,{config.num_ranks,config.num_experts/config.num_ranks},torch::kInt32)"
        in api
    )
    assert "return self._expert_recv_count" in bank["pod/deep_gemm/mega/inference.py"]


def test_source_and_output_negatives():
    out, counts, stats = sample(3)
    bad = ref.checks(3, out, counts.roll(1, 0), stats)
    assert bad["expert_counts"] and not bad["source_counts"]
    assert not ref.checks(3, out, counts, stats + 1)["expert_counts"]
    with pytest.raises(ValueError):
        ref.checks(3, out, counts.T, stats)
    out[0, 0] = 0
    other = out.clone()
    other[0, 0] = -0.0
    assert not ref.checks(3, other, counts, stats, out)["exact"]
    other[0] = 0
    assert not ref.checks(3, other, counts, stats)["nonzero_rows"]
    other[0] = float("nan")
    assert not ref.checks(3, other, counts, stats)["finite"]


@pytest.mark.parametrize("fail", ["peer", "local", "stage", "fault", None])
def test_control_sequence(fail):
    seen = []
    buf, counts, stats = sample(1)

    def launch(side):
        seen.append(side)
        if fail == "fault":
            raise RuntimeError("device unavailable")
        if side == "stage" and fail == "stage":
            buf.add_(1)
        return buf, counts, stats

    def vote(side, flags):
        seen.append("vote_" + side)
        if fail == "local":
            assert not flags["expert_counts"]
        return fail != "peer"

    if fail == "local":
        stats.zero_()
    if fail:
        with pytest.raises(RuntimeError):
            ref.compare(1, launch, vote)
    else:
        ref.compare(1, launch, vote)
    assert seen == (
        ["native"]
        if fail == "fault"
        else ["native", "vote_native"]
        if fail in ("peer", "local")
        else ["native", "vote_native", "stage", "vote_stage"]
    )
