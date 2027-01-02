"""CPU doubles for the optional EP8 diagnostic. Never launch torchrun or access an accelerator."""

from types import SimpleNamespace as NS

import pytest
import torch

from rsi import ep8_pair as pair
from rsi import ep8_reference as ref


@pytest.mark.parametrize(
    "failure", [None, "peer_native", "source_swap", "stage_diff", "native_fault", "alias", "bad_view"]
)
def test_pair(monkeypatch, failure):
    roots = []
    refs = {}
    steps = []
    calls = []
    rank = 0
    data, gate = ref.inputs(rank)

    class Buffer:
        def __init__(self, *args, **kw):
            assert args[1:] == (384, 64, 6, 5120, 2304)
            assert kw == dict(input_dtype=torch.int8, num_shared_experts=1)
            # Only the small stats view is touched.
            self.buffer = torch.empty(299892736, dtype=torch.uint8)
            self.handle = NS(buffer_ptrs=[(1 + 8 * len(roots) + r) << 30 for r in range(8)])
            off = 33024 if failure == "bad_view" else 41216
            self.expert_recv_count = self.buffer[off : off + 1536].view(torch.int32).reshape(8, 48)
            self.topk_idx = torch.empty_like(gate["topk_idx"])
            self.topk_weights = torch.empty_like(gate["topk_weights"])
            self.q = {k: torch.empty_like(t) for k, t in data.items()}
            self.x_A4 = self.q["y_fp4"]
            if failure == "alias" and roots:
                self.handle.buffer_ptrs[5] = roots[0].handle.buffer_ptrs[2]
            roots.append(self)

        def mhc_outputs(self, n, use_a4):
            assert n == 64 and use_a4
            return self.q

        def destroy(self):
            calls.append("destroy")

    def reduce(tally, op):
        tally.mul_(8)
        if failure == "peer_native" and len(tally) == 4:
            tally[0] = 7

    dist = NS(group=NS(WORLD=None), ReduceOp=NS(SUM=0), all_reduce=reduce, barrier=lambda: None)

    def fill(root, y, stats):
        assert torch.isnan(y).all() and stats.eq(0).all() and root.expert_recv_count.eq(-1).all()
        assert torch.equal(root.topk_idx, gate["topk_idx"]) and torch.equal(
            root.topk_weights, gate["topk_weights"]
        )
        assert all(torch.equal(v.view(torch.uint8), data[k].view(torch.uint8)) for k, v in root.q.items())
        root.expert_recv_count.copy_(ref.expected(rank))
        stats.copy_(ref.expected(rank).sum(0))
        y.fill_(1)

    def native(y, w0, w1, b, w2, w3, stats, *, activation_clamp, low_latency, y_fp4):
        calls.append("native")
        assert b is roots[0] and y_fp4 is b.x_A4 and not low_latency and activation_clamp == 10
        if failure == "native_fault":
            raise RuntimeError("stop")
        fill(b, y, stats)
        if failure == "source_swap":
            b.expert_recv_count.copy_(b.expert_recv_count.roll(1, 0))
        refs.update(y=y, stats=stats, w=[v.data_ptr() for w in (w0, w1, w2, w3) for v in w])

    def stage(args, n, r, rows, stream):
        calls.append("stage")
        assert n == 12 and r == 0 and rows == 64 and stream == 11
        assert list(args)[4:] == refs["w"] and args[2] == roots[1].buffer.data_ptr()
        assert args[0] == refs["y"].data_ptr() and args[1] == refs["stats"].data_ptr()
        fill(roots[1], refs["y"], refs["stats"])
        if failure == "stage_diff":
            refs["y"][0, 0] += 1
        return 0

    monkeypatch.setattr(
        torch, "npu", NS(synchronize=lambda: None, current_stream=lambda: NS(npu_stream=11)), raising=False
    )
    monkeypatch.setattr(
        pair.check_pod, "weights", lambda *_: [(torch.ones(32), torch.ones(32)) for _ in range(4)]
    )
    monkeypatch.setattr(pair.check_pod, "offsets", lambda *_: torch.zeros(8, dtype=torch.int64))

    def run():
        pair.pair(
            NS(SymmBuffer=Buffer, fp8_fp4_mega_moe=native),
            NS(mega_pod_ep8=stage),
            dist,
            "cpu",
            rank,
            lambda s, **details: steps.append(s),
        )

    if failure:
        with pytest.raises(RuntimeError):
            run()
        assert calls == (
            []
            if failure in ("alias", "bad_view")
            else ["native", "stage"]
            if failure == "stage_diff"
            else ["native"]
        )
        if failure == "native_fault":
            assert steps[-1] == "native_enter"
    else:
        run()
        assert calls == ["native", "stage", "destroy", "destroy"]
        assert steps == [
            "layout_checked",
            "abi_checked",
            "native_enter",
            "native_checked",
            "stage_enter",
            "stage_checked",
        ]
