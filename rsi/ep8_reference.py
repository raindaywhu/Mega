"""CPU oracle for an isolated, synthetic EP8 control. No launch or hardware timing."""

import json

import torch

from mega import check_chain, check_pod
from mega.pod import expert_inputs
from rsi.check_ep8_counts import synthetic_l0_count


def expected(rank):
    """[source, local expert] at this destination, derived from the L0 bias placement."""
    if type(rank) is not int or rank not in range(8):
        raise ValueError("invalid EP8 rank")
    return torch.tensor(
        [[synthetic_l0_count(rank, s, e) for e in range(48)] for s in range(8)], dtype=torch.int32
    )


def inputs(rank):
    """Real fixture router and packing on seeded CPU activations, not captured hidden states."""
    expected(rank)
    gen = torch.Generator().manual_seed(804 + rank)
    y = torch.randn(64, 5120, generator=gen).bfloat16()
    gate = check_chain.routes(y, check_chain.fixture(rank, 0)[0])
    ids, weights = gate["topk_idx"], gate["topk_weights"]
    hist = torch.bincount(ids.flatten(), minlength=384).reshape(8, 48)
    if not torch.equal(hist, torch.stack([expected(dst)[rank] for dst in range(8)])):
        raise ValueError("fixture source histogram changed")
    if not (torch.isfinite(weights).all() and (weights > 0).all()):
        raise ValueError("invalid fixture gate weights")
    torch.testing.assert_close(weights.sum(1), torch.full((64,), 1.5), atol=1e-6, rtol=0)
    return expert_inputs(y), gate


def checks(rank, output, counts, stats, reference=None):
    """Return rank-local predicates only. A matching total cannot hide a source swap."""
    want = expected(rank)
    if (
        output.shape != (64, 5120)
        or output.dtype != torch.bfloat16
        or counts.shape != (8, 48)
        or counts.dtype != torch.int32
        or stats.shape != (48,)
        or stats.dtype != torch.int32
        or any(t.device.type != "cpu" for t in (output, counts, stats))
    ):
        raise ValueError("unexpected POD readback")
    result = dict(
        source_counts=torch.equal(counts, want),
        expert_counts=torch.equal(stats, want.sum(0, dtype=torch.int32)),
        finite=bool(torch.isfinite(output).all()),
        nonzero_rows=bool(output.ne(0).any(1).all()),
    )
    if reference is not None:
        if (
            reference.shape != output.shape
            or reference.dtype != output.dtype
            or reference.device != output.device
        ):
            raise ValueError("unexpected native reference")
        result["exact"] = torch.equal(
            output.contiguous().view(torch.uint8), reference.contiguous().view(torch.uint8)
        )
    return result


def compare(rank, launch, vote):
    """Do not enter the extracted stage unless all eight native results passed."""
    ref = None
    for side in ("native", "stage"):
        output, counts, stats = launch(side)
        flags = checks(rank, output, counts, stats, ref)
        if not vote(side, flags) or not all(flags.values()):
            raise RuntimeError(f"rejected {side} control")
        if side == "native":
            ref = output.clone()


def audit():
    sources = []
    for rank in range(8):
        _, gate = inputs(rank)
        sources.append(torch.bincount(gate["topk_idx"].flatten(), minlength=384))
    l0 = torch.stack(sources).reshape(8, 8, 48).transpose(0, 1)
    if not torch.equal(l0, torch.stack([expected(rank) for rank in range(8)])):
        raise ValueError("unexpected L0 routing")
    uniform = torch.stack(
        [torch.bincount(check_pod.route(r, 0).flatten(), minlength=384) for r in range(8)]
    )
    hot = torch.stack([torch.bincount(check_pod.route(r, 1).flatten(), minlength=384) for r in range(8)])
    return dict(
        scope="cpu_fixture_only",
        words=l0.numel(),
        routes=int(l0.sum()),
        l0_nonempty=int(l0.count_nonzero()),
        l0_empty=int((l0 == 0).sum()),
        uniform_nonempty=int(uniform.count_nonzero()),
        hot_nonempty=int(hot.count_nonzero()),
        hot_routes=int(hot.sum()),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
