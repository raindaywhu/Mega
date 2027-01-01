"""Static V4.1-Flash ownership table and PyTorch cross-layer reference.

These functions are offline specifications, not device launchers. Upstream
oracles and their revisions are listed in rsi/upstream.lock.json.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Role:
    layer_idx: int
    compress_ratio: int
    kv_source_layer: int | None
    index_source_layer: int | None
    is_candidate_source: bool
    uses_candidate_filter: bool
    engram_slot: int | None

    @property
    def is_kv_source(self):
        return self.layer_idx == self.kv_source_layer

    @property
    def is_index_source(self):
        return self.layer_idx == self.index_source_layer

    def mapping_epoch(self, step, request_generation, page_version, selection_revision):
        if self.kv_source_layer is None:
            raise ValueError("SWA-only layer has no long map")
        return (
            step,
            request_generation,
            page_version,
            self.kv_source_layer,
            self.index_source_layer,
            selection_revision,
        )


@dataclass(frozen=True)
class Topology:
    roles: tuple[Role, ...]
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    index_topk: int

    def layer(self, i):
        if not 0 <= i < len(self.roles):
            raise IndexError(i)
        return self.roles[i]

    def kv_consumers(self, i):
        return tuple(r.layer_idx for r in self.roles if r.kv_source_layer == i)

    def index_consumers(self, i):
        return tuple(r.layer_idx for r in self.roles if r.index_source_layer == i)


def build_layer_plan(config):
    """Compile the backbone prefix, excluding speculative layers."""
    n = config.num_hidden_layers
    ratios = config.compress_ratios[:n]
    if n != 40 or len(ratios) != n or any(r not in (0, 1, 2) for r in ratios):
        raise ValueError("expected 40 Flash backbone ratios")
    kv, index, engram = config.kv_source_layer_ids, config.index_source_layer_ids, config.engram_layer_ids
    for ids in (kv, index, engram):
        if list(ids) != sorted(set(ids)) or not set(ids) <= set(range(n)):
            raise ValueError("invalid or duplicate layer source")
    candidate = config.candidate_source_layer_id
    if not set(kv) <= set(index) or candidate not in kv or any(not ratios[i] for i in index):
        raise ValueError("invalid source role")
    sizes = (config.candidate_topk_blocks, config.candidate_block_size, config.index_topk)
    if min(sizes) <= 0 or sizes[0] * sizes[1] < sizes[2]:
        raise ValueError("invalid candidate pool")
    roles = []
    k = s = None
    for i, ratio in enumerate(ratios):
        if not ratio:
            k = s = None
        if i in kv:
            k = i
        if i in index:
            s = i
        if ratio and (k is None or s is None or ratios[k] != ratio):
            raise ValueError(f"unbound layer or incompatible bank at {i}")
        roles.append(
            Role(
                i,
                ratio,
                k,
                s,
                i == candidate,
                s is not None and s > candidate,
                engram.index(i) if i in engram else None,
            )
        )
    return Topology(tuple(roles), candidate, *sizes)


def pack_mhc_activation(bf16, layout):
    """Pack two H32 UE8M0 exponents per int16, preserving the consumer's stride."""
    rows, h = bf16.shape
    if layout not in ("row", "col") or h % 128 or bf16.dtype != torch.bfloat16:
        raise ValueError("expected BF16 [T,H%128=0] and row or col")
    tiles = bf16.float().reshape(rows, -1, 32)
    peak = tiles.abs().amax(2).clamp_min(1e-4)
    mantissa, exponent = torch.frexp(peak / 448)
    exponent = (exponent - (mantissa == 0.5).int()).clamp(-126, 127)
    data = torch.ldexp(tiles, -exponent.unsqueeze(-1)).reshape(rows, h).to(torch.float8_e4m3fn)
    words = (exponent + 127).byte().contiguous().view(torch.int16)
    stride = (h // 64, 1) if layout == "row" else (1, 4 * ((rows + 3) // 4))
    return data, torch.empty_strided(words.shape, stride, dtype=torch.int16, device=words.device).copy_(
        words
    )


@torch.no_grad()
def shifted_mhc(
    *,
    x,
    residual,
    post_mix,
    comb_res_mix,
    shifted_prev_mix,
    fn,
    mix_scales,
    mix_bases,
    rmsnorm_weight,
    hc_mult,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_eps,
    rmsnorm_scale,
    sf_layout,
):
    """Shifted MegaMHC reference. The current norm consumes the incoming pre mix."""
    n, h = x.shape
    if hc_mult != 4 or residual.shape != (n, 4, h) or num_sinkhorn_iters < 1:
        raise ValueError("expected four residual streams and positive Sinkhorn iterations")
    combined = torch.bmm(comb_res_mix.transpose(1, 2), residual.float())
    state = (combined + post_mix * x.float()[:, None, :]).bfloat16()
    norm = (state.float() * shifted_prev_mix).sum(1).bfloat16().float()
    inv = torch.rsqrt(norm.square().mean(1, keepdim=True) + rmsnorm_eps)
    y = (norm * inv * (rmsnorm_weight.float() * rmsnorm_scale)).bfloat16()
    fp8, sf = pack_mhc_activation(y, sf_layout)
    z = state.flatten(1).float()
    projected = torch.nn.functional.linear(z, fn) * torch.rsqrt(
        z.square().mean(1, keepdim=True) + hc_norm_eps
    )
    pre, post, comb = [
        v * scale + b
        for v, scale, b in zip(
            projected.split((4, 4, 16), 1), mix_scales, mix_bases.split((4, 4, 16)), strict=True
        )
    ]
    matrix = comb.reshape(n, 4, 4).softmax(2) + sinkhorn_eps
    for step in range(num_sinkhorn_iters):
        if step:
            matrix = matrix / (matrix.sum(2, keepdim=True) + sinkhorn_eps)
        matrix = matrix / (matrix.sum(1, keepdim=True) + sinkhorn_eps)
    return dict(
        new_residual=state,
        new_prev_mix=(pre.sigmoid() + hc_pre_eps).unsqueeze(-1),
        new_post_mix=(post.sigmoid() * hc_post_scale).unsqueeze(-1),
        new_comb_res_mix=matrix,
        y_bf16=y,
        y_fp8=fp8,
        y_sf=sf,
    )


def gate_top6(logits, bias, physical_map, replicas, *, route_scale=1.5):
    """DeepGEMM MegaGate test contract for EP rank 0, excluding shared experts.

    Physical replica IDs are placement dependent. Do not mix them with the
    logical IDs used to compare routing decisions.
    """
    if logits.ndim != 2 or logits.shape[1] < 6 or logits.dtype != torch.float32:
        raise ValueError("expected FP32 gate logits for at least six experts")
    if (
        physical_map.ndim != 2
        or replicas.shape != (logits.size(1),)
        or physical_map.size(0) != logits.size(1)
    ):
        raise ValueError("bad expert placement")
    if bool(((replicas < 1) | (replicas > physical_map.size(1))).any()):
        raise ValueError("bad replica count")
    score = torch.nn.functional.softplus(logits).sqrt()
    rank = score if bias is None else score + bias
    ids = rank.topk(6, 1).indices
    values = score.gather(1, ids)
    weights = values / (values.sum(1, keepdim=True) + 1e-20) * route_scale
    token = torch.arange(logits.size(0), device=logits.device).unsqueeze(1)
    copy = (token * 23333) % replicas[ids]
    return dict(topk_idx=physical_map[ids, copy].long(), topk_weights=weights), ids
