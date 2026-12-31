"""Opt-in correctness capture at the vLLM-Ascend A5 qsmla boundary.

Run only on synthetic or authorized one-token-per-request eager decode.
Copies the *selected* packed rows to CPU, never the entire physical page pool.
The resulting page order and byte volume are unsuitable for performance tests.
"""

import torch

from .attention import DIM, TILE


def unpack_rows(payload):
    """CPU, little-endian MXFP4 E2M1 G16 or E4M3FN G32 + trailing BF16 scales."""
    if payload.device.type != "cpu" or payload.dtype != torch.uint8 or payload.ndim != 2:
        raise ValueError("need a CPU uint8 row matrix")
    if payload.shape[1] == 320:
        packed = payload[:, :256]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = lut[(codes & 7).long()].masked_fill(codes == 8, 0.0)
        values = torch.where(codes >= 8, -values, values)
        size, group = 256, 16
    elif payload.shape[1] == 544:
        values = payload[:, :512].contiguous().view(torch.float8_e4m3fn).float()
        size, group = 512, 32
    else:
        raise ValueError("unsupported payload width")
    scale = payload[:, size:].contiguous().view(torch.bfloat16).float()
    decoded = (values * scale.repeat_interleave(group, dim=1)).bfloat16()
    if not torch.isfinite(decoded).all() or (scale < 0).any():
        raise ValueError("invalid payload or scale")
    return decoded


def _logical(indices, lengths, t):
    ix = indices.detach().cpu().long()
    if ix.ndim == 3 and ix.shape[1] == 1:
        ix = ix[:, 0]
    if ix.ndim != 2 or ix.shape[0] != t or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer [T,K] or [T,1,K] logical positions")
    if lengths is None:
        return ix
    lengths = lengths.detach().cpu().long().reshape(-1)
    if lengths.shape != (t,) or (lengths < 0).any() or (lengths > ix.shape[1]).any():
        raise ValueError("invalid topk lengths")
    return ix.masked_fill(torch.arange(ix.shape[1])[None, :] >= lengths[:, None], -1)


def _selected(cache, table, visible, ix, width):
    if (
        cache.ndim != 4
        or cache.shape[2:] != (1, width)
        or cache.element_size() != 1
        or min(cache.shape[:2]) <= 0
        or cache.stride(-1) != 1
        or cache.stride(1) != width
    ):
        raise ValueError("capture requires dense rows of the exact MX cache width")
    page = cache.shape[1]
    t = ix.shape[0]
    table = table[:t].detach().cpu().long()
    visible = visible[:t].detach().cpu().long().reshape(-1)
    if table.ndim != 2 or table.shape[0] != t or not table.shape[1] or visible.shape != (t,):
        raise ValueError("missing per-query block table or lengths")
    live = (ix >= 0) & (ix < visible[:, None])
    logical = ix.masked_fill(~live, 0)
    if (logical // page >= table.shape[1]).any():
        raise ValueError("short block table")
    block = table.gather(1, logical // page)
    if (live & ((block < 0) | (block >= cache.shape[0]))).any():
        raise ValueError("unallocated live block")
    # Compact each bank independently. Preserve repetitions in the selection.
    physical = (block * page + logical % page)[live]
    ids, inv = torch.unique(physical, sorted=True, return_inverse=True)
    slots = torch.full_like(ix, -1, dtype=torch.int32)
    slots[live] = inv.int()
    rows = torch.zeros(max(TILE, ((ids.numel() + TILE - 1) // TILE) * TILE), DIM, dtype=torch.bfloat16)
    if ids.numel():
        b, r = (ids // page).to(cache.device), (ids % page).to(cache.device)
        raw = cache.detach().view(torch.uint8)[b, r, 0].cpu()
        rows[: ids.numel()] = unpack_rows(raw)
    return rows.view(-1, TILE, 1, DIM), slots


@torch.no_grad()
def capture_qsmla(
    q,
    ori_kv,
    cmp_kv,
    metadata,
    ori_indices,
    ori_lengths,
    cmp_indices,
    cmp_lengths,
    sinks,
    softmax_scale,
    output,
):
    """Call after mixed_quant_sparse_flash_mla with its resolved indices, outside graph capture."""
    if q.ndim != 3 or q.dtype != torch.bfloat16 or q.shape[2] != DIM or output.shape != q.shape:
        raise ValueError("expected TND BF16 Q and matching output")
    t = q.shape[0]
    starts = metadata.swa.query_start_loc.detach().cpu().long()
    if not torch.equal(starts, torch.arange(t + 1)):
        raise ValueError("only one real query per request, no graph padding or MTP")
    if cmp_kv is None or cmp_indices is None or metadata.attention.cache_seq_lens is None:
        raise ValueError("capture needs both caches and causal compressed lengths")
    win = _logical(ori_indices, ori_lengths, t)
    if win.shape[1] > TILE:
        raise ValueError("SWA width exceeds 128")
    win = torch.nn.functional.pad(win, (0, TILE - win.shape[1]), value=-1)
    cmp = _logical(cmp_indices, cmp_lengths, t)
    w, wi = _selected(ori_kv, metadata.swa.block_table, metadata.swa.seq_lens, win, 544)
    c, ci = _selected(cmp_kv, metadata.attention.block_table, metadata.attention.cache_seq_lens, cmp, 320)
    prefix = torch.nn.functional.pad(ci[:, :TILE], (0, max(0, TILE - ci.shape[1])), value=-1)
    slots = torch.cat([prefix, wi, ci[:, TILE:]], dim=1)
    slots = torch.nn.functional.pad(slots, (0, (-slots.shape[1]) % (2 * TILE)), value=-1)
    return dict(
        q=q.detach().cpu().clone(),
        swa=w,
        compressed=c,
        slots=slots,
        sink=sinks.detach().cpu().float().reshape(-1).clone(),
        scale=float(softmax_scale),
        expected=output.detach().cpu().float().clone(),
        correctness_only=True,
    )
