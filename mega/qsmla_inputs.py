"""One input contract for CANN MQSMLA mode 4 and Mega. No timing here."""

from dataclasses import dataclass

import torch

from .attention import DEFAULT_SCALE, DIM, TILE, PagedAttention, dense_reference, resolve_slots
from .packed_decode import physical_slots
from .quant import quantize_rows, unpack_rows
from .verify import synthetic_inputs

# The 950DT vLLM route uses 128 SWA rows and 512 compressed logical indices.
TOPK = 512
HEADS = 64


@dataclass
class Side:
    ids: torch.Tensor  # CPU logical positions, -1 padding
    length: torch.Tensor  # number of visible KV rows
    table: torch.Tensor  # logical page -> physical page
    payload: torch.Tensor  # CPU BF16 source per selected position
    width: int  # packed bytes per physical row
    pages: int

    def physical(self):
        ix = self.ids.long()
        page = self.table.long().gather(1, ix.clamp_min(0) // TILE)
        return (page * TILE + ix % TILE).masked_fill(ix < 0, -1).int()

    def tensors(self, device):
        valid = self.ids >= 0
        counts = valid.sum(1, dtype=torch.int32)[:, None].contiguous()
        if not torch.equal(valid, torch.arange(self.ids.size(1))[None, :] < counts):
            raise ValueError("native sparse ids must be left aligned")
        if (self.ids >= self.length[:, None]).any():
            raise ValueError("logical row exceeds visible length")
        return tuple(
            x.to(device).contiguous() for x in (self.ids[:, None], counts, self.table, self.length)
        )


def inputs(case, batch, seed, history=131072):
    """Reuse the original round-4 RNG sequence and the same page permutations.

    long2 scatters the same selected payloads over history/2 compressed rows.
    Only the last two SWA pages per request need backing in this decode case.
    """
    if case not in ("r4", "full", "long2") or batch < 1:
        raise ValueError("bad case or batch")
    values = synthetic_inputs(batch, HEADS, TOPK, seed, full=case != "r4")
    q, sink, w, wt, wl, c, ct, cl, ci = values
    original = dict(
        q=q,
        sink=sink,
        compressed=c,
        swa=w,
        slots=resolve_slots(w, wt, wl, c, ct, cl, ci),
        scale=DEFAULT_SCALE,
    )
    length = wl.clamp_max(TILE)
    j = torch.arange(TILE, dtype=torch.int32)[None, :]
    wi = ((wl - length)[:, None] + j).masked_fill(j >= length[:, None], -1)

    def side(ix, lens, table, cache, width):
        bank = Side(ix, lens, table, None, width, cache.size(0))
        phys = bank.physical()
        bank.payload = cache.view(-1, DIM)[phys.clamp_min(0).long()].contiguous()
        return bank

    win = side(wi, wl, wt, w, 544)
    cmp = side(ci, cl, ct, c, 320)
    if case == "long2":
        if history not in (131072, 262144):
            raise ValueError("long2 requires history 131072 or 262144")
        orig_pages = history // TILE
        pages = orig_pages // 2
        g = torch.Generator().manual_seed(seed + 7)
        cmp.pages = batch * pages
        cmp.table = torch.randperm(cmp.pages, generator=g).int().view(batch, pages)
        cmp.length = torch.full_like(cl, history // 2)
        cmp.ids = torch.stack(
            [torch.randperm(history // 2, generator=g)[:TOPK] for _ in range(batch)]
        ).int()
        win.length = torch.full_like(wl, history)
        win.ids = (j + history - TILE).expand(batch, -1).contiguous()
        win.table = torch.zeros(batch, orig_pages, dtype=torch.int32)
        win.table[:, -2:] = wt
        original = None
    return q, sink, win, cmp, original


def writer(cache, x, slots, width):
    """Mirror vllm_ascend.models.deepseek_v41.mixed_quant_attention.write_attention_cache."""
    fp4 = width == 320
    torch.ops._C_ascend.kv_compress_epilog_v2(
        cache if fp4 else cache.view(torch.float8_e4m3fn),
        x.contiguous(),
        slots.contiguous(),
        quant_group_size=16 if fp4 else 32,
        quant_mode="mxfp4_bf16" if fp4 else "mxfp8_bf16",
        round_scale=True,
        x_scale=1.0,
    )


def pack(side, device, use_writer):
    live = side.ids >= 0
    phys = side.physical()[live].long()
    if phys.unique().numel() != phys.numel():
        raise ValueError("benchmark expects unique physical writes")
    cache = torch.zeros(side.pages, TILE, 1, side.width, dtype=torch.uint8, device=device)
    x = side.payload[live]
    if use_writer:
        writer(cache, x.to(device), phys.to(device), side.width)
    else:
        cache.view(-1, side.width).index_copy_(0, phys.to(device), quantize_rows(x, side.width).to(device))
    # Read the bytes actually written and decode independently on CPU for the oracle.
    raw = cache.view(-1, side.width).index_select(0, phys.to(device)).cpu()
    decoded = unpack_rows(raw)
    if decoded.abs().sum() == 0 or not torch.isfinite(decoded).all():
        raise ValueError("invalid or empty packed rows")
    rel = float((decoded.float() - x.float()).norm() / x.float().norm().clamp_min(1e-8))
    if rel > (0.30 if side.width in (288, 320) else 0.06):
        raise ValueError(f"unexpected KV format or scales: relative L2={rel:.6g}")
    return cache, decoded, rel


def oracle(q, sink, win, cmp, dw, dc):
    def expand(bank, values):
        out = torch.zeros(*bank.ids.shape, DIM, dtype=torch.bfloat16)
        out[bank.ids >= 0] = values
        return out

    # Deliberately use native ORI then CMP order, independent of Mega's tile order.
    kv = torch.cat((expand(win, dw), expand(cmp, dc)), 1)
    mask = torch.cat((win.ids >= 0, cmp.ids >= 0), 1).float()
    return dense_reference(q, kv, mask, sink)


def prepare(q, sink, win, cmp, device, use_writer, need_core):
    w, dw, rw = pack(win, device, use_writer)
    c, dc, rc = pack(cmp, device, use_writer)
    wi, wn, wt, wl = win.tensors(device)
    ci, cn, ct, cl = cmp.tensors(device)
    gold = oracle(q, sink, win, cmp, dw, dc)
    kw = dict(
        ori_kv=w,
        cmp_kv=c,
        ori_sparse_indices=wi,
        cmp_sparse_indices=ci,
        ori_block_table=wt,
        cmp_block_table=ct,
        seqused_ori_kv=wl,
        seqused_cmp_kv=cl,
        ori_topk_length=wn,
        cmp_topk_length=cn,
        sinks=sink.to(device),
        cu_seqlens_q=torch.arange(q.size(0) + 1, dtype=torch.int32, device=device),
        softmax_scale=DEFAULT_SCALE,
        layout_q="TND",
        layout_kv="PA_BBND",
        return_softmax_lse=False,
    )
    core = None
    if need_core:
        core = PagedAttention(
            q.to(device),
            c,
            w,
            physical_slots(win.physical(), cmp.physical()).to(device),
            kw["sinks"],
            group_heads=64,
            host_test=device == "cpu",
        )
    return kw, gold, core, dict(ori=rw, cmp=rc)
