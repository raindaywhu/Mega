"""One input contract for CANN MQSMLA mode 4 and Mega. No timing here."""

from dataclasses import dataclass

import torch

from .attention import DEFAULT_SCALE, DIM, TILE, PagedAttention, dense_reference, materialize, resolve_slots
from .replay import unpack_rows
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


def fixture_bytes(x, width):
    """Deterministic legal wire-format data for CPU tests / explicit CANN-only diagnostics.

    Not an emulation of production rounding. Never silently used instead of the NPU writer.
    """
    fp4 = width == 320
    grouped = x.float().reshape(x.size(0), -1, 16 if fp4 else 32)
    scale = 2.0 ** torch.ceil(torch.log2(grouped.abs().amax(-1).clamp_min(1.0e-6) / (6 if fp4 else 448)))
    val = (grouped / scale[..., None]).flatten(1)
    if fp4:
        # E2M1 midpoints. Ties are immaterial for these synthetic bytes.
        code = torch.bucketize(val.abs(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])).byte()
        code |= (val < 0).byte() << 3
        packed = code[:, ::2] | (code[:, 1::2] << 4)
    else:
        packed = val.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat((packed, scale.bfloat16().view(torch.uint8)), 1)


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
        cache.view(-1, side.width).index_copy_(0, phys.to(device), fixture_bytes(x, side.width).to(device))
    # Read the bytes actually written and decode independently on CPU for the oracle.
    raw = cache.view(-1, side.width).index_select(0, phys.to(device)).cpu()
    decoded = unpack_rows(raw)
    if decoded.abs().sum() == 0 or not torch.isfinite(decoded).all():
        raise ValueError("invalid or empty packed rows")
    rel = float((decoded.float() - x.float()).norm() / x.float().norm().clamp_min(1e-8))
    if rel > (0.30 if side.width == 320 else 0.06):
        raise ValueError(f"unexpected KV format or scales: relative L2={rel:.6g}")
    return cache, decoded, rel


def physical_slots(w, c):
    """Compressed tile 0, SWA, then the remaining compressed tiles and padding."""
    return (
        torch.nn.functional.pad(torch.cat((c[:, :TILE], w, c[:, TILE:]), 1), (0, TILE), value=-1)
        .int()
        .contiguous()
    )


def oracle(q, sink, win, cmp, dw, dc):
    def expand(bank, values):
        out = torch.zeros(*bank.ids.shape, DIM, dtype=torch.bfloat16)
        out[bank.ids >= 0] = values
        return out

    # Deliberately use native ORI then CMP order, independent of Mega's tile order.
    kv = torch.cat((expand(win, dw), expand(cmp, dc)), 1)
    mask = torch.cat((win.ids >= 0, cmp.ids >= 0), 1).float()
    return dense_reference(q, kv, mask, sink)


def bf16_bank(bank, values, device):
    out = torch.zeros((bank.pages, TILE, 1, DIM), dtype=torch.bfloat16, device=device)
    live = bank.ids >= 0
    dst = bank.physical()[live].long().to(device)
    out.view(-1, DIM).index_copy_(0, dst, values.to(device))
    return out


class Bridge:
    """Time the current unfused packed -> BF16 -> Mega -> BF16 path.

    All slot translation, gathers, scales, compact copies and the cast are in
    the call. Only fixed-shape workspace, offsets and codebooks are persistent.
    """

    def __init__(self, q, sink, kw, plan):
        self.kw, self.plan = kw, plan
        t = q.shape[0]
        d = q.device
        self.w = torch.empty(t, TILE, 1, DIM, device=d, dtype=torch.bfloat16)
        self.c = torch.empty(t * 4, TILE, 1, DIM, device=d, dtype=torch.bfloat16)
        self.slots = torch.empty(t, 6 * TILE, device=d, dtype=torch.int32)
        self.src = {}
        for name, n in (("ori", TILE), ("cmp", TOPK)):
            local = torch.arange(t * n, dtype=torch.int32).reshape(t, n)
            self.src[name] = (local.to(d), torch.arange(n, dtype=torch.int32, device=d)[None, :])
        u = torch.arange(256, dtype=torch.uint8)
        f4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        self.luts = {
            "ori": u.view(torch.float8_e4m3fn).float().bfloat16().to(d),
            "cmp": torch.stack((f4[(u & 15).long()], f4[(u >> 4).long()]), dim=1).bfloat16().to(d),
        }
        self.op = PagedAttention(
            q, self.c, self.w, self.slots, sink, group_heads=32, host_test=d.type == "cpu"
        )

    def read(self, name, dst):
        kw = self.kw
        idx = kw[name + "_sparse_indices"][:, 0]
        table = kw[name + "_block_table"]
        rows = kw[name + "_kv"]
        positions, cols = self.src[name]
        visible = (
            (cols < kw[name + "_topk_length"]) & (idx >= 0) & (idx < kw["seqused_" + name + "_kv"][:, None])
        )
        ids = idx.masked_fill(~visible, 0)
        block = table.gather(1, (ids // TILE).long())
        phys = (block * TILE + ids % TILE).reshape(-1).long()
        raw = rows.view(-1, rows.size(-1)).index_select(0, phys)
        size, group = (512, 32) if name == "ori" else (256, 16)
        codes = raw[:, :size].reshape(-1).long()
        val = self.luts[name].index_select(0, codes).reshape(-1, DIM // group, group)
        scales = raw[:, size:].contiguous().view(torch.bfloat16)
        dst.view(-1, DIM).copy_((val * scales[:, :, None]).reshape(-1, DIM))
        return positions.masked_fill(~visible, -1)

    def __call__(self):
        w = self.read("ori", self.w)
        c = self.read("cmp", self.c)
        self.slots.copy_(physical_slots(w, c))
        return self.op.enqueue(self.plan).bfloat16()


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
            bf16_bank(cmp, dc, device),
            bf16_bank(win, dw, device),
            physical_slots(win.physical(), cmp.physical()).to(device),
            kw["sinks"],
            group_heads=32,
            host_test=device == "cpu",
        )
    return kw, gold, core, dict(ori=rw, cmp=rc)


def original_check(original, device):
    kv, valid = materialize(original["compressed"], original["swa"], original["slots"])
    gold = dense_reference(original["q"], kv, valid, original["sink"])
    op = PagedAttention(
        **{k: v.to(device) if torch.is_tensor(v) else v for k, v in original.items()},
        group_heads=32,
        host_test=device == "cpu",
    )
    return op, gold
