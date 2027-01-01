"""Selected-KV adapter, two independent numerical oracles and a checked launch ABI."""

import ctypes
import math
from pathlib import Path

import torch

DIM, TILE, HEADS = 512, 128, 8
STATE = HEADS * (DIM + 16)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCALE = DIM**-0.5
MAX_ROUNDS = 1024


def resident_block_limit(props):
    """Max co-resident 1C2V blocks for a __mix__(1,2) launch.

    Each block needs one cube core and two vector cores. The runtime does not
    wave-schedule a __schedmode__(1) mix launch, so launching more blocks than
    this stalls the task until it times out (aicore timeout / no available
    cores). Returns None when the properties do not expose core counts.
    """
    cube = getattr(props, "cube_core_num", None)
    vector = getattr(props, "vector_core_num", None)
    if cube is None or vector is None:
        return None
    return min(int(cube), int(vector) // 2)


def pack_selected(selected, valid):
    """Selected rows [T,S,512] in paired tiles. Positive mask means visible."""
    if (
        selected.ndim != 3
        or selected.shape[-1] != DIM
        or selected.dtype != torch.bfloat16
        or valid.shape != selected.shape[:2]
        or valid.dtype != torch.bool
        or valid.device != selected.device
    ):
        raise ValueError("expected BF16 [tokens, rows, 512] and bool [tokens, rows]")
    tokens, rows = selected.shape[:2]
    rounds = max(1, (rows + 2 * TILE - 1) // (2 * TILE))
    if rounds > MAX_ROUNDS or tokens < 1:
        raise ValueError("invalid number of tokens or selected rows")
    padded = rounds * 2 * TILE
    kv = selected.new_zeros((tokens, padded, DIM))
    mask = torch.zeros((tokens, padded), dtype=torch.float32, device=selected.device)
    if rows:
        # Never pass NaN padding into Cube; even 0 * NaN would corrupt PV.
        kv[:, :rows] = torch.where(valid.unsqueeze(-1), selected, 0.0)
        mask[:, :rows] = valid.float()
    return kv, mask


def _packed(cache):
    return (
        cache.ndim == 4
        and cache.shape[2] == 1
        and cache.shape[3] in (288, 320, 528, 544)
        and cache.dtype == torch.uint8
    )


def _map_slots(cache, table, logical, lengths):
    # BF16 PA_BBND with one shared KV head, or raw MXFP packed rows.
    t = logical.shape[0]
    if (
        cache.ndim != 4
        or not (_packed(cache) or cache.shape[2:] == (1, DIM))
        or not (_packed(cache) or cache.dtype == torch.bfloat16)
        or min(cache.shape[:2]) <= 0
        or table.ndim != 2
        or table.shape[0] != t
        or not table.shape[1]
        or logical.ndim != 2
        or lengths.shape != (t,)
        or any(
            v.device != cache.device or v.dtype not in (torch.int32, torch.int64)
            for v in (table, logical, lengths)
        )
    ):
        raise ValueError("expected BF16 pages, integer tables, logical positions and lengths per row")
    page = cache.shape[1]
    pos = logical.long()
    block = torch.div(pos.clamp_min(0), page, rounding_mode="floor")
    physical = table.long().gather(1, block.clamp_max(table.shape[1] - 1))
    valid = (pos >= 0) & (pos < lengths[:, None]) & (block < table.shape[1])
    valid = valid & (physical >= 0) & (physical < cache.shape[0])
    offset = physical.clamp(0, cache.shape[0] - 1) * page + pos.remainder(page)
    stride = cache.shape[3] if _packed(cache) else DIM
    if cache.numel() // stride > 2**31 - 1:
        raise ValueError("int32 slot capacity exceeded")
    return offset.masked_fill(~valid, -1).int()


def resolve_slots(
    swa,
    swa_table,
    seq_lens,
    compressed,
    cmp_table,
    cmp_lens,
    logical_indices,
    *,
    window=128,
    topk_lengths=None,
):
    """BF16 PA_BBND replay. One query per row. Visible lengths include current token.

    Caller owns causal filtering and any deduplication between banks. Indices
    must be logical positions within compressed history, never physical slots.
    Invalid ids and unallocated pages are masked. No packed C8 reinterpretation.
    """
    if logical_indices.ndim == 3 and logical_indices.shape[1] == 1:
        logical_indices = logical_indices[:, 0]
    if (
        window != TILE
        or logical_indices.ndim != 2
        or logical_indices.shape[0] != seq_lens.numel()
        or logical_indices.shape[1] > (2 * MAX_ROUNDS - 1) * TILE
        or swa.device != compressed.device
    ):
        raise ValueError("require 128-token window and per-query compressed indices")
    if topk_lengths is not None and (
        topk_lengths.shape != seq_lens.shape
        or topk_lengths.dtype not in (torch.int32, torch.int64)
        or topk_lengths.device != seq_lens.device
    ):
        raise ValueError("invalid topk_lengths")
    win_pos = seq_lens.long()[:, None] - window + torch.arange(window, device=swa.device)
    w = _map_slots(swa, swa_table, win_pos, seq_lens)
    c = _map_slots(compressed, cmp_table, logical_indices, cmp_lens)
    if topk_lengths is not None:
        c = c.masked_fill(torch.arange(c.shape[1], device=swa.device)[None, :] >= topk_lengths[:, None], -1)
    # Tile 0 is compressed and tile 1 is SWA, including when either is empty.
    split = min(c.shape[1], TILE)
    c0 = torch.nn.functional.pad(c[:, :split], (0, TILE - split), value=-1)
    ids = torch.cat((c0, w, c[:, split:]), 1)
    return torch.nn.functional.pad(ids, (0, (-ids.shape[1]) % (2 * TILE)), value=-1).contiguous()


def materialize(compressed, swa, slots):
    """CPU/eager gather for diagnostics only. PagedAttention never calls this."""
    if _packed(compressed) or _packed(swa):
        from .quant import materialize_packed

        return pack_selected(*materialize_packed(compressed, swa, slots))
    ids = slots.long()

    def read(cache, index):
        rows = cache.view(-1, DIM)
        valid = (index >= 0) & (index < rows.shape[0])
        x = rows.index_select(0, index.clamp(0, rows.shape[0] - 1).reshape(-1))
        return x.view(*index.shape, DIM), valid

    values, mask = read(compressed, ids)
    values[:, TILE : 2 * TILE], mask[:, TILE : 2 * TILE] = read(swa, ids[:, TILE : 2 * TILE])
    return pack_selected(values, mask)


def prepare_decode(swa, swa_table, seq_lens, compressed, cmp_table, cmp_lens, logical_indices, **kwargs):
    """Compatibility path to the pre-gathered control kernel."""
    slots = resolve_slots(
        swa, swa_table, seq_lens, compressed, cmp_table, cmp_lens, logical_indices, **kwargs
    )
    return materialize(compressed, swa, slots)


def dense_reference(q, kv, mask, sink, scale=DEFAULT_SCALE):
    """One FP32 softmax across selected rows and exactly one zero-value sink."""
    scores = (q.float() @ kv.float().transpose(1, 2)) * scale
    scores = scores.masked_fill(~(mask[:, None, :] > 0), -torch.inf)
    logits = torch.cat((scores, sink[None, :, None].expand(q.shape[0], -1, -1)), dim=-1)
    return torch.softmax(logits, -1)[..., :-1] @ kv.float()


def tiled_reference(q, kv, mask, sink, scale=DEFAULT_SCALE, *, serial_dot=False):
    """Exact arithmetic contract of the tile approximation, via a global rescaling."""
    t, _h, _ = q.shape
    tiles = kv.float().reshape(t, -1, TILE, DIM)
    if serial_dot:
        # Match the functional host harness' increasing-K reduction. Changes
        # of a few FP32 ulps can cross a BF16 rounding midpoint in exp(score).
        qf = q.float()
        dots = torch.zeros((t, q.shape[1], tiles.shape[1], TILE), device=q.device, dtype=torch.float32)
        for k in range(DIM):
            dots.add_(qf[:, :, None, None, k] * tiles[:, None, :, :, k])
        logits = dots * scale
    else:
        logits = torch.einsum("thd,tbnd->thbn", q.float(), tiles) * scale
    keep = (mask > 0).view(t, 1, -1, TILE)
    logits = logits.masked_fill(~keep, -1.0e30)
    peak = logits.amax(-1)
    p = (logits - peak.unsqueeze(-1)).exp().masked_fill(~keep, 0)
    # The numerator alone uses round-to-nearest-even BF16 tile weights.
    values = torch.einsum("thbn,tbnd->thbd", p.bfloat16().float(), tiles)
    m = torch.maximum(peak.amax(-1), sink[None, :])
    weights = (peak - m.unsqueeze(-1)).exp()
    denom = (weights * p.sum(-1)).sum(-1) + (sink[None, :] - m).exp()
    return (weights.unsqueeze(-1) * values).sum(-2) / denom.unsqueeze(-1)


def packed_geometry(cache):
    """The logical page size and byte pitch are independent in a shared KV pool."""
    if not _packed(cache):
        raise ValueError("expected packed KV")
    _, page, _, width = cache.shape
    pitch = cache.stride(0)
    if (
        page not in (64, 128)
        or cache.stride(-1) != 1
        or cache.stride(1) != width
        or not page * width <= pitch <= 2**63 - 1
        or pitch % 32
    ):
        raise ValueError("unsupported packed page stride")
    return page, pitch


class _Binding:
    def bind(self, tensors, dtypes, scale, host_test, library, group_heads=HEADS, persistent=False):
        q = tensors[0]
        if q.ndim != 3 or q.shape[-1] != DIM or q.shape[1] % group_heads or not q.shape[1]:
            raise ValueError(f"Q must be [T,H,512], H a positive multiple of {group_heads}")
        t, h, _ = q.shape
        self.group_heads = group_heads
        self.groups = h // group_heads
        self.teams = t * self.groups
        if not 1 <= self.teams <= 65535 or not math.isfinite(scale) or not 1e-10 <= scale <= 1e4:
            raise ValueError("invalid team count or scale")
        self.device = q.device
        if self.device.type != ("cpu" if host_test else "npu"):
            raise ValueError("device mismatch; CPU simulation requires host_test=True")
        for i, (x, dtype) in enumerate(zip(tensors, dtypes, strict=True)):
            paged = persistent and i in (1, 2) and _packed(x)
            if paged:
                packed_geometry(x)
            if (
                x.device != self.device
                or x.dtype != dtype
                or x.layout != torch.strided
                or (not paged and not x.is_contiguous())
                or x.requires_grad
                or x.data_ptr() % 32
            ):
                raise ValueError(
                    "need contiguous aligned inference tensors on one device with correct dtype"
                )
        if not host_test:
            import torch_npu

            if torch.npu.current_device() != self.device.index:
                raise ValueError("set the active NPU device before binding")
            if any(torch_npu.get_npu_format(x) not in (0, 2) for x in tensors):
                raise ValueError("only dense ND/NCHW storage supported")
            props = torch.npu.get_device_properties(self.device.index)
            limit = resident_block_limit(props)
            if persistent:
                self.blocks = self.teams if limit is None else min(self.teams, limit)
            else:
                self.blocks = self.teams
                if limit is not None and self.teams > limit:
                    raise ValueError(
                        f"teams={self.teams} (tokens x head groups) exceeds the {limit} co-resident "
                        f"1C2V blocks of {getattr(props, 'name', 'this NPU')}; this launch cannot "
                        "schedule more blocks than cores, so reduce tokens or raise group_heads"
                    )
        else:
            # Two simulated clusters exercise the persistent team loop on CPU.
            self.blocks = min(self.teams, 2) if persistent else self.teams
        self.host_test = host_test
        self.stream = None if host_test else torch.npu.current_stream().npu_stream
        self.inputs = tensors
        self.out = torch.empty(q.shape, dtype=torch.float32, device=self.device)
        path = library or ROOT / "build" / ("host.so" if host_test else "mega.so")
        self.lib = ctypes.CDLL(str(path))
        self.scale = float(scale)
        self.bound = (*tensors, self.out)
        self.pointers = tuple(x.data_ptr() for x in self.bound)
        self.layout = tuple((x.shape, x.stride(), x.dtype) for x in self.bound)

    def check(self):
        if not self.host_test and (
            torch.npu.current_device() != self.device.index
            or torch.npu.current_stream().npu_stream != self.stream
        ):
            raise RuntimeError("device or stream changed; rebind on the new stream")
        for x, ptr, layout in zip(self.bound, self.pointers, self.layout, strict=True):
            if x.data_ptr() != ptr or (x.shape, x.stride(), x.dtype) != layout:
                raise RuntimeError("buffer changed after binding; rebind before launching")


class PagedAttention(_Binding):
    """One mixed launch. Slot tile 1 addresses SWA, all other tiles address compressed KV."""

    plans = ("serial", "paired", "lookahead", "streamed", "pingpong")

    def __init__(
        self,
        q,
        compressed,
        swa,
        slots,
        sink,
        *,
        group_heads=HEADS,
        scale=DEFAULT_SCALE,
        host_test=False,
        library=None,
    ):
        if (
            q.ndim != 3
            or sink.shape != (q.shape[1],)
            or slots.ndim != 2
            or slots.shape[0] != q.shape[0]
            or slots.shape[1] % (2 * TILE)
            or not 1 <= slots.shape[1] // (2 * TILE) <= MAX_ROUNDS
        ):
            raise ValueError("need [T,H,512] queries, [H] sinks and [T,256*R] physical slots")
        if type(group_heads) is not int or group_heads not in (8, 16, 32, 64):
            raise ValueError("group_heads must be 8, 16, 32 or 64")
        for bank in (compressed, swa):
            packed = _packed(bank)
            stride = bank.shape[3] if packed else DIM
            if (
                bank.ndim != 4
                or not (packed or bank.shape[2:] == (1, DIM))
                or not (packed or bank.dtype == torch.bfloat16)
                or not 1 <= bank.numel() // stride <= 2**31 - 1
            ):
                raise ValueError("need BF16 PA_BBND or packed MXFP pages with one shared head")
        packed_in = _packed(compressed) or _packed(swa)
        if packed_in and not (_packed(compressed) and _packed(swa)):
            raise ValueError("both paged banks must be packed MXFP rows")
        native_packed = packed_in and not host_test
        if packed_in:
            geometry = (*packed_geometry(compressed), *packed_geometry(swa))
        if packed_in and host_test:
            from .quant import dequant_pages

            compressed = dequant_pages(compressed, compressed.shape[3])
            swa = dequant_pages(swa, swa.shape[3])
        self.pad = q.new_zeros((DIM,))
        self.bind(
            (q, compressed, swa, slots, sink, self.pad),
            (
                torch.bfloat16,
                torch.uint8 if native_packed else torch.bfloat16,
                torch.uint8 if native_packed else torch.bfloat16,
                torch.int32,
                torch.float32,
                torch.bfloat16,
            ),
            scale,
            host_test,
            library,
            group_heads,
            True,
        )
        self.packed_widths = None
        if native_packed:
            self.launch = self.lib.mega_paged_q_v2
            self.launch.restype = ctypes.c_int
            self.launch.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_uint] * 6
                + [ctypes.c_float]
                + [ctypes.c_uint] * 4
                + [ctypes.c_uint, ctypes.c_uint64] * 2
                + [ctypes.c_uint]
                + [ctypes.c_void_p]
            )
            self.packed_widths = (compressed.shape[3], swa.shape[3])
            self.packed_geometry = geometry
            self.arguments = (
                *self.pointers,
                self.teams,
                self.blocks,
                self.groups,
                slots.shape[1] // TILE,
                compressed.numel() // compressed.shape[3],
                swa.numel() // swa.shape[3],
                self.scale,
            )
        else:
            self.launch = self.lib.mega_paged
            self.launch.restype = ctypes.c_int
            self.launch.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_uint] * 6
                + [ctypes.c_float]
                + [ctypes.c_uint] * 3
                + [ctypes.c_void_p]
            )
            self.arguments = (
                *self.pointers,
                self.teams,
                self.blocks,
                self.groups,
                slots.shape[1] // TILE,
                compressed.numel() // DIM,
                swa.numel() // DIM,
                self.scale,
            )

    def enqueue(self, plan="lookahead", *, repeat=1):
        """One submission by default. Native repetition is for measurement only."""
        self.check()
        if type(repeat) is not int or not 1 <= repeat <= 10000:
            raise ValueError("repeat must be in [1, 10000]")
        if self.packed_widths is None:
            rc = self.launch(*self.arguments, self.plans.index(plan), self.group_heads, repeat, self.stream)
        else:
            rc = self.launch(
                *self.arguments,
                self.plans.index(plan),
                self.group_heads,
                *self.packed_widths,
                *self.packed_geometry,
                repeat,
                self.stream,
            )
        if rc:
            raise RuntimeError(f"mega_paged rc={rc}: 1 arguments, 2 host protocol, 3 leftover event")
        return self.out


class DualBank(_Binding):
    """Bind buffers once; enqueue() overwrites an internal FP32 output.

    The caller must keep this object alive and reuse it only on the current
    stream used for construction. Do not share an instance between requests.
    """

    def __init__(self, q, kv, mask, sink, *, scale=DEFAULT_SCALE, host_test=False, library=None):
        if q.ndim != 3:
            raise ValueError("invalid Q")
        t, h, _ = q.shape
        if (
            kv.ndim != 3
            or kv.shape[0] != t
            or kv.shape[-1] != DIM
            or kv.shape[1] % (2 * TILE)
            or not 1 <= kv.shape[1] // (2 * TILE) <= MAX_ROUNDS
            or mask.shape != kv.shape[:2]
            or sink.shape != (h,)
        ):
            raise ValueError("expected KV [T,256*R,512], mask [T,256*R], sink [H]")
        self.bind(
            (q, kv, mask, sink),
            (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32),
            scale,
            host_test,
            library,
        )
        self.scratch = torch.empty((self.teams, STATE), dtype=torch.float32, device=self.device)
        self.launch = self.lib.mega_v41
        self.launch.restype = ctypes.c_int
        self.launch.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_uint] * 3 + [ctypes.c_float, ctypes.c_uint, ctypes.c_void_p]
        )
        self.scale = float(scale)
        self.rounds = kv.shape[1] // (2 * TILE)

    def enqueue(self, overlap=True):
        self.check()
        ptrs = [x.data_ptr() for x in (*self.inputs, self.scratch, self.out)]
        rc = self.launch(
            *ptrs, self.teams, self.groups, self.rounds, self.scale, int(bool(overlap)), self.stream
        )
        if rc:
            raise RuntimeError(f"mega_v41 rc={rc}: 1 arguments, 2 host protocol, 3 leftover event")
        return self.out
