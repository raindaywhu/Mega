"""One query per request. CANN or FlashMLA packed KV, explicit logical indices and BF16 output.

This is the QSMLA part of a layer, not a vLLM plugin. All operands remain bound
to their original storage and stream. Update data in-place or rebind. Host
validation uses PagedAttention's decoded CPU snapshot of the two page pools.
"""

import torch

from .attention import DIM, TILE, PagedAttention, _map_slots


def physical_slots(w, c):
    """CMP0, ORI, CMP1..3 and one empty tile for the existing paired ABI."""
    return torch.nn.functional.pad(torch.cat((c[:, :TILE], w, c[:, TILE:]), 1), (0, TILE), value=-1)


class PackedDecode:
    """Map original pages. Reuse an explicit long-slot map only within a validated epoch."""

    def __init__(self, q, kw, plan="pingpong"):
        t = q.size(0)
        if q.shape != (t, 64, DIM) or plan not in PagedAttention.plans:
            raise ValueError("need [T,64,512] queries and a paged plan")
        if kw["layout_q"] != "TND" or kw["layout_kv"] != "PA_BBND" or kw["return_softmax_lse"]:
            raise ValueError("require TND / PA_BBND with LSE disabled")
        # No device reads in the call. The fixed-shape caller must supply
        # cu_seqlens_q=[0,1,...,T] (no graph padding, no speculative rows).
        if kw["cu_seqlens_q"].shape != (t + 1,):
            raise ValueError("only one query per request")
        self.sources = []
        if any(kw[name].ndim != 4 for name in ("cmp_kv", "ori_kv")):
            raise ValueError("expected PA_BBND pages")
        widths = (kw["cmp_kv"].shape[-1], kw["ori_kv"].shape[-1])
        if widths not in ((320, 544), (288, 528)):
            raise ValueError("mixed or unsupported cmp/ori KV formats")
        self.format = "flashmla" if widths == (288, 528) else "cann"
        for bank, k, width in (("ori", TILE, widths[1]), ("cmp", 512, widths[0])):
            cache = kw[bank + "_kv"]
            ids = kw[bank + "_sparse_indices"]
            lengths = kw["seqused_" + bank + "_kv"]
            counts = kw[bank + "_topk_length"]
            table = kw[bank + "_block_table"]
            if (
                cache.ndim != 4
                or cache.shape[1] not in ((64, 128) if bank == "cmp" else (128,))
                or cache.shape[2:] != (1, width)
                or cache.dtype != torch.uint8
                or ids.shape != (t, 1, k)
                or lengths.shape != (t,)
                or counts.shape != (t, 1)
                or table.ndim != 2
                or table.size(0) != t
                or table.size(1) < 1
                or any(
                    x.device != q.device or x.dtype != torch.int32 for x in (ids, lengths, counts, table)
                )
            ):
                raise ValueError(f"unsupported {bank} cache or sparse metadata")
            cols = torch.arange(k, dtype=torch.int32, device=q.device)[None, :]
            self.sources.append((cache, table, ids[:, 0], lengths, counts, cols))
        self.plan = plan
        self.slots = torch.empty(t, 6 * TILE, dtype=torch.int32, device=q.device)
        self.op = PagedAttention(
            q,
            kw["cmp_kv"],
            kw["ori_kv"],
            self.slots,
            kw["sinks"],
            scale=kw["softmax_scale"],
            group_heads=64,
            host_test=q.device.type == "cpu",
        )
        if q.device.type == "npu" and self.op.packed_widths != widths:
            raise RuntimeError("expected native packed launch, no BF16 fallback")

    def _map(self, bank):
        cache, table, ids, lengths, counts, cols = self.sources[bank]
        return _map_slots(cache, table, ids.masked_fill(cols >= counts, -1), lengths)

    def mapped_long(self, epoch):
        """Share only a producer's logical-to-physical mapping. Never share SWA."""
        return LongSlots(epoch, self.sources[1], self._map(1))

    def __call__(self, *, long_slots=None, epoch=None):
        long = self._map(1) if long_slots is None else long_slots.consume(epoch, self.sources[1])
        self.slots.copy_(physical_slots(self._map(0), long))
        return self.op.enqueue(self.plan).bfloat16()


class LongSlots:
    """One (step, request generation, page version, KV source, index source, selection revision)."""

    def __init__(self, epoch, source, slots):
        if (
            not isinstance(epoch, tuple)
            or len(epoch) != 6
            or any(type(i) is not int or i < 0 for i in epoch)
        ):
            raise ValueError("supply six nonnegative generation fields")
        self.epoch = epoch
        self.source = source  # keep allocations alive
        self.key = self._key(source)
        self.slots = slots

    @staticmethod
    def _key(source):
        return tuple((t.device, t.dtype, t.data_ptr(), t.shape, t.stride()) for t in source[:-1])

    def consume(self, epoch, source):
        if self.epoch != epoch or self._key(source) != self.key:
            raise ValueError("stale epoch, selection or long-cache mapping")
        return self.slots
