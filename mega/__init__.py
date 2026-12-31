"""DeepSeek V4.1-Flash static MPMD attention experiment."""

from .attention import (
    DualBank,
    PagedAttention,
    dense_reference,
    materialize,
    pack_selected,
    prepare_decode,
    resolve_slots,
    tiled_reference,
)

__all__ = [
    "DualBank",
    "PagedAttention",
    "dense_reference",
    "materialize",
    "pack_selected",
    "prepare_decode",
    "resolve_slots",
    "tiled_reference",
]
