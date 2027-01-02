"""Offline B64 C2 physical page plan. No changes to v8 bundles or device bindings."""

import argparse
import json
from pathlib import Path

import torch

from mega.target40 import golden
from mega.target40.backbone import BANKS, C2, check
from mega.target40.kv import B

ROWS = 64
PAGE_BYTES = ROWS * (288 + 68)


def capacity(pages):
    if type(pages) is not int or not 1 <= pages <= 8192:
        raise ValueError("invalid page count")
    # P is the C1 capacity, not the number of currently occupied pages.
    width = (pages + 1) // 2
    current = len(BANKS) * B * pages * PAGE_BYTES
    saving = len(C2) * B * (pages - width) * PAGE_BYTES
    return dict(
        status="C2_PLAN_ONLY",
        pages=pages,
        c2_pages_per_request=width,
        current_long_index_bytes_per_rank=current,
        planned_long_index_bytes_per_rank=current - saving,
        saved_bytes_per_rank=saving,
        saved_bytes_ep8=8 * saving,
    )


def remap(ids, pages):
    """Return compact [B,Q] table and old physical id for each new whole page.

    Keep every retained page below B*Q in place. Only high pages need moving,
    and their destinations are disjoint from all retained sources.
    """
    width = capacity(pages)["c2_pages_per_request"]
    check(ids, (torch.int32, B, pages), "pages")
    if ids.min() < 0 or ids.max() >= ids.numel() or ids.unique().numel() != ids.numel():
        raise ValueError("invalid or shared page")
    old = ids[:, :width]
    limit = old.numel()
    high = old >= limit
    holes = torch.ones(limit, dtype=torch.bool)
    holes[old[~high].long()] = False
    dest = holes.nonzero().flatten()
    table = old.clone(memory_format=torch.contiguous_format)
    table[high] = dest.int()
    gather = torch.arange(limit)
    gather[dest] = old[high].long()
    if not torch.equal(gather[table.long()], old.long()):
        raise ValueError("page round trip failed")
    return table, gather


def audit(path):
    """Read only C2 metadata from trusted snapshots. Never publish page ids."""
    moves, visible = [], []
    for rank in range(8):
        data = golden.case(path, rank)
        identity = tuple(data[k] for k in ("checkpoint", "reference", "case_id", "pages"))
        if rank == 0:
            first, pages = identity, data["pages"]
        if identity != first:
            raise ValueError("mixed EP8 snapshots")
        src = data["inputs"]
        pos = check(src["position"], (torch.int32, B), "position")
        if pos.min() < 0 or pos.max() >= ROWS * pages:
            raise ValueError("position outside cache")
        moved = live = 0
        for layer in C2:
            bank = data["banks"][layer]
            for name, size in (("long", 288), ("index", 68)):
                check(bank[name], (torch.uint8, B * pages, ROWS * size), name)
            ids = src["pages"][layer]
            table, gather = remap(ids, pages)
            # Includes the odd-position append. Even pos=128 has only 64 visible rows.
            starts = ROWS * torch.arange(table.shape[1])
            outside = ids[:, : table.shape[1]] >= gather.numel()
            live += int((outside & (starts < (pos[:, None] + 1) // 2)).sum())
            moved += int(outside.sum())
        moves.append(moved)
        visible.append(live)
        del data, src, bank
    return dict(
        **capacity(pages),
        ranks=8,
        relocated_pages_ep8=sum(moves),
        max_relocated_bytes_per_rank=max(moves) * PAGE_BYTES,
        visible_pages_lost_if_truncated_ep8=sum(visible),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pages", type=int)
    group.add_argument("--case", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.case) if args.case else capacity(args.pages)))
    except Exception:
        parser.exit(2, "Invalid page count or trusted C2 snapshot group. Inspect locally.\n")


if __name__ == "__main__":
    main()
