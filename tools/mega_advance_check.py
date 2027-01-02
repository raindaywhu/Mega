"""CPU-only handoff check for two trusted, consecutive v8 EP8 snapshots."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from mega.target40 import golden
from mega.target40.backbone import BANKS, ENGRAM, EXT, EngramWindow, admission, cached_rows, check

if __package__:
    from .mega_weight_step import identity, inspect_rank
else:
    from mega_weight_step import identity, inspect_rank


class Mismatch(ValueError):
    """Only fixed check names and rank/layer numbers may reach the CLI."""


class StepRows:
    """Keep one fetch binding across steps. A warm window requests only misses."""

    def __call__(self, wanted):
        ids, codes, scales = self.payload
        pos = torch.searchsorted(ids, wanted)
        if (pos == len(ids)).any() or not torch.equal(ids[pos], wanted):
            raise Mismatch("missing Engram rows")
        # CPU indexing is not available for all float8 builds.
        return ids[pos], codes.view(torch.uint8)[pos].view(codes.dtype), scales[pos]


def engram(a, b, layer):
    first, second = (x["layers"][layer]["engram"] for x in (a, b))
    keys = ("factors", "moduli", "origins")
    if ("projection_sf" in first) != ("projection_sf" in second) or any(
        not torch.equal(first[k], second[k]) for k in keys
    ):
        raise Mismatch(f"L{layer} Engram table")
    fetch = StepRows()
    window = EngramWindow(dict(first, fetch=fetch))
    dst = None
    for src, table in ((a, first), (b, second)):
        args = src["token"], src["history"], src["mask"]
        fetch.payload = tuple(table[k] for k in ("ids", "codes", "scales"))
        # Cold admission validates the complete exported set even when every row hits.
        cold = cached_rows(*args, dict(table, fetch=lambda _, p=fetch.payload: p), "cpu")
        tags, slots, ids = admission(*args, table)
        dst = window.load(*args, "cpu", dst)
        mapping = torch.full_like(tags, -1)
        mapping[slots] = torch.arange(len(ids), dtype=tags.dtype)
        if not torch.equal(dst["tags"], torch.cat((tags, mapping))):
            raise Mismatch(f"L{layer} Engram lookup")
        if not torch.equal(window.ids, ids) or any(
            not torch.equal(dst[k][: len(ids)].view(torch.uint8), cold[k][slots].view(torch.uint8))
            for k in ("codes", "scales")
        ):
            raise Mismatch(f"L{layer} Engram carry")


def transition(before, after):
    a, b = before["inputs"], after["inputs"]
    if any(before[k] != after[k] for k in ("checkpoint", "reference", "pages")):
        raise Mismatch("source or capacity")
    if before["case_id"] == after["case_id"]:
        raise Mismatch("repeated step")
    pos = a["position"]
    if not torch.equal(pos + 1, b["position"]):
        raise Mismatch("position")
    for src in (a, b):
        for k in ("token", "history", "mask"):
            check(src[k], EXT[k], k)
    if not torch.equal(torch.cat((a["token"][:, None], a["history"][:, :2]), 1), b["history"]):
        raise Mismatch("history")
    for layer in BANKS:
        if not torch.equal(a["pages"][layer], b["pages"][layer]):
            raise Mismatch(f"L{layer} page map")

    # Read T's destination rows from the next step's *initial* cache, at T's
    # positions. C2 even positions have a ring write but no compressed append.
    rows = golden.cache_rows(after["swa"], after["banks"], pos, a["pages"])
    for layer in range(40):
        try:
            golden.check_cache_layer(layer, rows, before["expected"])
        except AssertionError as exc:
            field = next((k for k in golden.CACHE_SPEC if k in str(exc)), "cache")
            raise Mismatch(f"L{layer} {field}") from None
        if layer in ENGRAM:
            try:
                engram(a, b, layer)
            except Mismatch:
                raise
            except ValueError:
                raise Mismatch(f"L{layer} Engram input") from None
    return dict(
        c2_append=int((pos % 2).sum()),
        ring_wrap=int((pos % 32 == 31).sum()),
        l20_page_change=int((pos % 64 == 63).sum()),
        swa_wrap=int((pos % 128 == 127).sum()),
    )


def check_successor(first, second):
    """T is backed by an accepted capture. Check T+1 before opening the EP8 group."""
    for k in ("wo", "residual", "moe", "topk2", "mapped", "used", "result"):
        previous = first["expected"][k]
        check(second["expected"][k], (previous.dtype, *previous.shape), k)
    for data in (first, second):
        src = data["inputs"]
        check(src["embedding"], (torch.bfloat16, 64, 5120), "embedding")
        if len(src["rotation"]) != 40:
            raise Mismatch("rotation count")
        for r in src["rotation"]:
            check(r, (torch.float32, 64, 64), "rotation")
        for layer in BANKS:
            check(src["rope"][layer], (torch.float32, 64, 64), "rope")


def check_pair(first, second, *, reference=None):
    """Map one rank pair at a time. Never read the packed weight payload."""
    counts = [torch.zeros(40, 384, dtype=torch.int64) for _ in range(2)]
    stats = [[], []]
    coverage = Counter()
    for rank in range(8):
        try:
            pair = [golden.case(path, rank) for path in (first, second)]
            keys = [(identity(d), d["pages"]) for d in pair]
            if reference is not None:
                if keys[0] != (reference["provenance"], reference["pages"]):
                    raise Mismatch("different input from captured golden")
                check_successor(*pair)
            if rank == 0:
                sources = keys
            elif keys != sources:
                raise Mismatch("mixed EP8 inputs")
            for i in range(2):
                stats[i].append(inspect_rank(pair[i], counts[i]))
            coverage.update(transition(*pair))
            del pair
        except Mismatch as exc:
            raise Mismatch(f"rank {rank} {exc}") from None
        except (KeyError, IndexError, TypeError, ValueError, OSError, RuntimeError):
            raise Mismatch(f"rank {rank} invalid snapshot") from None
    for i in range(2):
        if not torch.equal(counts[i], torch.cat(stats[i], dim=1).long()):
            raise Mismatch(f"step {i} EP8 histogram")
    return dict(status="ADVANCE_INPUT_CHECK_ONLY", ranks=8, layers=40, steps=2, coverage=dict(coverage))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check_pair(args.first, args.second)))
    except Mismatch as exc:
        parser.exit(2, f"Invalid handoff: {exc}\n")
    except Exception:
        parser.exit(2, "Cannot read trusted snapshot pair. Inspect locally.\n")


if __name__ == "__main__":
    main()
