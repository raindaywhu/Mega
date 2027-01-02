"""Offline H32 index replay for 32 requests × two consecutive target queries.

Input lengths are *visible index rows*, not accepted tokens. Pairing presumes
one consistent physical page table per request. Never feeds a device launch.
"""

import argparse
import json
from bisect import bisect_right
from itertools import accumulate


def cuts(lengths):
    """DeepGEMM metadata is in query coordinates, with KV offsets in rows."""
    if len(lengths) != 64 or any(type(n) is not int or not 0 <= n <= 524288 for n in lengths):
        raise ValueError("expected 64 index lengths in [0,524288]")
    if any(b - a not in (0, 1) for a, b in zip(lengths[::2], lengths[1::2], strict=True)):
        raise ValueError("expected consecutive queries in each pair")
    # The locked scheduler groups consecutive equal owners and uses the last length.
    prefix = list(accumulate(((n + 511) // 512 for n in lengths[1::2]), initial=0))
    result = [(0, 0)]
    for team in range(1, 32):
        block = (prefix[-1] * team + 31) // 32
        request = bisect_right(prefix, block) - 1
        result.append((2 * request, 512 * (block - prefix[request])))
    return [*result, (64, 0)]


def tiles(lengths):
    """Yield team, AIV, first query, KV base and both causal feed widths."""
    bounds = cuts(lengths)
    for team, ((first, start), (last, end)) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        tile = 0
        for q in range(first, min(64, last + 2), 2):
            stop = end if q == last else lengths[q + 1]
            for base in range(start if q == first else 0, stop, 512):
                sub = ((tile + 2) // 3) & 1  # v12 three-stage accumulator
                tile += 1
                yield team, sub, q, base, tuple(max(0, min(512, n - base)) for n in lengths[q : q + 2])


def slot(q, team, sub):
    # (request,team) is monotone even when a pair spans several teams.
    return ((q // 2 + team) * 2 + q % 2) * 2 + sub


def replay(lengths):
    old, paired = {}, {}
    loads = [0] * 32
    for team, sub, first, _, widths in tiles(lengths):
        loads[team] += 1
        for q, width in enumerate(widths, first):
            if not width:
                continue
            writer = (q, team, sub)
            old.setdefault((q + team) * 2 + sub, set()).add(writer)
            index = slot(*writer)
            if index >= 256 or paired.setdefault(index, writer) != writer:
                raise AssertionError("overlapping or out-of-range partials")

    def pages(rows):
        return sum((n + 63) // 64 for n in rows)

    return dict(
        independent_tiles=sum((n + 511) // 512 for n in lengths),
        paired_tiles=sum(loads),
        max_team_tiles=max(loads),
        independent_pages=pages(lengths),
        paired_pages=pages(lengths[1::2]),
        legacy_colliding_slots=sum(len(writers) > 1 for writers in old.values()),
        paired_live_slots=len(paired),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--context",
        type=int,
        nargs="+",
        required=True,
        help="last visible token count, one shared value or 32 per-request values",
    )
    args = parser.parse_args()
    contexts = args.context * 32 if len(args.context) == 1 else args.context
    if len(contexts) != 32 or not all(2 <= n <= 524288 for n in contexts):
        parser.error("expected one or 32 lengths in [2,524288]")
    rows = [n - delta for n in contexts for delta in (1, 0)]
    print(json.dumps(dict(scope="offline_index_only", L20=replay(rows), C2=replay([n // 2 for n in rows]))))


if __name__ == "__main__":
    main()
