"""Compare EP8 expert work on the same live rows, before and after aggregation.

CPU model only. Use one physical-route JSONL record per (step, layer), as in
mega_route_replay.py. Never combine different layers, steps or decode modes.
"""

import argparse
import json
import math
from collections import Counter

if __package__:
    from .mega_route_replay import EP, LOCAL, TOPK, WEIGHT_BYTES, records
else:
    from mega_route_replay import EP, LOCAL, TOPK, WEIGHT_BYTES, records


# Locked POD, non-LL, union off. One byte of UE8M0 per 32 four-bit values.
BLOCK_M, FRAC_MN = 256, 16
W4_WITH_SCALES = WEIGHT_BYTES + 2 * WEIGHT_BYTES // 32
CAPS = (64, 96, 128)


def work(counts):
    """One stage. ExpertCursor distributes whole M16 fragments over M256 blocks."""
    blocks = [0] * EP
    aligned = [0] * EP
    for expert, m in counts.items():
        rank = expert // LOCAL
        blocks[rank] += (m + BLOCK_M - 1) // BLOCK_M
        aligned[rank] += (m + FRAC_MN - 1) // FRAC_MN * FRAC_MN
    return Counter(
        blocks=sum(blocks),
        aligned=sum(aligned),
        peak_blocks=max(blocks),
        peak_aligned=max(aligned),
    )


def compare(routes, cap):
    """Validated record. Each source cuts at row 64, even for a ragged tail."""
    first = Counter(e for src in routes for row in src[:64] for e in row)
    tail = Counter(e for src in routes for row in src[64:cap] for e in row)
    # Serial stages have independent barriers. Their slowest destinations can differ.
    split = work(first) + work(tail)
    merged = work(first + tail)
    return split, merged


def fraction(n, d):
    return round(n / d, 6) if d else None


def aggregate(stages, tokens):
    totals = sum(stages, Counter())
    worst = sorted(s["peak_aligned"] for s in stages)
    return dict(
        weight_blocks=totals["blocks"],
        logical_weight_bytes_per_live_row=fraction(totals["blocks"] * W4_WITH_SCALES, tokens),
        mean_aligned_rows_per_rank_layer=fraction(totals["aligned"], EP * len(stages)),
        useful_m_fraction=fraction(tokens * TOPK, totals["aligned"]),
        mean_rank_max_blocks=fraction(totals["peak_blocks"], len(stages)),
        mean_rank_max_aligned_rows=fraction(totals["peak_aligned"], len(stages)),
        p95_rank_max_aligned_rows=worst[math.ceil(0.95 * len(stages)) - 1],
    )


def summarize(stream):
    data = {cap: [] for cap in CAPS}
    full, live, tails = Counter(), Counter(), Counter()
    for _, _, routes in stream:
        sizes = [len(src) for src in routes]
        for cap in CAPS:
            full[cap] += min(sizes) >= cap
            live[cap] += sum(min(cap, size) for size in sizes)
            tails[cap] += cap > 64 and max(sizes) > 64
            data[cap].append(compare(routes, cap))
    if not data[64]:
        raise ValueError("no records")
    result = []
    for cap, pairs in data.items():
        split, merged = zip(*pairs, strict=True)
        result.append(
            dict(
                cap_per_source=cap,
                records=len(pairs),
                full_records=full[cap],
                records_with_tail=tails[cap],
                live_rows=live[cap],
                split_at_64=aggregate(split, live[cap]),
                merged=aggregate(merged, live[cap]),
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="private JSONL trace, overrides synthetic generation")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--samples", type=int, default=40, help="synthetic layer records")
    parser.set_defaults(batch=max(CAPS))
    args = parser.parse_args()
    try:
        summary = summarize(records(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(
                source="route_trace" if args.input else "synthetic_uniform",
                seed=None if args.input else args.seed,
                model="Routed W4 + UE8M0 per M256 block, M16 alignment, serial split peaks summed. "
                "Prefix caps only. No cache, communication, timing or device capacity simulation.",
                summary=summary,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
