#!/usr/bin/env python3
"""CPU-only V4.1-Flash EP8 routing replay. No device performance is measured.

One JSON object per line, one (step, layer) across all ranks. For example
{"step":0,"layer":3,"routes":[[[0,1,2,3,4,5]],[],[],[],[],[],[],[]]}
Use post-placement physical expert IDs 0..383, 48 contiguous slots per rank.
No replicas. Use each rank's actual scheduling order. Exclude padding.
"""

import argparse
import json
import math
import random
import statistics
from collections import Counter

EP, LOCAL, TOPK = 8, 48, 6
EXPERTS = EP * LOCAL
WEIGHT_BYTES = 3 * 5120 * 2304 // 2  # 4-bit W1, W3, W2. Scale and padding excluded.


def validate(routes):
    if not isinstance(routes, list) or len(routes) != EP:
        raise ValueError("expected 8 source ranks per record")
    for tokens in routes:
        if not isinstance(tokens, list):
            raise ValueError("each source must give an ordered list of live tokens")
        for row in tokens:
            if (
                not isinstance(row, list)
                or len(row) != TOPK
                or any(type(expert) is not int or not 0 <= expert < EXPERTS for expert in row)
                or len(set(row)) != TOPK
            ):
                raise ValueError("each token needs 6 unique physical expert IDs in [0,384)")


def replay(routes, waves, tile_m=16):
    """Count one W13+W2 read per visited (wave, expert). No inter-wave cache hits."""
    validate(routes)
    if type(waves) is not int or waves < 1:
        raise ValueError("positive wave count required")
    if type(tile_m) is not int or tile_m < 1:
        raise ValueError("positive tile size required")
    counts = Counter()
    remote = unique_remote = 0
    for src, tokens in enumerate(routes):
        size = max(1, math.ceil(len(tokens) / waves))
        for index, ids in enumerate(tokens):
            destinations = [e // LOCAL for e in ids if e // LOCAL != src]
            remote += len(destinations)
            unique_remote += len(set(destinations))
            for e in ids:
                counts[index // size, e] += 1
    visits = [0] * EP
    jobs = [0] * EP
    # The ideal cross-wave policy coalesces rows of the same expert, never
    # executes a partial M tile before all sources seal, and ignores arrival skew.
    rows, early = Counter(), Counter()
    last = max((wave for wave, _ in counts), default=0)
    for (wave, e), m in counts.items():
        rows[e] += m
        if wave < last:
            early[e] += m
        visits[e // LOCAL] += 1
        jobs[e // LOCAL] += m
    assert sum(jobs) == sum(map(len, routes)) * TOPK
    n = len(counts)
    return dict(
        waves=waves,
        tokens=sum(map(len, routes)),
        visits=n,
        tiled_visits=sum((m + tile_m - 1) // tile_m for m in rows.values()),
        ready_rows_before_last_wave=sum((m // tile_m) * tile_m for m in early.values()),
        mean_weight_MB_per_rank=n * WEIGHT_BYTES / EP / 1e6,
        max_weight_MB_per_rank=max(visits) * WEIGHT_BYTES / 1e6,
        max_jobs_per_rank=max(jobs),
        max_m=max(counts.values(), default=0),
        jobs_per_visit=sum(jobs) / n if n else 0,
        remote_assignments=remote,
        remote_token_destination_pairs=unique_remote,
    )


def records(args):
    if args.input:
        seen = set()
        with open(args.input, encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    step, layer = obj["step"], obj["layer"]
                    if type(step) is not int or step < 0 or type(layer) is not int or not 0 <= layer < 40:
                        raise ValueError("invalid step or layer")
                    if (step, layer) in seen:
                        raise ValueError("duplicate step and layer")
                    seen.add((step, layer))
                    routes = obj["routes"]
                    validate(routes)
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"line {lineno}: {exc}") from exc
                yield step, layer, routes
    else:
        rng = random.Random(args.seed)
        for i in range(args.samples):
            yield (
                i // 40,
                i % 40,
                [[rng.sample(range(EXPERTS), TOPK) for _ in range(args.batch)] for _ in range(EP)],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSONL of actual routes, overrides synthetic generation")
    parser.add_argument("--batch", type=int, default=64, help="synthetic live rows per rank")
    parser.add_argument("--samples", type=int, default=40, help="synthetic layer records")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--waves", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--tile-m", type=int, default=16, help="cross-wave expert M tile in rows")
    parser.add_argument("--detail", action="store_true", help="also print each layer's estimates")
    args = parser.parse_args()
    waves = sorted(set([1, *args.waves]))
    if args.batch < 1 or args.samples < 1 or waves[0] < 1 or args.tile_m < 1:
        parser.error("batch, samples, waves and tile-m must be positive")
    by_wave = {w: [] for w in waves}
    for step, layer, routes in records(args):
        for w in waves:
            m = replay(routes, w, args.tile_m)
            by_wave[w].append(m)
            if args.detail:
                print(json.dumps(dict(step=step, layer=layer, **m)))
    if not by_wave[1]:
        parser.error("no records")
    base = sum(r["visits"] for r in by_wave[1])
    summary = []
    for w, rows in by_wave.items():
        visits = sum(r["visits"] for r in rows)
        jobs = sum(r["tokens"] for r in rows) * TOPK
        worst = sorted(r["max_weight_MB_per_rank"] for r in rows)
        summary.append(
            dict(
                waves=w,
                visits_relative_to_whole=round(visits / base, 4) if base else None,
                tiled_visits_relative_to_whole=(
                    round(sum(r["tiled_visits"] for r in rows) / base, 4) if base else None
                ),
                ready_rows_before_last_wave_fraction=(
                    round(sum(r["ready_rows_before_last_wave"] for r in rows) / jobs, 6) if jobs else None
                ),
                mean_jobs_per_expert_visit=round(jobs / visits, 3) if visits else None,
                mean_weight_MB_per_rank_layer=round(
                    statistics.mean(r["mean_weight_MB_per_rank"] for r in rows), 3
                ),
                p95_of_rank_max_weight_MB=round(worst[math.ceil(0.95 * len(worst)) - 1], 3),
                max_expert_rows_in_a_wave=max(r["max_m"] for r in rows),
                max_assignments_on_a_rank=max(r["max_jobs_per_rank"] for r in rows),
            )
        )
    print(
        json.dumps(
            dict(
                source="route_trace" if args.input else "synthetic_uniform",
                batch_per_rank=None if args.input else args.batch,
                records=len(by_wave[1]),
                tile_m=args.tile_m,
                tile_model="coalesced by expert across waves, one visit per tile, tail after seal; no timing",
                model="one W4 read per expert per wave, no scales, padding, caching or tiling reloads; not measured",
                summary=summary,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
