"""Offline batch-specific choice from complete NPU reports. No inference-time search."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def rank(reports, baseline="h8_lookahead", max_p95_ratio=1.0, min_gain=0.0):
    if (
        not reports
        or not math.isfinite(max_p95_ratio)
        or max_p95_ratio <= 0
        or not math.isfinite(min_gain)
        or min_gain < 0
    ):
        raise ValueError("invalid budgets or empty input")
    identity = None
    buckets = {}
    for run, info in enumerate(reports):
        if info.get("backend") != "950DT" or not info.get("passed") or not info.get("samples"):
            raise ValueError("only passing, timed NPU runs can be ranked")
        signature = {
            k: info[k]
            for k in (
                "library_sha256",
                "device_name",
                "torch",
                "torch_npu",
                "suite",
                "burst",
                "samples",
                "warmup",
            )
        }
        if identity is None:
            identity = signature
        if signature != identity:
            raise ValueError("mismatched binaries, devices or timing conditions")
        for case in info["cases"]:
            if not case.get("passed"):
                raise ValueError("failed case")
            key = (case["tokens"], case["heads"], case["physical_width"], case.get("requested_topk"))
            measurements = case["event_us"]
            bucket = buckets.setdefault(key, [])
            if (
                len(bucket) != run
                or baseline not in measurements
                or (bucket and measurements.keys() != bucket[0].keys())
            ):
                raise ValueError("mismatched cases or variants")
            for name, m in measurements.items():
                if (
                    not case["checks"][name]["bit_equal_h8_serial"]
                    or not 0 < m["p50"] <= m["p95"] < math.inf
                ):
                    raise ValueError("failed parity or invalid timing")
            bucket.append(measurements)
    if not buckets or any(len(xs) != len(reports) for xs in buckets.values()):
        raise ValueError("missing cases")
    choices = []
    for (tokens, heads, width, topk), xs in buckets.items():

        def score(name, xs=xs, tokens=tokens):
            p50 = median(m[name]["p50"] for m in xs)
            worst = max(m[name]["p95"] / m[baseline]["p95"] for m in xs)
            floor = min(m[baseline]["p50"] / m[name]["p50"] for m in xs)
            return dict(
                median_us=p50, rows_per_s=1e6 * tokens / p50, worst_p95_ratio=worst, min_speed_ratio=floor
            )

        scores = {name: score(name) for name in xs[0]}
        eligible = [
            n
            for n, s in scores.items()
            if s["worst_p95_ratio"] <= max_p95_ratio and s["min_speed_ratio"] >= 1 + min_gain
        ]
        best = min(eligible, key=lambda n: scores[n]["median_us"], default=None)
        choices.append(
            dict(
                tokens=tokens,
                heads=heads,
                physical_width=width,
                requested_topk=topk,
                choice=best,
                metrics=scores.get(best),
            )
        )
    return dict(
        identity=identity,
        runs=len(reports),
        baseline=baseline,
        max_p95_ratio=max_p95_ratio,
        min_gain=min_gain,
        choices=choices,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--baseline", default="h8_lookahead")
    p.add_argument("--max-p95-ratio", type=float, default=1.0)
    p.add_argument("--min-gain", type=float, default=0.0)
    args = p.parse_args()
    print(
        json.dumps(
            rank(
                [json.loads(f.read_text()) for f in args.reports],
                args.baseline,
                args.max_p95_ratio,
                args.min_gain,
            ),
            indent=2,
            allow_nan=False,
        )
    )
