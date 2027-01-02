"""Reject partial rank groups. A matched replay is never a service verdict."""

import hashlib
import json
import math
from pathlib import Path


def validate(mode, records, binary):
    smoke = mode == "ep8"
    if mode not in ("ep8", "golden") or len(records) != 8:
        raise ValueError("one EP8 group required")
    names = ["base", "repack", "changed_l0", "restore", "advance"] if smoke else ["golden"]
    totals = [[0] * 40 for _ in names]
    first = records[0]
    if first["sparse_policy"] not in ("serial", "paired"):
        raise ValueError("invalid sparse policy")
    schedule = first.get("schedule")
    if schedule is not None and (
        not isinstance(schedule, dict)
        or set(schedule) != {"sync", "peaks", "ahead", "window"}
        or any(type(v) is not int or v not in range(4 if k == "sync" else 2) for k, v in schedule.items())
    ):
        raise ValueError("invalid v9 schedule")
    tiles = first.get("tiles")
    if tiles is not None and (
        not isinstance(tiles, dict)
        or set(tiles) != {"q", "w", "hc"}
        or any(
            type(v) is not int or v not in ((0, 32, 64) if k == "w" else (0, 1, 2))
            for k, v in tiles.items()
        )
    ):
        raise ValueError("invalid v10 tiles")
    inner = first.get("inner")
    if inner is not None and (
        not isinstance(inner, dict)
        or set(inner) != {"hc", "qkv", "wv"}
        or any(type(v) is not int or v not in (0, 1, 2) for v in inner.values())
        or (
            any(inner.values())
            and (tiles != dict(q=1, w=64, hc=1) or not schedule or schedule["sync"] != 3)
        )
    ):
        raise ValueError("invalid v11 policy")
    pipeline = first.get("pipeline")
    if pipeline is not None and (
        not isinstance(pipeline, dict)
        or set(pipeline) != {"wo", "qa", "lead"}
        or any(
            type(v) is not int or v not in ((0, 2, 4) if k == "lead" else (0, 1, 2))
            for k, v in pipeline.items()
        )
        or (
            any(pipeline.values())
            and (
                not inner
                or tiles != dict(q=1, w=64, hc=1)
                or not schedule
                or schedule["sync"] != 3
                or (pipeline["lead"] and inner["wv"] != 1)
                or (pipeline["qa"] and inner["qkv"] == 0)
            )
        )
    ):
        raise ValueError("invalid v12 policy")
    target = first.get("tpot41_target")
    if target is not None:
        if __package__:
            from .tpot41 import REVISION
        else:
            from tpot41 import REVISION
        if target != REVISION or any(not p or any(p.values()) for p in (schedule, tiles, inner, pipeline)):
            raise ValueError("invalid TPOT41 target or non-grid policy")
    samples = first.get("event_us", [])
    if not isinstance(samples, list) or (samples and (not smoke or tiles is None or len(samples) > 99)):
        raise ValueError("invalid timing evidence")
    routes_checked = cache_rows_checked = False
    for rank, r in enumerate(records):
        if r.get("tpot41_target") != target:
            raise ValueError("mixed TPOT41 targets")
        if r.get("pipeline") != pipeline:
            raise ValueError("mixed v12 policies")
        if r.get("inner") != inner:
            raise ValueError("mixed v11 policies")
        if r.get("tiles") != tiles:
            raise ValueError("mixed v10 tiles")
        timings = r.get("event_us", [])
        if (
            not isinstance(timings, list)
            or len(timings) != len(samples)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in timings)
        ):
            raise ValueError("missing or invalid rank timing")
        if r.get("schedule") != schedule:
            raise ValueError("mixed v9 schedule")
        if r["rank"] != rank or r["synthetic"] is not smoke or r["binary"] != binary:
            raise ValueError("rank, mode or binary mismatch")
        if any(first[k] != r[k] for k in ("pages", "roots", "provenance", "sparse_policy")) or r[
            "roots"
        ] not in (2, 40):
            raise ValueError("mixed bundle or root policy")
        if not smoke and not all(r["provenance"].get(k) for k in ("checkpoint", "reference", "case_id")):
            raise ValueError("missing reference provenance")
        cases = r["cases"]
        if [c["case"] for c in cases] != names:
            raise ValueError("missing case")
        for idx, c in enumerate(cases):

            def valid(x):
                return type(x) in (float, int) and math.isfinite(x) and 0 <= x <= (0.01 if smoke else 0.025)

            if not valid(c["final_relative_l2"]):
                raise ValueError("final mismatch")
            fields = {"wo", "residual", "moe"}
            if not smoke:
                if rank == 0:
                    routes_checked = c.get("routes_checked", False)
                    cache_rows_checked = c.get("cache_rows_checked", False)
                if (
                    c.get("cache_rows_checked", False) is not cache_rows_checked
                    or type(cache_rows_checked) is not bool
                ):
                    raise ValueError("mixed cache evidence")
                if c.get("routes_checked", False) is not routes_checked or type(routes_checked) is not bool:
                    raise ValueError("mixed per-token route evidence")
                if routes_checked:
                    fields.add("route_weights")
            if not smoke and (
                len(c["layers"]) != 40
                or any(set(row) != fields or not all(map(valid, row.values())) for row in c["layers"])
            ):
                raise ValueError("invalid layer evidence")
            if len(c["routes"]) != 40:
                raise ValueError("missing layer histogram")
            for layer, n in enumerate(c["routes"]):
                if type(n) is not int or n < 0 or (smoke and n != 384):
                    raise ValueError("bad route total")
                totals[idx][layer] += n
        if smoke:
            a, repack, b, c, advance = [x["output_sha256"] for x in cases]
            if a != c or a == b or repack != advance:
                raise ValueError("perturbation or restore failed")
    if any(n != 8 * 64 * 6 for row in totals for n in row):
        raise ValueError("EP8 routes do not sum to 3072 for every layer")
    return dict(
        status="SYNTHETIC_PASS" if smoke else "REFERENCE_MATCH",
        ranks=8,
        layers=40,
        binary=binary,
        pages=first["pages"],
        roots=first["roots"],
        sparse_policy=first["sparse_policy"],
        tpot41_target=target,
        schedule=schedule,
        tiles=tiles,
        inner=inner,
        pipeline=pipeline,
        slowest_step_us=[max(r["event_us"][i] for r in records) for i in range(len(samples))],
        provenance=first["provenance"],
        routes_checked=routes_checked,
        cache_rows_checked=cache_rows_checked,
        trace_verified=False,
        service_verified=False,
    )


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[2])
    records = [json.loads((folder / f"rank{i}.json").read_text()) for i in range(8)]
    verdict = validate(
        sys.argv[1], records, hashlib.sha256(Path("build/backbone40.so").read_bytes()).hexdigest()
    )
    (folder / "summary.json").write_text(json.dumps(verdict) + "\n")
    print(json.dumps(verdict))
