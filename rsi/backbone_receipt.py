"""Reject partial rank groups. A matched replay is never a service verdict."""

import hashlib
import json
import math
from pathlib import Path


def validate(mode, records, binary):
    smoke = mode == "ep8"
    if mode not in ("ep8", "golden") or len(records) != 8:
        raise ValueError("one EP8 group required")
    names = ["base", "changed_l0", "restore"] if smoke else ["golden"]
    totals = [[0] * 40 for _ in names]
    first = records[0]
    for rank, r in enumerate(records):
        if r["rank"] != rank or r["synthetic"] is not smoke or r["binary"] != binary:
            raise ValueError("rank, mode or binary mismatch")
        if any(first[k] != r[k] for k in ("pages", "roots", "provenance")) or r["roots"] not in (2, 40):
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
            if not smoke and (
                len(c["layers"]) != 40
                or any(
                    set(row) != {"wo", "residual", "moe"} or not all(map(valid, row.values()))
                    for row in c["layers"]
                )
            ):
                raise ValueError("invalid layer evidence")
            if len(c["routes"]) != 40:
                raise ValueError("missing layer histogram")
            for layer, n in enumerate(c["routes"]):
                if type(n) is not int or n < 0 or (smoke and n != 384):
                    raise ValueError("bad route total")
                totals[idx][layer] += n
        if smoke:
            a, b, c = [x["output_sha256"] for x in cases]
            if a != c or a == b:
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
        provenance=first["provenance"],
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
