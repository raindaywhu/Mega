"""Recheck all synthetic receipts before comparing EP8 device event samples."""

import json
import math
import re
import sys
from pathlib import Path

from rsi.backbone_receipt import validate
from rsi.mpmd import V10_PROFILES, V11_PROFILES, V12_PROFILES


def quantiles(xs):
    ordered = sorted(xs)
    return {f"p{p}_us": ordered[math.ceil(p * len(xs) / 100) - 1] for p in (50, 95)}


def compare(folder, profile, control=None):
    v12 = profile.startswith("v12-")
    if v12 and (not control or not control.startswith("v12-")):
        raise ValueError("need two v12 profiles")
    v11 = control is not None
    if not v11:
        control = "v9"
    choices = V11_PROFILES if v11 else V10_PROFILES
    if v12:
        choices = {"v12-" + k: v for k, v in V12_PROFILES.items()}
    runs = [Path(p).resolve() for p in (folder / "runs").read_text().splitlines()]
    if (
        profile == control
        or profile not in choices
        or control not in choices
        or len(runs) != 4
        or len(set(runs)) != 4
    ):
        raise ValueError("need four distinct runs and a candidate")
    legs = []
    baseline = None
    for run, label in zip(runs, (control, profile, profile, control), strict=True):
        commit = (run / "commit").read_text().strip()
        if not re.fullmatch("[0-9a-f]{40}", commit):
            raise ValueError("missing source revision")
        saved = json.loads((run / "summary.json").read_text())
        records = [json.loads((run / f"rank{i}.json").read_text()) for i in range(8)]
        summary = validate("ep8", records, saved["binary"])
        xs = summary["slowest_step_us"]
        if not xs or saved != summary or summary["status"] != "SYNTHETIC_PASS":
            raise ValueError("missing samples or stale summary")
        base, edges = choices[label] if v12 else (label, (0, 0, 0))
        wanted = dict(zip(("wo", "qa", "lead"), edges, strict=True))
        if (v12 or summary["pipeline"] is not None) and summary["pipeline"] != wanted:
            raise ValueError("unexpected v12 binary or leg order")
        outer, switches = V11_PROFILES[base] if v11 else (base, (0, 0, 0))
        expected = dict(zip(("hc", "qkv", "wv"), switches, strict=True))
        if (v11 or summary["inner"] is not None) and summary["inner"] != expected:
            raise ValueError("unexpected v11 binary or leg order")
        if summary["tiles"] != dict(zip(("q", "w", "hc"), V10_PROFILES[outer], strict=True)) or summary[
            "schedule"
        ] != dict(sync=3, peaks=1, ahead=1, window=1):
            raise ValueError("unexpected binary policy or leg order")
        hashes = [c["output_sha256"] for r in records for c in r["cases"]]
        if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes):
            raise ValueError("invalid output digest")
        key = (
            commit,
            summary.get("tpot41_target"),
            len(xs),
            hashes,
            *(summary[k] for k in ("pages", "roots", "sparse_policy", "provenance")),
        )
        if baseline is None:
            baseline = key
        if key != baseline:
            raise ValueError("source, workload or output drift")
        legs.append(
            dict(profile=label, run=run.name, binary=summary["binary"], slowest_step_us=xs, **quantiles(xs))
        )
    grouped = {
        k: quantiles([x for leg in legs if leg["profile"] == k for x in leg["slowest_step_us"]])
        for k in (control, profile)
    }
    reduction = {
        k.removesuffix("_us"): 100 * (1 - grouped[profile][k] / a) for k, a in grouped[control].items()
    }
    return dict(
        status="SYNTHETIC_ABBA",
        control=control,
        candidate=profile,
        commit=commit,
        samples_per_leg=len(xs),
        pages=summary["pages"],
        roots=summary["roots"],
        sparse_policy=summary["sparse_policy"],
        legs=legs,
        grouped=grouped,
        latency_reduction_percent=reduction,
        trace_verified=False,
        service_verified=False,
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    result = compare(folder, sys.argv[2], *sys.argv[3:])
    dest = folder / "comparison.json"
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(dest, result["status"], result["grouped"], result["latency_reduction_percent"])
