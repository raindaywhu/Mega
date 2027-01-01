"""Aggregate completed paired runs. Never promote a core-only timing to a win."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(reports, mode):
    if not reports or mode not in ("graph", "eager"):
        raise ValueError("need paired reports and a timing mode")
    signature = None
    seeds = set()
    by_case = {}
    for report in reports:
        cfg = report["config"]
        if (
            report["schema"] != 2
            or not report["passed"]
            or cfg["native_only"]
            or cfg["host_test"]
            or cfg["writer"] != "vllm"
            or cfg["backend"] != "vllm"
            or not report["cases"]
        ):
            raise ValueError("requires complete board A/B and community writer/backend")
        if cfg["seed"] in seeds:
            raise ValueError("use distinct seeds")
        seeds.add(cfg["seed"])
        sig = {
            k: report[k]
            for k in (
                "schema",
                "git",
                "cann_runtime",
                "runner_stack",
                "dispatcher_sha256",
                "library_sha256",
                "torch",
                "torch_npu",
                "versions",
                "device_name",
                "cubes",
                "vectors",
                "modes",
                "schemas",
            )
        }
        sig["config"] = {k: v for k, v in cfg.items() if k != "seed"}
        if signature is None:
            signature = sig
        if signature != sig:
            raise ValueError("binary / stack / configuration mismatch")
        expected = {"r4", "full"} if cfg["case"] == "both" else {cfg["case"]}
        if len(report["cases"]) != len(expected) or {c["case"] for c in report["cases"]} != expected:
            raise ValueError("case set mismatch")
        for case in report["cases"]:
            if (
                case["mega_abi"] != "mega_paged_q"
                or case["group_heads"] != 64
                or case["packed_widths"] != [320, 544]
            ):
                raise ValueError("need the H64 packed kernel on both banks")
            if not case["passed"] or not all(
                case["checks"][k]["passed"]
                for k in ("native", "mega_core", "mega_packed", "packed_vs_native")
            ):
                raise ValueError("failed parity")
            rows = case[mode]["variants"]
            one = {}
            for key in ("native", "mega_core", "mega_packed"):
                raw = rows[key]["raw_us"]
                if len(raw) != 2 * cfg["samples"] or not all(0 < x < math.inf for x in raw):
                    raise ValueError("incomplete or invalid timing samples")
                one[key] = (median(raw), sorted(raw)[math.ceil(0.95 * len(raw)) - 1])
            by_case.setdefault(case["case"], []).append(one)
    out = {}
    for name, runs in by_case.items():
        speed = [r["native"][0] / r["mega_packed"][0] for r in runs]
        tail = [r["mega_packed"][1] / r["native"][1] for r in runs]
        out[name] = dict(
            median_p50_us={k: median(r[k][0] for r in runs) for k in runs[0]},
            min_native_over_packed_p50=min(speed),
            max_packed_over_native_p95=max(tail),
            all_runs_faster_with_no_p95_regression=min(speed) > 1 and max(tail) <= 1,
            enough_for_single_call_screen=len(runs) >= 3 and cfg["burst"] == 1 and cfg["samples"] >= 20,
        )
    return dict(mode=mode, seeds=sorted(seeds), signature=signature, cases=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("eager", "graph"), default="graph")
    p.add_argument("reports", type=Path, nargs="+")
    a = p.parse_args()
    print(
        json.dumps(
            summarize([json.loads(f.read_text()) for f in a.reports], a.mode), indent=2, allow_nan=False
        )
    )
