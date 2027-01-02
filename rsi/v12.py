"""Serial EP8 launch and synthetic ABBA screening. No service promotion."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from rsi.mpmd import V12_PROFILES
from rsi.v10_abba import compare

# (candidate, control), each pair changes only one scheduling choice.
PAIRS = (
    ("merged", "base"),
    ("range", "merged"),
    ("stripe", "base"),
    ("compact", "stripe"),
    ("lead2", "base"),
    ("lead4", "lead2"),
    ("pipe", "both"),
    ("pipe", "wide"),
    ("direct", "both"),
    ("base", "m64"),
)


def run(mode, name, abba=None):
    outer, (wo, qa, lead) = V12_PROFILES[name]
    env = dict(
        os.environ,
        MEGA_V12_PROFILE=name,
        MEGA_V12_WO=str(wo),
        MEGA_V12_QA=str(qa),
        MEGA_V12_LEAD=str(lead),
        MEGA_V11_SAMPLES=os.getenv("MEGA_V12_SAMPLES", "20"),
    )
    env.pop("MEGA_V10_ABBA", None)
    if abba is not None:
        env["MEGA_V10_ABBA"] = str(abba)
    subprocess.run(["bash", "scripts/v11.sh", mode, outer], env=env, check=True)


def pair(candidate, control, root):
    folder = Path(tempfile.mkdtemp(dir=root, prefix=f"v12-abba-{candidate}-{control}-"))
    print("ABBA", folder, flush=True)
    for name in (control, candidate, candidate, control):
        run("bench", name, folder)
    report = compare(folder, "v12-" + candidate, "v12-" + control)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(folder, report["status"], report["latency_reduction_percent"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "ep8", "golden", "bench", "abba", "screen"))
    parser.add_argument("name", nargs="?", choices=(*V12_PROFILES, "matrix"))
    parser.add_argument("control", nargs="?", choices=V12_PROFILES)
    args = parser.parse_args()
    name = args.name or "pipe"
    if os.getenv("MEGA_TPOT41_B64") == "1" and (
        name != "pipe" or args.mode not in ("build", "ep8", "golden")
    ):
        parser.error("TPOT41 accepts only the single pipe profile for build, ep8 or golden")
    if args.control and args.mode != "abba":
        parser.error("control only applies to abba")
    if args.mode == "screen":
        if args.name:
            parser.error("screen uses fixed pairs")
        Path("results").mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(dir="results", prefix="v12-screen-"))
        reports = []
        for a, b in PAIRS:
            report = pair(a, b, root)
            if reports and any(
                reports[0][key] != report[key]
                for key in ("commit", "pages", "roots", "samples_per_leg", "sparse_policy")
            ):
                raise ValueError("screen source or workload drift")
            reports.append(report)
            (root / "progress.json").write_text(json.dumps(reports, indent=2) + "\n")
        return
    if args.mode == "abba":
        control = args.control or "base"
        if name in ("matrix", control):
            parser.error("abba needs two distinct profiles")
        Path("results").mkdir(exist_ok=True)
        pair(name, control, Path("results"))
        return
    for p in V12_PROFILES if name == "matrix" else [name]:
        run(args.mode, p)


if __name__ == "__main__":
    main()
