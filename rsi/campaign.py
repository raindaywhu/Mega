"""The production track is deliberately distinct from the integer proxy."""

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = [
    "csrc/target40.asc",
    "csrc/paged.hpp",
    "csrc/dual_bank.asc",
    "mega/attention.py",
    "mega/packed_decode.py",
]
TREE = {"csrc/target40": {".hpp", ".h", ".inc"}, "mega/target40": {".py"}}


def references(folder):
    """Local reference bundle for the author and reviewer. Never part of the overlay."""
    if folder is None:
        return {}
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("use a dedicated reference directory")
    files = {}
    total = 0
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if path.is_symlink() or any(p.startswith(".") for p in rel.parts):
            raise ValueError("remove links and hidden files from the reference bundle")
        if path.is_dir():
            continue
        if not path.is_file() or path.suffix not in {".md", ".py", ".h", ".hpp", ".inc", ".asc", ".cpp"}:
            raise ValueError("only curated source and Markdown references are supported")
        total += path.stat().st_size
        if total > 8 * 1024**2 or len(files) >= 300:
            raise ValueError("limit reference material to 8 MiB and 300 files")
        files["references/" + rel.as_posix()] = path.read_text(encoding="utf-8")
    if not files:
        raise ValueError("empty reference directory")
    return files


def project(g):
    return g["kind"] == "develop" or g.get("service", False)


def test_path(g):
    return "tests/target40/" + g["name"] + ".py"


def brief(g):
    if not project(g):
        return g["goal"]
    protocol = "l2_l3.md" if g["name"] == "l2_l3" else "regression.md"
    return (
        g["goal"]
        + "\n"
        + (HERE / "develop.md").read_text(encoding="utf-8")
        + "\n"
        + (HERE / protocol).read_text(encoding="utf-8")
        + "\n阶段 "
        + g["name"]
        + "。可写文件 "
        + ", ".join(SOURCES)
        + " 及 csrc/target40/ 下的头文件、mega/target40/ 下的 Python 文件。"
    )


def collect(work, base, candidate, read):
    # Copy only whitelisted sources. Never accept a worker-supplied test or judge.
    paths = set(SOURCES)
    for folder, suffixes in TREE.items():
        for p in (work / folder).rglob("*"):
            if p.suffix in suffixes:
                paths.add(p.relative_to(work).as_posix())
    for name in sorted(paths):
        source = read(work, name)
        if source is not None and (name in candidate or source != base.get(name)):
            candidate[name] = source


def stages_to_run(mission, depth, auto):
    gates = mission["gates"][: depth + 1]
    current = gates[-1]
    if auto:
        return [current]
    if project(current):
        # One build of the latest development gate re-runs all earlier checks,
        # including the independent L2 -> L3 numerical driver.
        dev = [g for g in gates if g["kind"] == "develop"]
        if not dev:
            raise ValueError("service gate requires numerical regression stages")
        return [dev[-1]] + ([current] if current.get("service") else [])
    return gates


def regression_names(m, g):
    return [x["name"] for x in m["gates"][: m["gates"].index(g) + 1] if x["kind"] == "develop"]


def service_evidence(q, topology=None):
    """Minimum assertions from a trusted paired evaluator, not a reward written by a worker."""
    if not isinstance(q, dict):
        return False
    proof = q.get("proof")
    if not isinstance(proof, dict):
        return False
    if topology and any(type(proof.get(k)) is not int or proof[k] != v for k, v in topology.items()):
        return False
    required = (
        "weights",
        "matched_precision",
        "same_traffic",
        "same_cache",
        "same_topology",
        "multistep_correct",
        "quality",
        "ttft_slo",
        "tpot_slo",
        "stable_queue",
        "no_stubs",
        "no_fallback",
        "no_resource_conflicts",
        "generation_accounted",
        "moe_communication",
    )
    if not all(proof.get(k) is True for k in required):
        return False
    ranks = proof.get("ranks")
    if (
        not isinstance(ranks, list)
        or not ranks
        or type(proof.get("world_size")) is not int
        or len(ranks) != proof["world_size"]
    ):
        return False
    for i, rank in enumerate(ranks):
        if not isinstance(rank, dict) or type(rank.get("rank")) is not int or rank["rank"] != i:
            return False
        if (
            type(rank.get("launches")) is not int
            or rank["launches"] != 1
            or rank.get("layers") != list(range(40))
            or any(type(layer) is not int for layer in rank["layers"])
        ):
            return False
        if not isinstance(rank.get("trace"), str) or not rank["trace"].strip():
            return False
    if proof.get("metric") != "committed_output_tokens_per_s_per_card":
        return False
    numbers = ("ttft_p95_ms", "tpot_p95_ms", "ttft_limit_ms", "tpot_limit_ms")
    if not all(
        type(proof.get(k)) in (int, float) and math.isfinite(proof[k]) and proof[k] > 0 for k in numbers
    ):
        return False
    return (
        proof["ttft_p95_ms"] <= proof["ttft_limit_ms"]
        and proof["tpot_p95_ms"] <= proof["tpot_limit_ms"]
        and proof.get("pairing") == "ABBA"
        and type(proof.get("pairs")) is int
        and proof["pairs"] >= 2
    )
