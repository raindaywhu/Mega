"""The production track is deliberately distinct from the integer proxy."""

import json
import math
from pathlib import Path

if __package__:
    from . import mpmd
else:
    import mpmd

PLAN = "mega/target40/mpmd.json"
HERE = Path(__file__).resolve().parent
SOURCES = [
    PLAN,
    "mega/target40/ports.json",
    "csrc/target40.asc",
    "csrc/backbone40.asc",
    "csrc/attention_device.hpp",
    "csrc/paged.hpp",
    "csrc/packed_layout.hpp",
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
    protocol = "l2_l3.md" if g["name"] in ("l2_l3_kv", "l2_l3_attn", "l2_l3") else "regression.md"
    return (
        g["goal"]
        + "\n"
        + (HERE / "develop.md").read_text(encoding="utf-8")
        + "\n"
        + (HERE / protocol).read_text(encoding="utf-8")
        + "\n当前必须直接接入或给出具体移植依据的算子 "
        + ", ".join(g.get("reuse", []))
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


def invalid_source(cand, base=None):
    """Reject malformed code before allocating time on a board."""
    files = {**(base or {}), **cand}
    if not files.get("csrc/target40.asc", "").strip():
        return "missing csrc/target40.asc"
    if PLAN in files:
        try:
            mpmd.verify(json.loads(files[PLAN]))
        except (ValueError, RecursionError) as exc:
            return f"{PLAN}: {exc}"
    for path, text in cand.items():
        if path.endswith(".py"):
            try:
                compile(text, path, "exec", dont_inherit=True)
            except SyntaxError as exc:
                return f"{path}:{exc.lineno}: {exc.msg}"
    return None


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


def native_contract(proof, routes):
    """Freeze the fastest eligible route of the trusted judge's deployment survey."""
    survey = proof.get("baseline_survey")
    if not isinstance(survey, dict) or set(survey) != set(routes):
        raise ValueError("missing native backend survey")
    ids = [proof.get(k) for k in ("stack_id", "precision_id", "moe_backend", "native_backend", "survey_id")]
    if not all(isinstance(v, str) and v.strip() for v in ids):
        raise ValueError("missing deployment, precision, survey or backend identity")
    eligible = {}
    for key, entry in survey.items():
        if not isinstance(entry, dict):
            raise ValueError("bad survey entry")
        if entry.get("eligible") is False:
            if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
                raise ValueError("unavailable native backend needs a reason")
            continue
        rate = entry.get("tokens_s_card")
        if (
            entry.get("eligible") is not True
            or not isinstance(entry.get("trace"), str)
            or not entry["trace"].strip()
            or type(rate) not in (int, float)
            or not math.isfinite(rate)
            or rate <= 0
        ):
            raise ValueError("missing native backend trace or comparable throughput")
        eligible[key] = rate
    if not eligible or eligible.get(proof["native_backend"]) != max(eligible.values()):
        raise ValueError("compare with fastest eligible native backend")
    return [*ids, survey]


def paired_result(q, gate, baseline_kind, seed):
    """Check trusted-judge identity and recompute scores from matched ABBA blocks."""
    from statistics import median

    if not service_evidence(q, gate["topology"]) or q.get("baseline_kind") != baseline_kind:
        raise ValueError("invalid rank, deployment, SLO or baseline proof")
    p = q["proof"]
    if type(q.get("seed")) is not int or q["seed"] != seed:
        raise ValueError("evaluation seed mismatch")
    if (
        q.get("passed") is not True
        or q.get("guards_passed") is not True
        or p.get("holdout_passed") is not True
        or type(q.get("paired_significant")) is not bool
    ):
        raise ValueError("missing guard, significance or independent holdout result")
    for value in (q.get("evidence"), p.get("workload_id")):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("expected nonempty evidence and workload IDs")
    contract = [p["workload_id"], p["ttft_limit_ms"], p["tpot_limit_ms"]]
    if gate.get("native_routes"):
        contract.extend(native_contract(p, gate["native_routes"]))
    if gate.get("routed_precision"):
        if (
            p.get("routed_precision") != gate["routed_precision"]
            or p.get("native_routed_precision") != gate["routed_precision"]
            or not all(
                isinstance(p.get(k), str) and p[k].strip()
                for k in ("shared_precision", "moe_trace", "candidate_moe_backend")
            )
        ):
            raise ValueError("missing target MoE precision or device trace")
        contract.extend([p["routed_precision"], p["shared_precision"]])
    if gate.get("contract") is not None and gate["contract"] != contract:
        raise ValueError("workload or SLO drift")
    blocks = q.get("abba")
    if not isinstance(blocks, list) or len(blocks) != p["pairs"]:
        raise ValueError("supply one raw ABBA quadruple per pair")
    a, b = [], []
    for row in blocks:
        if (
            not isinstance(row, list)
            or len(row) != 4
            or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in row)
        ):
            raise ValueError("invalid ABBA samples")
        a.append((row[0] + row[3]) / 2)
        b.append((row[1] + row[2]) / 2)
    baseline, candidate = median(a), median(b)
    for name, value in (("baseline", baseline), ("candidate", candidate)):
        if type(q.get(name)) not in (int, float) or not math.isclose(value, q[name], rel_tol=1e-6):
            raise ValueError(f"{name} disagrees with raw ABBA")
    gain = candidate / baseline - 1
    paired = median(y / x - 1 for x, y in zip(a, b, strict=True))
    won = q["paired_significant"] and min(paired, gain) > gate["min_gain"]
    return dict(
        baseline=baseline,
        candidate=candidate,
        gain=gain,
        paired_gain=paired,
        won=won,
        contract=contract,
        evidence=q["evidence"],
        baseline_kind=baseline_kind,
    )


def compare_service(gate, seed, parent, measure):
    """Track correct progress below native without declaring a native win."""
    trials = []
    contract = gate.get("contract")
    for baseline in (parent, None) if parent is not None else (None,):
        result = measure(baseline)
        if result["status"] != "GATE_PASS":
            return dict(result, prior_trials=trials)
        kind = "incumbent" if baseline is not None else "vllm_ascend"
        q = result["detail"]
        try:
            score = paired_result(q, dict(gate, contract=contract), kind, seed)
            if trials and trials[0]["evidence"] == score["evidence"]:
                raise ValueError("reused evidence for distinct baselines")
        except (ValueError, OverflowError) as error:
            return dict(status="SERVICE_EVIDENCE_INCOMPLETE", detail=str(error), trials=trials + [q])
        contract = score["contract"]
        trials.append(q)
        if baseline is not None and not score["won"]:
            return dict(status="SEARCH_REJECTED", detail=score, trials=trials)
    # The last receipt is always a contemporaneous comparison against native.
    verified = score["won"]
    status = (
        "SEARCH_BETTER" if verified else ("SEARCH_REJECTED" if gate.get("verified") else "SEARCH_PROGRESS")
    )
    return dict(
        status=status,
        detail=score,
        trials=trials,
        gain=score["gain"],
        target_met=verified and "target" in gate and score["candidate"] >= gate["target"],
    )
