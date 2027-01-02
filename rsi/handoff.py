"""Local, read-only snapshot for a supervisor. No SSH, GitHub, PID checks or restart."""

import argparse
import json
import mmap
import os
import re
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .check_ep8_counts import classify, synthetic_l0_count
else:
    from check_ep8_counts import classify, synthetic_l0_count


# The four waits can all end in the same trap. Attribute a wait only to its
# own diagnostic, never to an error code, PC or adjacent rank's output.
SOURCE_COUNT = rb"MegaMoE source count timeout:(?![ \t]*core=%)"
LOCAL_WAIT = rb"MegaMoE local wait timeout:(?![ \t]*rank=%)"
PEER_WAIT = rb"MegaMoE peer wait timeout:(?![ \t]*rank=%)"
# Return fixed labels only, never matches, state feedback, paths or arbitrary status text.
SIGNALS = {
    "507014": rb"(?<![0-9a-f])507014(?![0-9a-f])",
    "507011": rb"(?<![0-9a-f])507011(?![0-9a-f])",
    "507015": rb"(?<![0-9a-f])507015(?![0-9a-f])",
    "EC286": rb"\bec286\b",
    "EC334": rb"\bec334\b",
    "POD_LOCAL_WAIT": LOCAL_WAIT,
    "POD_PEER_WAIT": PEER_WAIT,
    "EC341": rb"\bec341\b",
    "EC355": rb"\bec355\b",
    "VEC_ERR_GM_ADDR_OVFL_T0": rb"\bVEC_ERR_GM_ADDR_OVFL_T0\b",
    "POD_PRIOR_RETIREMENT": rb"MegaMoE prior retirement timeout:(?![ \t]*rank=%)",
    "POD_LOCAL_EPOCH": rb"MegaMoE local route initialization timeout:(?![ \t]*rank=%)",
    "POD_SOURCE_COUNT": SOURCE_COUNT,
    # Require the fixed runtime line ending. Compiler excerpts include a literal backslash-n.
    **{
        "POD_ROUTE_" + site.upper(): rb"\bMEGA_EP8_ROUTE_OOB site=" + site.encode() + rb"[ \t]*(?:\r?\n|\Z)"
        for site in ("send", "inverse", "pull")
    },
    "POD_METADATA_COUNT": rb"MegaMoE metadata count timeout:(?![ \t]*rank=%)",
    "DEVICE_TIMEOUT": rb"(?:ai[ ]?core|npu|hccl) timeout|device task exception|watchdog timeout",
}
STATES = set(
    """
NEW STARTING PLANNING IMPLEMENTING PREPARING_CHECKS REVIEWING REPLAN REPLAN_WITHOUT_NEW_RULE
BUILDING_DEVICE_STAGES DEVICE_STAGES_CHECKED DEV_FAIL DEV_TESTS_PASS NPU_BUILD_FAIL BUILD_TIMEOUT
NPU_RUNTIME_ERROR NPU_TIMEOUT DEVICE_BUSY ENV_BLOCKED JUDGE_ERROR SERVICE_EVIDENCE_INCOMPLETE
PAUSED PAUSED_AFTER_PREFLIGHT PAUSED_BEFORE_WORKER PAUSED_BEFORE_TEST WAIT_ASSIGNED_DEVICE
WAIT_SERVICE_JUDGE BLOCKED_NO_NEW_EVIDENCE BUDGET_ENDED STOPPED ALL_DECLARED_GATES_PASSED
STATIC_FAIL DUPLICATE NO_CHANGE REVIEW_DEFERRED SEARCH_PROGRESS SEARCH_BETTER SEARCH_REJECTED
""".split()
)


def signals(data):
    return {key for key, pattern in SIGNALS.items() if re.search(pattern, data, re.I)}


def scalar_waits(data):
    """Count diagnostics, not cores. Several predicates share the local timeout printer."""
    local = sum(1 for _ in re.finditer(LOCAL_WAIT, data, re.I))
    peer = sum(1 for _ in re.finditer(PEER_WAIT, data, re.I))
    fields = re.compile(
        rb"^(?:\[rank([0-7])\]:[ \t]*)?"
        + PEER_WAIT
        + rb" rank=([0-7]) aiv=([0-9]|[1-5][0-9]|6[0-3]) peer=([0-7])"
        + rb" prefix=0x[0-9a-f]{1,16} wait_done=([01])[ \t]*\r?$",
        re.M | re.I,
    )
    summary = dict(local_unspecified=local, reduce_poll=0, final_peer=0, peer_unknown=peer)
    for match in fields.finditer(data):
        tag, rank, aiv, other, done = match.groups()
        # With 64 AIVs and 8 ranks, a final wait is owned by aiv == peer.
        if (tag is not None and tag != rank) or (done == b"1" and aiv != other):
            continue
        summary["peer_unknown"] -= 1
        summary["final_peer" if done == b"1" else "reduce_poll"] += 1
    return summary


def offset_probe(data):
    """One launch only. Count distinct senders, never infer missing or conflicting observations."""
    marker = rb"MEGA_L0_OFFSETS"
    pattern = re.compile(
        rb"^(?:\[rank([0-7])\]:[ \t]*)?"
        + marker
        + rb" rank=([0-7]) core=([0-9]|1[01]) compared=8 different=([0-8])[ \t]*\r?$",
        re.M,
    )
    unknown = sum(1 for _ in re.finditer(marker, data))
    seen = {}
    repeats = 0
    for m in pattern.finditer(data):
        tag, rank, core, different = m.groups()
        if tag is not None and tag != rank:
            continue
        unknown -= 1
        key = (rank, core)
        if key in seen:
            repeats += 1
            if seen[key] != int(different):
                seen[key] = None
        else:
            seen[key] = int(different)
    stable = [n for n in seen.values() if n is not None]
    complete = len(stable) == 96 and not repeats and not unknown
    return dict(
        senders=len(seen),
        compared=8 * len(stable),
        different=sum(stable),
        duplicates=repeats,
        conflicts=len(seen) - len(stable),
        malformed=unknown,
        status=("MISMATCH" if sum(stable) else "MATCH") if complete else "INCOMPLETE",
    )


def count_waits(data, *, owner_init=False):
    """Aggregate observed messages. Duplicated prints are not independent device failures."""
    return _count_reports(data, owner_init=owner_init)["source_count_waits"]


def _count_reports(data, *, owner_init, fixture_l0=False):
    """Keep the original message summary independent of conditional sector geometry."""
    # POD prints the source but omits the destination. Only accept an explicit
    # same-line worker prefix in the single-node rank == LOCAL_RANK harness.
    tagged = re.compile(
        rb"^\[rank([0-7])\]:[ \t]*"
        + SOURCE_COUNT
        + rb" core=([0-9]{1,2}) expert=([0-9]{1,2}) source=([0-7])[ \t]*\r?$",
        re.M | re.I,
    )
    observations = sum(1 for _ in re.finditer(SOURCE_COUNT, data, re.I))
    summary = dict(messages=observations, unknown=observations, remote=0)
    if not owner_init:
        summary.update(sender_bypasses_epoch=0, receiver_passed_epoch=0)
    senders, words = set(), set()
    split, single = {}, set()
    split_messages = single_messages = 0
    for match in tagged.finditer(data):
        dst, core, expert, source = map(int, match.groups())
        try:
            path = classify(dst=dst, source=source, local_expert=expert, core=core)
        except ValueError:
            continue
        summary["unknown"] -= 1
        summary["remote"] += path["remote"]
        # With 128-byte root alignment, each 128-word source slice begins
        # on a sector boundary. Only live words count in the tail sector.
        begin = expert // 32 * 32
        key = (dst, source, begin)
        sender = (48 * dst + expert) // 32
        if (48 * dst + begin) // 32 != (48 * dst + min(begin + 31, 47)) // 32:
            split_messages += 1
            split.setdefault(key, set()).add(sender)
        else:
            single_messages += 1
            single.add(key)
        if owner_init or fixture_l0:
            words.add((source, dst, expert))
        if owner_init:
            senders.add((source, sender))
        else:
            summary["sender_bypasses_epoch"] += not path["sender_waits_epoch"]
            summary["receiver_passed_epoch"] += path["receiver_passed_local_epoch_wait"]
    if owner_init:
        summary.update(distinct_senders=len(senders), distinct_words=len(words))
    reports = dict(
        source_count_waits=summary,
        count_sectors_if_aligned=dict(
            split_messages=split_messages,
            single_messages=single_messages,
            unknown=summary["unknown"],
            distinct_split=len(split),
            distinct_single=len(single),
            split_with_both_senders=sum(len(owners) == 2 for owners in split.values()),
        ),
    )
    if fixture_l0:
        active = sum(synthetic_l0_count(d, s, e) > 0 for s, d, e in words)
        reports["if_synthetic_l0"] = dict(
            distinct_expected_zero=len(words) - active,
            distinct_expected_nonzero=active,
            unknown_messages=summary["unknown"],
        )
    return reports


def recorded_build(data):
    """Only the paired sha256sum lines emitted by scripts/v8.sh, before torchrun."""
    lines = re.finditer(rb"^([a-f0-9]{64})  build/(backbone40|pod_ep8)\.so\r?$", data, re.M)
    first, second = next(lines, None), next(lines, None)
    if not first or not second or next(lines, None):
        return None
    if first[2] != b"backbone40" or second[2] != b"pod_ep8" or first.end() + 1 != second.start():
        return None
    return dict(backbone40=first[1][:12].decode("ascii"), pod_ep8=second[1][:12].decode("ascii"))


def revision(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("bad revision")
    return value[:12]


def controller(root):
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    with (root / "STATUS.json").open("rb") as f:
        report = json.load(f)
        stamp = datetime.fromtimestamp(os.fstat(f.fileno()).st_mtime, timezone.utc)
    # An exception can write PAUSED only to STATUS.json. Do not silently prefer the older state.
    for key in ("round", "next_gate", "pending"):
        if state[key] != report[key]:
            raise ValueError("inconsistent snapshots")
    if report["status"] not in (state["status"], "PAUSED"):
        raise ValueError("inconsistent status")
    if type(state["round"]) is not int or state["round"] < 0:
        raise ValueError("invalid round")
    gates = json.loads(Path(__file__).with_name("mission.json").read_text(encoding="utf-8"))["gates"]
    gate = state["next_gate"]
    if gate not in {g["name"] for g in gates}:
        gate = "UNKNOWN"
    status = report["status"]
    if status not in STATES:
        status = "TESTING" if status == "TESTING_" + gate else "UNKNOWN"
    hints = signals(json.dumps([state.get("feedback"), report.get("reason")]).encode())
    return dict(
        saved_utc=stamp.isoformat(timespec="seconds"),
        base=revision(state["base"]),
        round=state["round"],
        next_gate=gate,
        status=status,
        stop_requested=(root / "STOP").exists(),
        pending=state["pending"] is not None,
        unsafe=state.get("unsafe") is not False,
        device_signals=sorted(hints),
    )


def trial(root, *, owner_init=False, fixture_l0=False):
    # The manual v12 launcher tees the whole run. A short tail can lose the first failing rank.
    hints = set()
    extra = {"build_sha256_prefixes": None}
    with (root / "output.log").open("rb") as f:
        if os.fstat(f.fileno()).st_size:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                hints = signals(data)
                extra["build_sha256_prefixes"] = recorded_build(data)
                if data.find(b"MEGA_L0_OFFSETS") >= 0:
                    extra["l0_offsets"] = offset_probe(data)
                if hints & {"POD_LOCAL_WAIT", "POD_PEER_WAIT"}:
                    extra["scalar_waits"] = scalar_waits(data)
                if "POD_SOURCE_COUNT" in hints:
                    extra.update(_count_reports(data, owner_init=owner_init, fixture_l0=fixture_l0))
    if owner_init:
        extra["owner_init_selected"] = True
        extra["unexpected_epoch_wait"] = "POD_LOCAL_EPOCH" in hints
    return dict(
        commit=revision((root / "commit").read_text(encoding="ascii").strip()),
        rank_files=sum((root / f"rank{i}.json").is_file() for i in range(8)),
        summary_present=(root / "summary.json").is_file(),
        device_signals=sorted(hints),
        **extra,
    )


def snapshot(state=None, run=None, *, owner_init=False, fixture_l0=False):
    result = {}
    if state:
        result["controller"] = controller(state)
    if run:
        result["manual_ep8"] = trial(run, owner_init=owner_init, fixture_l0=fixture_l0)
    c = result.get("controller", {})
    if (
        any(part["device_signals"] for part in result.values())
        or result.get("manual_ep8", {}).get("l0_offsets", {}).get("status") in {"MISMATCH", "INCOMPLETE"}
        or c.get("unsafe")
        or c.get("status") in {"NPU_RUNTIME_ERROR", "NPU_TIMEOUT"}
    ):
        result["check"] = "REVIEW_DEVICE"
    elif c.get("pending"):
        result["check"] = "CHECK_PENDING_JOB"
    else:
        result["check"] = "SNAPSHOT_ONLY"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, help="local loop.py state directory")
    parser.add_argument(
        "--run", type=Path, help="local copy of a manual v12 EP8 or golden result directory"
    )
    parser.add_argument(
        "--owner-init",
        action="store_true",
        help="use only for the verified EP8 sender-owned initialization candidate",
    )
    parser.add_argument(
        "--fixture-l0",
        action="store_true",
        help="only for confirmed L0 waits in the unmodified synthetic backbone fixture",
    )
    args = parser.parse_args()
    if args.fixture_l0 and not args.run:
        parser.error("--fixture-l0 requires --run")
    if args.owner_init and not args.run:
        parser.error("--owner-init requires --run")
    if not args.state and not args.run:
        parser.error("supply --state or --run")
    try:
        print(
            json.dumps(
                snapshot(args.state, args.run, owner_init=args.owner_init, fixture_l0=args.fixture_l0),
                sort_keys=True,
            )
        )
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        parser.exit(2, "Snapshot unavailable or inconsistent. Check locally before retrying.\n")


if __name__ == "__main__":
    main()
