"""Local, read-only snapshot for a supervisor. No SSH, GitHub, PID checks or restart."""

import argparse
import json
import mmap
import os
import re
from datetime import datetime, timezone
from pathlib import Path

# Return fixed labels only, never matches, state feedback, paths or arbitrary status text.
SIGNALS = {
    "507014": rb"(?<![0-9a-f])507014(?![0-9a-f])",
    "507011": rb"(?<![0-9a-f])507011(?![0-9a-f])",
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


def trial(root):
    # The manual v12 launcher tees the whole run. A short tail can lose the first failing rank.
    hints = set()
    with (root / "output.log").open("rb") as f:
        if os.fstat(f.fileno()).st_size:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                hints = signals(data)
    return dict(
        commit=revision((root / "commit").read_text(encoding="ascii").strip()),
        rank_files=sum((root / f"rank{i}.json").is_file() for i in range(8)),
        summary_present=(root / "summary.json").is_file(),
        device_signals=sorted(hints),
    )


def snapshot(state=None, run=None):
    result = {}
    if state:
        result["controller"] = controller(state)
    if run:
        result["manual_ep8"] = trial(run)
    c = result.get("controller", {})
    if (
        any(part["device_signals"] for part in result.values())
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
    args = parser.parse_args()
    if not args.state and not args.run:
        parser.error("supply --state or --run")
    try:
        print(json.dumps(snapshot(args.state, args.run), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        parser.exit(2, "Snapshot unavailable or inconsistent. Check locally before retrying.\n")


if __name__ == "__main__":
    main()
