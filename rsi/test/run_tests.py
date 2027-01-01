"""Use --repo with a local Linux Mega clone, no actual Claude, SSH server or NPU."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    env = os.environ.copy()
    cli = root / "test/mock_claude"
    cli.chmod(0o700)

    def run(state, rounds, *extra, action="run", via="--local"):
        loc = ["--local"] if via == "--local" else ["--ssh", "fakehost"]
        cmd = [
            sys.executable,
            str(root / "loop.py"),
            action,
            *loc,
            "--repo",
            str(Path(a.repo).resolve()),
            "--state",
            str(state),
            "--claude",
            str(cli),
            "--rounds",
            str(rounds),
            *extra,
        ]
        subprocess.run(cmd, check=True, env=env)
        return read(state / "state.json")

    # SSH protocol exercised through local bash transport, without network.
    ssh = d / "ssh"
    ssh.write_text("#!/bin/sh\nexec bash -s\n")
    ssh.chmod(0o700)
    env["PATH"] = str(d) + os.pathsep + env["PATH"]
    waiting = run(d / "default", 1, via="ssh")
    assert waiting["next_gate"] == "l2_l3_kv" and waiting["status"] == "WAIT_ASSIGNED_DEVICE"
    assert waiting["round"] == 0
    print("PASS first development gate is L2 -> L3, no proxy fallback")
    # Keep the optional proxy regression isolated from the default campaign.
    probe = read(root / "probe.json")
    probe["base"] = "HEAD"
    proxy = d / "probe.json"
    proxy.write_text(json.dumps(probe))
    x = d / "scratch"
    env["replan_test"] = "1"
    r = run(x, 1, "--mission", str(proxy), via="ssh")
    assert r["status"] == "BUDGET_ENDED"
    assert read(x / "round-0001/evidence.json")[0]["detail"]["first_error"]["layer"] == 24
    run(x, 3, action="stop", via="ssh")
    assert run(x, 3, "--mission", str(proxy), via="ssh")["status"] == "STOPPED"
    (x / "STOP").unlink()
    r = run(x, 8, "--mission", str(proxy), via="ssh")
    assert [t["status"] for t in r["history"]] == ["HOST_WRONG", "DUPLICATE", "DUPLICATE", "HOST_PASS"]
    assert r["depth"] == 1 and r["status"] == "WAIT_ASSIGNED_DEVICE" and r["policy"]
    assert read(x / "round-0004/evidence.json")[0]["passed"]["host"]["cases"] == 10
    print("PASS host, mutation, resume, stop, deduplication, reflection, device wait", flush=True)
    del env["replan_test"]
    g = read(root / "mission.json")
    checker = root / "test/check_demo.py"
    g["gates"] = [
        dict(
            name="SYNTHETIC_SEARCH",
            kind="search",
            goal="SYNTHETIC_SEARCH",
            files=["trial.txt"],
            direction="higher",
            min_gain=0.01,
            target=120,
            checker=str(checker),
            checker_sha256=hashlib.sha256(checker.read_bytes()).hexdigest(),
        )
    ]
    f = d / "test.json"
    f.write_text(json.dumps(g))
    s = run(d / "search", 6, "--mission", str(f))
    assert s["k"]["metric"] == 122 and s["depth"] == 1
    assert [t["status"] for t in s["history"]] == [
        "SEARCH_BETTER",
        "SEARCH_REJECTED",
        "SEARCH_BETTER",
        "SEARCH_BETTER",
    ]
    assert read(d / "search/round-0003/evidence.json")[0]["detail"]["baseline"] == 108
    print("PASS synthetic continuous search, rollback, paired comparison, promotion and target")
