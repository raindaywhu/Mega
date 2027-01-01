"""Invoked through SSH from the coordinator. No code tree updates on the server."""

import contextlib
import fcntl
import hashlib
import io
import json
import os
import platform
import shutil
import signal
import subprocess as sp
import sys
import tarfile
import tempfile
from pathlib import Path


def call(args, cwd, wait=90, limit=3500):
    p = sp.Popen(args, cwd=cwd, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True)
    try:
        data, _ = p.communicate(timeout=wait)
    except sp.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise TimeoutError("timeout in " + str(args[0])) from None
    return p.returncode, data.decode("utf-8", "replace")[-limit:]


def device_lock(stack, device):
    locks = Path.home() / ".cache" / "mega-rsi"
    locks.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context((locks / f"device-{device}.lock").open("a"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def overlay(d, files):
    for rel, source in files.items():
        path = (d / rel).resolve()
        if d not in path.parents:
            raise ValueError("bad snapshot path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


def build_args(root, src, dest):
    dirs = (
        "include",
        "include/ascendc",
        "asc/include",
        "asc",
        platform.machine() + "-linux/asc/include",
        platform.machine() + "-linux/asc",
        platform.machine() + "-linux/include",
    )
    includes = ["-I" + str(root / q) for q in dirs if (root / q).is_dir()]
    return [
        str(root / "bin/bisheng"),
        "-std=c++17",
        "-O2",
        "-shared",
        "-fPIC",
        "--npu-arch=dav-3510",
        "-DASCENDC_DUMP=0",
        *includes,
        src,
        "-L" + str(root / "lib64"),
        "-lascendcl",
        "-o",
        dest,
    ]


def develop(req, d, root, stack):
    device = req["device"]
    if device < 0:
        raise ValueError("real device required for development")
    if not (d / "csrc/target40.asc").is_file():
        return dict(status="DEV_INCOMPLETE", detail="missing csrc/target40.asc")
    (d / "build").mkdir(exist_ok=True)
    try:
        rc, log = call(build_args(root, "csrc/target40.asc", "build/target40.so"), d, 180)
    except TimeoutError:
        return dict(status="BUILD_TIMEOUT")
    if rc:
        return dict(status="NPU_BUILD_FAIL", detail=log)
    if not device_lock(stack, device):
        return dict(status="DEVICE_BUSY")
    # The independent author supplies the inputs and reference, never the first verdict.
    (d / "_rsi_l2_l3.py").write_text(req["cross_layer"], encoding="utf-8")
    (d / "_rsi_norm.py").write_text(req["numerics"], encoding="utf-8")
    results = {}
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    os.environ["PYTHONPATH"] = str(d) + os.pathsep + os.environ.get("PYTHONPATH", "")
    # Smoke-test the newest slice, run its predecessors, then repeat the same
    # frozen candidate and driver with a fresh seed in a fresh test process.
    current, *previous = reversed(req["checks"])
    work = [(name, req["seed"]) for name in (current, *previous)]
    work.append((current, req["fresh_seed"]))
    for name, seed in work:
        if not name.isidentifier():
            raise ValueError("bad development stage name")
        norm = name == "norm40"
        test = "_rsi_norm.py" if norm else "tests/target40/" + name + ".py"
        marker = "RMS_RESULT=" if norm else "DEV_RESULT="
        if not (d / test).is_file():
            return dict(status="DEV_INCOMPLETE", detail="missing " + test)
        cross = name in ("l2_l3_kv", "l2_l3_attn", "l2_l3")
        if cross:
            test = "_rsi_l2_l3.py"
        try:
            rc, log = call(
                [sys.executable, test, str(device), str(seed), *([name] if cross else [])],
                d,
                150,
            )
        except TimeoutError:
            return dict(status="NPU_TIMEOUT", detail=name)
        reports = [s[len(marker) :] for s in log.splitlines() if s.startswith(marker)]
        if rc < 0 or any(e in log for e in ("507011", "aicore timeout", "device task exception")):
            return dict(status="NPU_RUNTIME_ERROR", detail=log[-1000:])
        if rc or len(reports) != 1:
            return dict(status="DEV_FAIL", detail={"stage": name, "test_seed": seed, "error": log[-2000:]})
        try:
            info = json.loads(reports[0])
            if (
                not isinstance(info, dict)
                or type(info.get("cases")) is not int
                or info["cases"] < (6 if norm else 4 if cross else 2)
            ):
                raise ValueError("invalid case count")
            layers = req["layer_checks"].get(name)
            if layers and (info.get("layers") != layers or any(type(i) is not int for i in info["layers"])):
                raise ValueError(f"expected ordered layer coverage {layers}")
            if not norm and (
                info.get("negative_control") is not True
                or not info.get("evidence")
                or not isinstance(info.get("limitations"), str)
            ):
                raise ValueError("missing negative control, evidence or limitations")
            info["test_seed"] = seed
            if name in results:
                results[name]["recheck"] = info
            else:
                results[name] = info
        except ValueError as exc:
            return dict(status="DEV_FAIL", detail={"stage": name, "test_seed": seed, "error": str(exc)})
    return dict(status="DEV_TESTS_PASS", detail=results, model_verified=False, trace_verified=False)


def execute(req):
    repo = Path(req["repo"]).resolve(strict=True)
    base = req["base"]
    if len(base) != 40 or any(c not in "0123456789abcdef" for c in base):
        raise ValueError("full Git commit required")

    def git(*args):
        return sp.check_output(["git", "-C", str(repo), *args], stderr=sp.STDOUT, timeout=30)

    actual = git("rev-parse", "--verify", base + "^{commit}").decode().strip()
    if actual != base:
        raise ValueError("Git commit mismatch")
    mode, device = req["mode"], req["device"]
    if not shutil.which("g++"):
        raise RuntimeError("missing g++")
    tool = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME", "")
    root = Path(tool)
    if device >= 0:
        if not tool or not (root / "bin/bisheng").is_file():
            raise RuntimeError("missing CANN/bisheng, supply the absolute environment script path")
    if mode == "probe":
        result = dict(
            status="READY",
            base=base,
            python=platform.python_version(),
            device=device,
            gxx=call(["g++", "--version"], repo)[1].splitlines()[0],
        )
        if device >= 0:
            res, msg = call(
                [
                    sys.executable,
                    "-c",
                    "import torch,torch_npu; print(torch.__version__, torch_npu.__version__); "
                    "print(torch.npu.get_device_name(" + str(device) + "))",
                ],
                repo,
                60,
            )
            if res:
                return dict(status="ENV_BLOCKED", detail=msg)
            result["torch_device"] = msg[-350:]
            result["bisheng"] = call([str(root / "bin/bisheng"), "--version"], repo)[1][:240]
        return result

    if mode == "snapshot":
        # Diagnostic probe.json can point to a revision predating the design.
        extras = (
            git(
                "ls-tree",
                "-r",
                "--name-only",
                base,
                "--",
                "docs/MegaKernel_B64_EP8.md",
                "tools/mega_route_replay.py",
                "rsi/l2_l3.py",
                "rsi/mpmd.py",
                "rsi/SERVICE.md",
                "docs/MEGAKERNEL_REVIEW.md",
                "docs/UPSTREAM_REUSE.md",
            )
            .decode()
            .splitlines()
        )
        archive = git(
            "archive",
            base,
            "csrc",
            "mega",
            "plans",
            "tests",
            "scripts",
            "README.md",
            "docs/WORK_PLAN.md",
            *extras,
        )
        files = {}
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for m in tar:
                if m.isfile() and m.size < 500000:
                    files[m.name] = tar.extractfile(m).read().decode("utf-8")
        return dict(status="SNAPSHOT", files=files)
    with tempfile.TemporaryDirectory(prefix="mega-rsi-") as name, contextlib.ExitStack() as stack:
        d = Path(name)
        # Extract regular source files from the pinned snapshot without touching the checkout.
        archive = (
            git("archive", base, "csrc", "tests/host")
            if mode not in ("custom", "develop")
            else git("archive", base)
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                path = (d / member.name).resolve()
                if d not in path.parents:
                    raise RuntimeError("invalid archive path")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(tar.extractfile(member).read())
        if mode in ("custom", "develop"):
            digest = hashlib.sha256(json.dumps(req["files"], sort_keys=True).encode()).hexdigest()
            if digest != req["sha"]:
                raise RuntimeError("custom input hash mismatch")
            peer = None
            if req.get("parent") is not None:
                peer = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="mega-current-")))
                shutil.copytree(d, peer, dirs_exist_ok=True)
                overlay(peer, req["parent"])
            overlay(d, req["files"])
            if mode == "develop":
                return develop(req, d, root, stack)
            checker = Path(req["checker"]).resolve(strict=True)
            if not checker.is_absolute() or not checker.is_file():
                raise RuntimeError("missing approved judge")
            if device >= 0 and not device_lock(stack, device):
                return dict(status="DEVICE_BUSY")
            if hashlib.sha256(checker.read_bytes()).hexdigest() != req["checker_sha256"]:
                raise RuntimeError("approved judge changed")
            args = [sys.executable, "-I", str(checker), str(d), str(device), str(req["seed"])]
            if peer:
                args.append(str(peer))
            try:
                rc, out = call(args, d, req.get("timeout", 300), limit=131072)
            except TimeoutError:
                return dict(
                    status="NPU_TIMEOUT" if device >= 0 else "JUDGE_ERROR", detail="assessment timed out"
                )
            lines = [t for t in out.splitlines() if t.startswith("GATE_RESULT=")]
            if rc or len(lines) != 1:
                return dict(status="JUDGE_ERROR", detail=out[-1500:])
            try:
                result = json.loads(lines[0].split("=", 1)[1])
            except ValueError:
                return dict(status="JUDGE_ERROR", detail="malformed evaluator JSON")
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("passed"), bool)
                or not result.get("evidence")
            ):
                return dict(status="JUDGE_ERROR", detail="missing pass/fail or evidence")
            return dict(status="GATE_PASS" if result["passed"] else "GATE_FAIL", detail=result)
        for dest, key in [
            ("judge.py", "judge"),
            ("p0.cpp", "shell"),
            ("p0.asc", "shell"),
            ("candidate.inc", "body"),
        ]:
            (d / dest).write_text(req[key], encoding="utf-8")
        sha = hashlib.sha256((d / "candidate.inc").read_bytes()).hexdigest()
        if sha != req["sha"]:
            raise ValueError("candidate digest mismatch")
        replies = {}
        for backend in ["host", "npu"] if device >= 0 else ["host"]:
            if backend == "host":
                args = [
                    "g++",
                    "-std=c++17",
                    "-DMEGA_HOST_TEST",
                    "-pthread",
                    "-O1",
                    "-fPIC",
                    "-shared",
                    "-fno-strict-aliasing",
                    "-Itests/host",
                    "p0.cpp",
                    "-o",
                    "p0_host.so",
                ]
            else:
                args = build_args(root, "p0.asc", "p0_npu.so")
            try:
                rc, detail = call(args, d, 150)
            except TimeoutError:
                return dict(status="BUILD_TIMEOUT", passed=replies, stage=backend)
            if rc:
                return dict(status=backend.upper() + "_BUILD_FAIL", detail=detail, passed=replies)
            if backend == "npu":
                if not device_lock(stack, device):
                    return dict(status="DEVICE_BUSY", passed=replies)
                os.environ["TASK_QUEUE_ENABLE"] = "0"
            try:
                rc, log = call(
                    [sys.executable, "judge.py", backend, str(req["seed"]), str(device)],
                    d,
                    120 if backend == "npu" else 35,
                )
            except TimeoutError:
                return dict(status=backend.upper() + "_TIMEOUT", passed=replies)
            lines = [x for x in log.splitlines() if x.startswith("P0_RESULT=")]
            if rc or not lines:
                return dict(status=backend.upper() + "_RUNTIME_ERROR", detail=log, passed=replies)
            verdict = json.loads(lines[-1].split("=", 1)[1])
            if not verdict["ok"]:
                return dict(status=backend.upper() + "_WRONG", detail=verdict, passed=replies)
            replies[backend] = verdict
        return dict(status="DEVICE_PROXY_PASS" if device >= 0 else "HOST_PASS", passed=replies)


def entry(req):
    try:
        result = execute(req)
    except Exception as e:
        msg = str(e)
        if isinstance(e, sp.CalledProcessError) and e.output:
            msg = e.output.decode("utf-8", "replace")[-600:]
        result = {"status": "ENV_BLOCKED", "detail": msg[-900:]}
    result["trial_id"] = req.get("trial_id")
    result["sha"] = req.get("sha")
    print("MEGA_RECEIPT=" + json.dumps(result, ensure_ascii=True), flush=True)
