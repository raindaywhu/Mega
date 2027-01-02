"""Invoked through SSH from the coordinator. No code tree updates on the server."""

import contextlib
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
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
    text = data.decode("utf-8", "replace")
    return p.returncode, text if limit is None else text[-limit:]


# This worker is shipped as one file. Keep hard signals consistent with the
# offline handoff reader, but exclude decimal metrics as well as hex digests.
_DEVICE_FAULT = re.compile(
    r"(?<![0-9a-f.])50701[14](?![0-9a-f]|\.\d)"
    r"|(?:ai ?core|hccl|npu|watchdog) timeout|device task exception|sigsegv|sigkill",
    re.I | re.ASCII,
)
_EP8_TAIL = re.compile(r"watchdog|timed out", re.I | re.ASCII)


def device_call(args, cwd, wait, limit=3500, *, ep8=False):
    # A rank can fail long before torchrun prints the other ranks' tracebacks.
    # Scan before clipping. Only the bounded tail and a fixed signal survive.
    rc, output = call(args, cwd, wait, limit=None)
    tail = output[-limit:]
    match = _DEVICE_FAULT.search(output)
    if ep8 and not match:
        # Keep the legacy broad checks local to the tail. Watchdog startup
        # messages earlier in a successful run are not evidence of a timeout.
        match = _EP8_TAIL.search(tail)
    if match or rc < 0:
        reason = match[0].lower() if match else f"signal {-rc}"
        return rc, (tail + "\nNPU fault=" + reason)[-limit:], True
    return rc, tail, False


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


def build_args(root, src, dest, reuse=False):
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
    options = ["-std=c++17"]
    if reuse:
        options = [
            "-std=c++20",
            "-DFLASH_MLA_IS_BUILD_ON_ASCEND",
            "--cce-res-usage",
            "--cce-disable-vf-stack-reserved-ubuf",
            "-fno-fast-math",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
            "-mllvm",
            "-cce-loop-vfcall-specialization=false",
            "-Icsrc",
            "-Ibuild/reuse/include",
            "-Ibuild/reuse/vllm_vf",
            "-Ibuild/reuse/flash/csrc",
            "-Ibuild/reuse/flash/csrc/3rdparty/kerutils/include",
        ]
    return [
        str(root / "bin/bisheng"),
        *options,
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


def unpack_device(d, package):
    """Controller-generated files are kept outside the mutable candidate."""
    files = package["files"]
    if (
        not files
        or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != package["sha"]
    ):
        raise ValueError("device package digest mismatch")
    for rel in files:
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or p.as_posix() != rel:
            raise ValueError("bad device include path")
    path = d / "build/reuse"
    path.mkdir(parents=True, exist_ok=False)
    overlay(path, files)
    for rel, text in files.items():
        dest = path / rel
        if dest.read_bytes() != text.encode():
            raise ValueError("device write mismatch")
        dest.chmod(0o444)


def pod_comparison(dist, manifest):
    # Compare original files shipped by the wheel, never the locally edited
    # device stages. This cannot authenticate the native extension or its flags.
    expected = manifest.get("pod_headers", {})
    results = {}
    paths = {str(f): f for f in (dist.files or [])}
    for rel, sha in expected.items():
        key = "deep_gemm_pod/" + rel
        if key not in paths:
            results[rel] = "missing"
            continue
        try:
            actual = hashlib.sha256(Path(dist.locate_file(paths[key])).read_bytes()).hexdigest()
            results[rel] = "match" if actual == sha else actual
        except OSError:
            results[rel] = "unreadable"
    return dict(
        commit=manifest["pins"]["pod"],
        matched=sum(v == "match" for v in results.values()),
        total=len(expected),
        differences={k: v for k, v in results.items() if v != "match"},
    )


def inventory(manifest=None):
    packages = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name.startswith(
            ("deep-gemm", "deepgemm", "flash-mla", "flashmla", "vllm-ascend", "deep-select")
        ):
            headers = [str(f) for f in (dist.files or []) if f.suffix in (".hpp", ".h", ".asc")]
            packages[name] = dict(
                version=dist.version,
                header_count=len(headers),
                moe_headers=[h for h in headers if "moe" in h.lower()][:12],
            )
            if name == "deep-gemm-pod" and manifest:
                packages[name]["sources"] = pod_comparison(dist, manifest)
    return packages


def edge_check(d, device):
    try:
        rc, log, fault = device_call(
            [sys.executable, "-m", "mega.check_reuse", "--device", str(device)], d, 150
        )
    except TimeoutError:
        return dict(status="NPU_TIMEOUT", detail="flash_wo_b64 diagnostic")
    if fault:
        return dict(status="NPU_RUNTIME_ERROR", detail=log[-1500:])
    lines = [s for s in log.splitlines() if s.startswith("REUSE_RESULT=")]
    if not rc and len(lines) == 1:
        info = json.loads(lines[0].split("=", 1)[1])
        if info.get("negative_control") is True and len(info.get("cases", [])) == 3:
            return dict(status="EDGE_PASS", detail=info)
    return dict(status="EDGE_FAIL", detail=log[-2000:])


def pair_check(d, device, stage):
    args = [sys.executable, "-m", "rsi.l2_l3", str(device), "804", stage]
    if stage == "v7":
        args = [sys.executable, "tests/target40/v7.py", str(device)]
    try:
        rc, log, fault = device_call(args, d, 180)
    except TimeoutError:
        return dict(status="NPU_TIMEOUT", detail=stage)
    if fault:
        return dict(status="NPU_RUNTIME_ERROR", detail=dict(stage=stage, error=log[-1500:]))
    lines = [line for line in log.splitlines() if line.startswith("DEV_RESULT=")]
    if not rc and len(lines) == 1:
        try:
            info = json.loads(lines[0].split("=", 1)[1])
            if (
                isinstance(info, dict)
                and info.get("negative_control") is True
                and info.get("cases") == (8 if stage == "v7" else 4)
                and isinstance(info.get("evidence"), dict)
                and info["evidence"].get("stage") == stage
            ):
                return dict(status="EDGE_PASS", detail=info)
        except ValueError:
            pass
    return dict(status="EDGE_FAIL", detail=dict(stage=stage, error=log[-2000:]))


def reserved_group(req, stack):
    """Single-device jobs never reach torchrun. Hold every EP8 lock until process exit."""
    if req.get("reserved_ep8") is not True:
        return device_lock(stack, req["device"])
    if req["device"] not in range(8):
        raise ValueError("reserved EP8 requires logical device 0..7")
    return all(device_lock(stack, i) for i in range(8))


def backbone_smoke(d):
    # The pinned checker, outside the mutable candidate, produces eight rank
    # receipts. Its result has no authority over a model or service gate.
    folder = d / "v12-smoke"
    folder.mkdir()
    args = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        "--nproc-per-node=8",
        "-m",
        "mega.check_backbone",
        "ep8",
        str(folder),
    ]
    try:
        rc, log, fault = device_call(args, d, 1800, limit=12000, ep8=True)
        if fault:
            return dict(status="NPU_RUNTIME_ERROR", detail=log)
        if rc:
            return dict(status="DEV_FAIL", detail=log)
        rc, tail = call([sys.executable, "-m", "rsi.backbone_receipt", "ep8", str(folder)], d, 60)
        if rc:
            return dict(status="DEV_FAIL", detail=tail)
        summary = json.loads((folder / "summary.json").read_text())
        if summary["status"] != "SYNTHETIC_PASS":
            raise ValueError("invalid smoke verdict")
        return dict(
            status="SYNTHETIC_PASS",
            summary=summary,
            ranks=[json.loads((folder / f"rank{i}.json").read_text()) for i in range(8)],
        )
    except TimeoutError:
        return dict(status="NPU_TIMEOUT", detail="backbone40 EP8")
    except (ValueError, KeyError, OSError) as exc:
        return dict(status="DEV_FAIL", detail=str(exc))


def preflight(req, d, root, stack):
    reports = {}
    path = d / "build/reuse/manifest.json"
    packages = inventory(json.loads(path.read_text())) if path.is_file() else inventory()
    report = dict(packages=packages, builds=reports, model_verified=False, trace_verified=False)
    # Independent probes diagnose other groups even if one specialization fails.
    probe_paths = sorted((d / "build/reuse").glob("*_probe.asc"))
    sources = [p.relative_to(d).as_posix() for p in probe_paths] + ["csrc/target40.asc"]
    if (d / "csrc/chain_ep8.asc").is_file():
        sources.extend(["csrc/pod_ep8.asc", "csrc/chain_ep8.asc"])
    backbone = "csrc/backbone40.asc"
    if (d / backbone).is_file():
        sources.insert(0, backbone)
        report["backbone40"] = dict(launched=False, requires="reserved EP8", source=backbone)
    for source in sources:
        dest = "build/" + Path(source).stem + ".so"
        args = build_args(root, source, dest, reuse=True)
        try:
            rc, log = call(args, d, 600 if source == backbone else 240, limit=8000)
        except TimeoutError:
            reports[source] = dict(status="BUILD_TIMEOUT", command=args)
            continue
        reports[source] = dict(status="COMPILED" if not rc else "NPU_BUILD_FAIL", command=args, log=log)
        if not rc:
            reports[source]["binary_sha256"] = hashlib.sha256((d / dest).read_bytes()).hexdigest()
    if backbone in reports and reports[backbone]["status"] != "COMPILED":
        return dict(status=reports[backbone]["status"], detail=backbone, **report)
    main = reports["csrc/target40.asc"]
    if main["status"] != "COMPILED":
        return dict(status=main["status"], **report)
    if req.get("reserved_ep8"):
        pod = reports.get("csrc/pod_ep8.asc", {})
        if backbone not in reports or pod.get("status") != "COMPILED":
            return dict(
                status=pod.get("status", "DEV_INCOMPLETE") if backbone in reports else "DEV_INCOMPLETE",
                detail="need v12 and POD builds",
                **report,
            )
    if not reserved_group(req, stack):
        return dict(status="DEVICE_BUSY", **report)
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    os.environ["PYTHONPATH"] = str(d) + os.pathsep + os.environ.get("PYTHONPATH", "")
    if req.get("reserved_ep8") is True:
        trial = backbone_smoke(d)
        report["backbone40"] = trial
        if trial["status"] != "SYNTHETIC_PASS":
            return dict(status=trial["status"], detail=trial.get("detail"), **report)
    result = edge_check(d, req["device"])
    if result["status"] == "EDGE_PASS" and (d / "tests/target40/l2_l3_kv.py").is_file():
        report["cross_layer"] = {}
        report["flash_wo_b64"] = result["detail"]
        checks = ["l2_l3_kv", "l2_l3_attn"]
        if (d / "tests/target40/v7.py").is_file():
            checks.append("v7")
        for stage in checks:
            trial = pair_check(d, req["device"], stage)
            report["cross_layer"][stage] = trial
            if trial["status"] != "EDGE_PASS":
                return dict(**trial, **report)
    return dict(**result, **report)


def develop(req, d, root, stack):
    device = req["device"]
    if device < 0:
        raise ValueError("real device required for development")
    if not (d / "csrc/target40.asc").is_file():
        return dict(status="DEV_INCOMPLETE", detail="missing csrc/target40.asc")
    (d / "build").mkdir(exist_ok=True)
    try:
        # Keep the diagnostic exports, but compile the entire deployable
        # translation unit after every change, including at the first gate.
        source = "csrc/backbone40.asc" if (d / "csrc/backbone40.asc").is_file() else "csrc/target40.asc"
        args = build_args(root, source, "build/target40.so", reuse="device_tree" in req)
        rc, log = call(args, d, 600 if source.endswith("backbone40.asc") else 240)
    except TimeoutError:
        return dict(status="BUILD_TIMEOUT")
    if rc:
        return dict(status="NPU_BUILD_FAIL", detail=log)
    if req.get("reserved_ep8") is True:
        if source != "csrc/backbone40.asc" or "device_tree" not in req:
            return dict(status="DEV_INCOMPLETE", detail="EP8 requires the v12 translation unit")
        os.link(d / "build/target40.so", d / "build/backbone40.so")
        try:
            rc, log = call(build_args(root, "csrc/pod_ep8.asc", "build/pod_ep8.so", reuse=True), d, 240)
        except TimeoutError:
            return dict(status="BUILD_TIMEOUT")
        if rc:
            return dict(status="NPU_BUILD_FAIL", detail=log)
    if not reserved_group(req, stack):
        return dict(status="DEVICE_BUSY")
    # The independent author supplies the inputs and reference, never the first verdict.
    (d / "_rsi_l2_l3.py").write_text(req["cross_layer"], encoding="utf-8")
    (d / "_rsi_norm.py").write_text(req["numerics"], encoding="utf-8")
    results = {}
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    os.environ["PYTHONPATH"] = str(d) + os.pathsep + os.environ.get("PYTHONPATH", "")
    if req.get("reserved_ep8") is True:
        trial = backbone_smoke(d)
        if trial["status"] != "SYNTHETIC_PASS":
            return trial
        results["v12_smoke"] = trial
    if "device_tree" in req and "l2_l3_attn" in req["checks"]:
        edge = edge_check(d, device)
        if edge["status"] != "EDGE_PASS":
            return edge
        results["flash_wo_b64"] = edge["detail"]
        if (d / "tests/target40/v7.py").is_file():
            ab = pair_check(d, device, "v7")
            if ab["status"] != "EDGE_PASS":
                return ab
            results["v7"] = ab["detail"]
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
            rc, log, fault = device_call(
                [sys.executable, test, str(device), str(seed), *([name] if cross else [])],
                d,
                150,
            )
        except TimeoutError:
            return dict(status="NPU_TIMEOUT", detail=name)
        if fault:
            return dict(status="NPU_RUNTIME_ERROR", detail=log[-1000:])
        reports = [s[len(marker) :] for s in log.splitlines() if s.startswith(marker)]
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
    return dict(
        status="DEV_TESTS_PASS",
        detail=results,
        model_verified=False,
        trace_verified=False,
        binary_sha256=hashlib.sha256((d / "build/target40.so").read_bytes()).hexdigest(),
        command=args,
    )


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
                "docs/DEVICE_REUSE.md",
                "docs/POD_A4W4.md",
                "docs/L23_DEVICE.md",
                "docs/V12.md",
                "docs/V11.md",
                "docs/V10.md",
                "docs/V9.md",
                "docs/V8_REVIEW.md",
                "docs/V8.md",
                "docs/V7.md",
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
            if mode not in ("custom", "develop", "preflight")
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
        if "device_tree" in req:
            unpack_device(d, req["device_tree"])
        if mode == "preflight":
            if device < 0 or "device_tree" not in req:
                raise ValueError("preflight needs verified headers and assigned NPU")
            return preflight(req, d, root, stack)
        if mode in ("custom", "develop"):
            for files in (req.get("parent") or {}, req["files"]):
                if any(
                    Path(rel).is_absolute() or ".." in Path(rel).parts or Path(rel).parts[:1] == ("build",)
                    for rel in files
                ):
                    raise ValueError("candidate cannot overlay build inputs")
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
    if "device_tree" in req:
        result["device_sha"] = req["device_tree"]["sha"]
    result["trial_id"] = req.get("trial_id")
    result["sha"] = req.get("sha")
    print("MEGA_RECEIPT=" + json.dumps(result, ensure_ascii=True), flush=True)
