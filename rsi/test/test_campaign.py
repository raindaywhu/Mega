"""Simulate provider and board receipts. Never claim these are Ascend measurements."""

import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import campaign  # noqa: E402
import loop  # noqa: E402
import numerics  # noqa: E402


@pytest.fixture
def fake_bundle(tmp_path, monkeypatch):
    manifest = loop.upstream
    fixture = {name: "def original(): pass" for name in manifest.HASHES}
    monkeypatch.setattr(manifest, "HASHES", {key: manifest.digest(value) for key, value in fixture.items()})

    def fake_device(bank):
        manifest.verify(bank)
        data = {"manifest.json": "{}", "include/verified.hpp": "// fake include"}
        return dict(files=data, sha=loop.stages.fingerprint(data))

    monkeypatch.setattr(loop.stages, "package", fake_device)
    root = tmp_path / "upstream-cache"
    loop.write(root / "files.json", fixture)
    return root


def primary(cwd):
    meta = loop.load(cwd.parent / "upstream.json")
    return loop.upstream.LOCK["groups"][meta["focus"][0]]


def fake_program(cwd):
    assert (cwd / "build/reuse/include/verified.hpp").is_file()
    assert (cwd / "device-preflight.json").is_file()
    loop.write(cwd / campaign.PLAN, [dict(id="fixture", rank=0, unit="AIC", core=0)])
    return cwd.parent.name + "\n" + "\n".join(names[0] + "();" for names in loop.stages.CALLS.values())


def fake_review(cwd):
    assert (cwd / "upstream/INDEX.md").read_text().startswith("# ")
    src = next(k for k in primary(cwd) if "/tests/" not in k and (cwd / "upstream" / k).is_file())
    return json.dumps(dict(accept=True, reason="fixture", source=src, adaptation="test fixture"))


def fake_test(cwd):
    assert (cwd / "upstream/INDEX.md").read_text().startswith("# ")
    key = next(k for k in primary(cwd) if "/tests/" in k and (cwd / "upstream" / k).is_file())
    return "# upstream-test: " + key + "::original"


def proof():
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
    fields = dict.fromkeys(required, True)
    fields.update(
        stack_id="test-stack",
        precision_id="test-precision",
        moe_backend="dg",
        candidate_moe_backend="test-ep8",
        moe_trace="simulated",
        routed_precision="W4A4",
        native_routed_precision="W4A4",
        shared_precision="test",
        native_backend="flashmla_deepselect",
        survey_id="test-survey",
        baseline_survey=dict(
            cann=dict(eligible=True, trace="c", tokens_s_card=92),
            flashmla_deepselect=dict(eligible=True, trace="f", tokens_s_card=96),
        ),
        metric="committed_output_tokens_per_s_per_card",
        pairing="ABBA",
        pairs=4,
        ttft_p95_ms=8,
        tpot_p95_ms=3,
        ttft_limit_ms=9,
        tpot_limit_ms=4,
        dp=8,
        tp=1,
        ep=8,
        batch_per_rank=64,
        world_size=8,
        ranks=[dict(rank=i, launches=1, layers=list(range(40)), trace="simulated") for i in range(8)],
    )
    return fields


def service_report(native, b, c, seed=12, significant=True):
    return dict(
        status="GATE_PASS",
        detail=dict(
            passed=True,
            seed=seed,
            evidence="native" if native else "parent",
            baseline_kind="vllm_ascend" if native else "incumbent",
            guards_passed=True,
            paired_significant=significant,
            baseline=b,
            candidate=c,
            abba=[[b, c, c, b] for _ in range(4)],
            proof=dict(proof(), workload_id="fixed-run", holdout_passed=True),
        ),
    )


def test_proof_rejects_mismatches():
    assert campaign.service_evidence(dict(proof=proof()))
    for key, bad in dict(
        no_stubs=False,
        ttft_limit_ms=7,
        metric="queries",
        world_size=3,
        moe_communication=False,
        quality=False,
        no_fallback=False,
        pairing="AA",
    ).items():
        p = proof()
        p[key] = bad
        assert not campaign.service_evidence(dict(proof=p))
    for key, bad in [("layers", list(range(39))), ("launches", 2), ("rank", 0), ("trace", "")]:
        case = proof()
        case["ranks"][1][key] = bad
        assert not campaign.service_evidence(dict(proof=case))


def test_rms_independent_oracle():
    import torch

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        g = torch.Generator().manual_seed(7)
        x = torch.randn(2, 5120, generator=g).bfloat16()
        x[-1].zero_()
        w = (0.95 + torch.rand(40, 5120, generator=g) * 0.1).bfloat16()
        vals = []
        for i in range(40):
            vals.append(
                torch.nn.functional.rms_norm(
                    (vals[-1] if vals else x).float(), (5120,), w[i].float(), 1e-6
                ).bfloat16()
            )
        y = torch.stack(vals)
        assert numerics.check_trace(x, w, y) < 0.025
        y[24, 1, 7] = 1
        with pytest.raises(AssertionError, match="L24 row=1 col=7"):
            numerics.check_trace(x, w, y)
    finally:
        torch.set_num_threads(old)


def test_ep8_early_fault_blocks_resume(tmp_path, fake_bundle, monkeypatch):
    import remote

    mission = loop.load(ROOT / "mission.json")
    a = SimpleNamespace(
        state=tmp_path,
        upstream=fake_bundle,
        device=0,
        reserved_ep8=True,
        local=False,
        env="",
        repo="/test",
        ssh="fake",
        confirm_idle=False,
        rounds=1,
        deadline=time.time() + 60,
        service_judge="",
        service_sha256="",
        target=None,
    )

    def fake_remote(a, m, mode, dev, **kw):
        if mode == "snapshot":
            return dict(status="SNAPSHOT", files={})
        if mode == "probe":
            return dict(status="READY")
        assert mode == "preflight"
        with mock.patch.object(remote.sp, "Popen") as proc:
            proc.return_value.returncode = 1
            proc.return_value.communicate.return_value = (b"error=507014\n" + b"x" * 14000, None)
            return remote.backbone_smoke(tmp_path)

    monkeypatch.setattr(loop, "remote", fake_remote)
    monkeypatch.setattr(loop, "ask", lambda *_: pytest.fail("device failure must precede repair"))
    loop.run(a, mission)
    saved = loop.load(tmp_path / "state.json")
    assert saved["status"] == "NPU_RUNTIME_ERROR" and saved["unsafe"] is True
    assert saved["pending"] is None and saved["round"] == 0 and "507014" in saved["feedback"]
    monkeypatch.setattr(loop, "remote", lambda *_: pytest.fail("no probe before health check"))
    with pytest.raises(RuntimeError, match="health check"):
        loop.run(a, mission)


@pytest.mark.parametrize("target", [115, None])
def test_default_mission_continues_from_l2_l3(tmp_path, target, fake_bundle):
    mission = loop.load(ROOT / "mission.json")
    a = SimpleNamespace(
        state=tmp_path,
        upstream=fake_bundle,
        device=1,
        local=False,
        env="",
        repo="/test",
        ssh="fake",
        confirm_idle=False,
        rounds=30,
        deadline=time.time() + 180,
        service_judge="",
        service_sha256="",
        target=None,
    )
    reviewed = []
    checks = []
    comparisons = []
    rejected = False

    def fake_agent(a, role, prompt, cwd):
        nonlocal rejected
        if role == "planner":
            return '{"hypothesis":"test","mechanism":"test"}'
        if role == "reviewer":
            reviewed.append(cwd)
            if not rejected:
                rejected = True
                return '{"accept":false,"reason":"retry the first production change"}'
            return fake_review(cwd)
        if role == "tester":
            matches = [g for g in mission["gates"] if campaign.test_path(g) in prompt]
            assert len(matches) == 1
            loop.write(cwd / campaign.test_path(matches[0]), fake_test(cwd))
        if role == "worker":
            assert not (cwd / loop.BODY).exists()
            assert "docs/MegaKernel_B64_EP8.md" in prompt
            assert "upstream/INDEX.md" in prompt
            index = (cwd / "upstream/INDEX.md").read_text()
            if "l2_l3_kv" in index:
                assert "test_mega_moe.py" not in index
            (cwd / "upstream/INDEX.md").write_text("worker changed this")
            (cwd / "upstream/fake.py").write_text("do not transmit")
            loop.write(cwd / "csrc/target40.asc", "fake-device-program-" + fake_program(cwd))
        return "{}"

    def fake_remote(a, m, mode, dev, **kw):
        if mode == "snapshot":
            return dict(status="SNAPSHOT", files={})
        if mode == "probe":
            return dict(status="READY")
        assert mode != "judge"
        if mode == "preflight":
            assert a.device_tree["files"]["manifest.json"] == "{}"
            return dict(status="NPU_BUILD_FAIL", builds={"mock": "repair me"})
        if mode == "develop":
            assert not any(name.startswith("upstream/") for name in kw["files"])
            checks.append(kw["checks"])
            assert "csrc/target40.asc" in kw["files"]
            assert kw["layer_checks"]["l2_l3"] == [2, 3]
            assert kw["layer_checks"]["backbone40"] == list(range(40))
            assert kw["cross_layer"] == (ROOT / "l2_l3.py").read_text()
            for name in checks[-1]:
                assert "tests/target40/" + name + ".py" in kw["files"]
            return dict(status="DEV_TESTS_PASS", detail={})
        if mode == "custom":
            native = kw["parent"] is None
            comparisons.append("vllm_ascend" if native else "incumbent")
            if not native:
                assert kw["parent"] != kw["files"]
            return service_report(native, 100 if native else 120, 120 if native else 110, kw["seed"])
        raise AssertionError(mode)

    with mock.patch.object(loop, "ask", fake_agent), mock.patch.object(loop, "remote", fake_remote):
        loop.run(a, copy.deepcopy(mission))
        status = loop.load(tmp_path / "STATUS.json")
        assert status["status"] == "WAIT_SERVICE_JUDGE"
        assert status["preflight"] == "NPU_BUILD_FAIL"
        assert loop.load(tmp_path / "round-0001/device-reuse.json")["operators"]["score"]["sites"]
        assert status["k"]["gate"] == "service"
        assert status["next_gate"] == "throughput" and not status["service_verified"]
        assert checks[0] == checks[1] == ["l2_l3_kv"]
        assert [g["name"] for g in mission["gates"] if g["kind"] == "develop"] == checks[-1]
        assert len(reviewed) == len(checks)
        assert checks[-1] == [
            "l2_l3_kv",
            "l2_l3_attn",
            "l2_l3",
            "l0_l3",
            "l14",
            "l19_l25",
            "l37_l39",
            "exchange40",
            "backbone40",
            "generation",
            "service",
        ]
        assert loop.load(tmp_path / "memory.json")[0]["status"] == "REVIEW_REJECTED"
        a.service_judge = "/independent/test.py"
        a.service_sha256 = "1" * 64
        a.target = target
        a.rounds = status["round"] + 2
        loop.run(a, copy.deepcopy(mission))
        s = loop.load(tmp_path / "STATUS.json")
        assert s["service_verified"] and s["k"]["metric"] == 120
        if target is not None:
            assert s["depth"] == 12 and comparisons == ["vllm_ascend"]
        else:
            assert s["status"] == "BUDGET_ENDED" and s["next_gate"] == "throughput"
            assert comparisons == ["vllm_ascend", "incumbent"]
            assert loop.load(tmp_path / "memory.json")[-1]["status"] == "SEARCH_REJECTED"


def test_local_references_are_not_candidate_sources(tmp_path):
    refs = tmp_path / "references"
    refs.mkdir()
    (refs / "model.py").write_text("dim=5120")
    base = campaign.references(refs)
    assert base == {"references/model.py": "dim=5120"}
    candidate = {}
    campaign.collect(tmp_path, base, candidate, loop.source)
    assert candidate == {}
    (refs / ".config").write_text("private")
    with pytest.raises(ValueError):
        campaign.references(refs)


def test_missing_service_proof_cannot_promote():
    mission = loop.load(ROOT / "mission.json")
    a = SimpleNamespace(device=1, service_judge="test", service_sha256="b" * 64)
    with mock.patch.object(
        loop,
        "remote",
        return_value=dict(
            status="GATE_PASS",
            detail=dict(guards_passed=True, paired_significant=True, baseline=100, candidate=500),
        ),
    ):
        assert (
            loop.evaluate(a, mission, mission["gates"][-1], {}, 1, {})["status"]
            == "SERVICE_EVIDENCE_INCOMPLETE"
        )


def test_promotion_checks_per_rank_batch_and_ep():
    topology = loop.load(ROOT / "mission.json")["gates"][-1]["topology"]
    assert campaign.service_evidence(dict(proof=proof()), topology)
    for k, v in {"ep": 1, "tp": 8, "dp": 1, "batch_per_rank": 8, "world_size": 1}.items():
        p = proof()
        p[k] = v
        assert not campaign.service_evidence(dict(proof=p), topology)


def test_frontier_below_native_keeps_learning(tmp_path, monkeypatch, fake_bundle):
    mission = loop.load(ROOT / "mission.json")
    mission["gates"] = mission["gates"][-2:]
    a = SimpleNamespace(
        state=tmp_path,
        upstream=fake_bundle,
        device=1,
        local=False,
        env="",
        repo="/test",
        ssh="fake",
        confirm_idle=False,
        rounds=2,
        deadline=time.time() + 180,
        service_judge="/test.py",
        service_sha256="b" * 64,
        target=85,
    )
    scores = iter([(True, 100, 80), (False, 80, 90), (True, 100, 90), (False, 90, 105), (True, 100, 105)])
    seeds = []

    def agent(a, role, prompt, cwd):
        if role == "planner":
            return '{"hypothesis":"test","mechanism":"test"}'
        if role == "reviewer":
            return fake_review(cwd)
        if role == "worker":
            loop.write(cwd / "csrc/target40.asc", fake_program(cwd))
        if role == "tester":
            loop.write(cwd / "tests/target40/service.py", fake_test(cwd))
        return "{}"

    def board(a, m, mode, dev, **kw):
        if mode == "snapshot":
            return dict(status="SNAPSHOT", files={})
        if mode == "probe":
            return dict(status="READY")
        if mode == "preflight":
            assert a.device_tree["files"]["manifest.json"] == "{}"
            return dict(status="NPU_BUILD_FAIL", builds={"mock": "repair me"})
        if mode == "develop":
            return dict(status="DEV_TESTS_PASS", detail={})
        assert mode == "custom"
        native, b, c = next(scores)
        assert native == (kw["parent"] is None)
        seeds.append(kw["seed"])
        return service_report(native, b, c, kw["seed"], significant=c > b)

    monkeypatch.setattr(loop, "ask", agent)
    monkeypatch.setattr(loop, "remote", board)
    for a.rounds, score in enumerate([80, 90, 105], 2):
        loop.run(a, copy.deepcopy(mission))
        s = loop.load(tmp_path / "STATUS.json")
        assert s["k"]["metric"] == score
        if score <= 100:
            assert s["k"]["scope"] == "measured_only" and s["service_verified"] is False
            assert s["next_gate"] == "throughput" and s["k"]["native_gain"] < 0
        else:
            assert s["k"]["scope"] == "verified_service" and s["service_verified"] is True
            assert s["status"] == "ALL_DECLARED_GATES_PASSED"
    assert len(seeds) == 5 and seeds[1] == seeds[2] and seeds[3] == seeds[4]


@pytest.mark.parametrize(
    "defect", ["seed", "workload", "guard", "sample", "median", "holdout", "receipt", "pairs"]
)
def test_service_rejects_malformed_and_reused_evidence(defect):
    gate = loop.load(ROOT / "mission.json")["gates"][-1]
    result = service_report(True, 100, 110)
    q = result["detail"]
    if defect == "seed":
        q["seed"] = 13
    elif defect == "workload":
        q["proof"]["workload_id"] = "other"
    elif defect == "guard":
        q["guards_passed"] = False
    elif defect == "sample":
        q["abba"][0][1] = -1
    elif defect == "median":
        q["candidate"] = 200
    elif defect == "holdout":
        del q["proof"]["holdout_passed"]
    elif defect == "receipt":
        q["evidence"] = "parent"
    elif defect == "pairs":
        q["proof"]["pairs"] += 1
    trial = campaign.compare_service(
        gate, 12, {"x": 1}, lambda p: service_report(False, 90, 110) if p else result
    )
    assert trial["status"] == "SERVICE_EVIDENCE_INCOMPLETE"


def test_previous_native_winner_protected_and_paired_direction_checked():
    gate = loop.load(ROOT / "mission.json")["gates"][-1]
    trial = campaign.compare_service(
        dict(gate, verified=True),
        12,
        {"x": 1},
        lambda p: (
            service_report(False, 90, 110) if p else service_report(True, 100, 110, significant=False)
        ),
    )
    assert trial["status"] == "SEARCH_REJECTED"
    # Positive ratio of medians alone can mask losses in most paired blocks.
    q = service_report(True, 100, 101)["detail"]
    q["abba"] = [[10, 9, 9, 10], [100, 99, 99, 100], [100, 200, 200, 100], [150, 103, 103, 150]]
    res = campaign.paired_result(q, gate, "vllm_ascend", 12)
    assert res["gain"] > 0 and res["paired_gain"] < 0 and not res["won"]


def test_preflight_bad_overlay():
    assert "missing" in campaign.invalid_source({})
    assert "x.py:1" in campaign.invalid_source({"csrc/target40.asc": "x", "x.py": "def broken("})


def test_pinned_context_isolation(fake_bundle):
    u = loop.upstream
    files = u.read_bundle(fake_bundle)
    gates = loop.load(ROOT / "mission.json")["gates"]
    assert {path for g in gates for path in u.manifest(g)["files"]} == set(u.HASHES)
    kv = u.for_gate(files, gates[0])
    ep = u.for_gate(files, gates[7])
    test = "deepgemm/tests/test_mega_moe.py"
    assert "upstream/" + test in ep and "upstream/" + test not in kv
    receipt = "# upstream-test: " + test + "::original"
    assert u.test_receipt(ep, receipt, gates[7]) == [(test, "original")]
    for invalid in ("", receipt.replace("original", "invented"), receipt.replace("test_mega_moe", "fake")):
        with pytest.raises(ValueError):
            u.test_receipt(ep, invalid, gates[7])
    with pytest.raises(ValueError):
        u.test_receipt(kv, receipt, gates[0])
    with pytest.raises(ValueError):
        u.review_receipt(ep, dict(source=test, adaptation="ok"), gates[7])
    with pytest.raises(ValueError, match="need a test"):
        u.test_receipt(
            kv, "# upstream-test: vllm/tests/ut/models/test_deepseek_v41_layer_plan.py::original", gates[0]
        )
    files[test] += "\n# tampered"
    loop.write(fake_bundle / "files.json", files)
    with pytest.raises(ValueError, match="unverified"):
        u.read_bundle(fake_bundle)


def test_native_survey_fastest_and_identity():
    gate = loop.load(ROOT / "mission.json")["gates"][-1]
    result = service_report(True, 100, 110)["detail"]
    valid = campaign.paired_result(result, gate, "vllm_ascend", 12)
    p = result["proof"]
    p["native_backend"] = "cann"
    with pytest.raises(ValueError, match="fastest"):
        campaign.paired_result(result, gate, "vllm_ascend", 12)
    p["baseline_survey"]["flashmla_deepselect"] = {"eligible": False}
    with pytest.raises(ValueError, match="reason"):
        campaign.paired_result(result, gate, "vllm_ascend", 12)
    p["baseline_survey"]["flashmla_deepselect"]["reason"] = "missing deployed backend"
    assert campaign.paired_result(result, gate, "vllm_ascend", 12)["won"]
    with pytest.raises(ValueError):
        campaign.paired_result(result, dict(gate, contract=valid["contract"]), "vllm_ascend", 12)
    p["baseline_survey"]["cann"]["tokens_s_card"] = float("nan")
    with pytest.raises(ValueError):
        campaign.paired_result(result, gate, "vllm_ascend", 12)


@pytest.mark.parametrize(
    "key",
    [
        "routed_precision",
        "native_routed_precision",
        "moe_trace",
        "shared_precision",
        "candidate_moe_backend",
    ],
)
def test_w4a8_control_does_not_promote(key):
    gate = loop.load(ROOT / "mission.json")["gates"][-1]
    result = service_report(True, 100, 110)["detail"]
    result["proof"][key] = "W4A8" if "routed" in key else ""
    with pytest.raises(ValueError, match="MoE precision"):
        campaign.paired_result(result, gate, "vllm_ascend", 12)
