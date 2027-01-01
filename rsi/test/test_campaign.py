"""Simulate provider and board receipts. Never claim these are Ascend measurements."""

import copy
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


@pytest.mark.parametrize("target", [115, None])
def test_default_mission_continues_from_l2_l3(tmp_path, target):
    mission = loop.load(ROOT / "mission.json")
    a = SimpleNamespace(
        state=tmp_path,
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
            return '{"accept":true,"reason":"fixture"}'
        if role == "tester":
            matches = [g for g in mission["gates"] if campaign.test_path(g) in prompt]
            assert len(matches) == 1
            loop.write(cwd / campaign.test_path(matches[0]), "fake-DEV-test")
        if role == "worker":
            assert not (cwd / loop.BODY).exists()
            assert "docs/MegaKernel_B64_EP8.md" in prompt
            loop.write(cwd / "csrc/target40.asc", "fake-device-program-" + cwd.parent.name)
        return "{}"

    def fake_remote(a, m, mode, dev, **kw):
        if mode == "snapshot":
            return dict(status="SNAPSHOT", files={})
        if mode == "probe":
            return dict(status="READY")
        assert mode != "judge"
        if mode == "develop":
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
            return dict(
                status="GATE_PASS",
                detail=dict(
                    baseline_kind=comparisons[-1],
                    guards_passed=True,
                    paired_significant=True,
                    baseline=100 if native else 120,
                    candidate=120 if native else 110,
                    proof=proof(),
                ),
            )
        raise AssertionError(mode)

    with mock.patch.object(loop, "ask", fake_agent), mock.patch.object(loop, "remote", fake_remote):
        loop.run(a, copy.deepcopy(mission))
        status = loop.load(tmp_path / "STATUS.json")
        assert status["status"] == "WAIT_SERVICE_JUDGE"
        assert status["k"]["gate"] == "service"
        assert status["next_gate"] == "throughput" and not status["service_verified"]
        assert checks[0] == checks[1] == ["l2_l3"]
        assert [g["name"] for g in mission["gates"] if g["kind"] == "develop"] == checks[-1]
        assert len(reviewed) == len(checks)
        assert checks[-1] == [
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
            assert s["depth"] == 10 and comparisons == ["vllm_ascend"]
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
