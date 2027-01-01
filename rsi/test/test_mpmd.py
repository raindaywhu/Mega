"""A finite transition with two consumers on different ranks."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign  # noqa: E402
import mpmd  # noqa: E402


def transition():
    return [
        dict(id="L2", unit="AIV", rank=0, core=0, writes=["r0.kv"]),
        dict(id="local", unit="AIC", rank=0, core=0, after=["L2"], reads={"r0.kv": "L2"}),
        dict(id="peer", unit="AIV", rank=1, core=0, after=["L2"], reads={"r0.kv": "L2"}),
        dict(id="next", unit="AIV", rank=0, core=0, after=["local", "peer"], writes=["r0.kv"]),
    ]


def test_order_independent_of_input_list_and_not_global():
    assert mpmd.verify(transition()[::-1]) == dict(jobs=4, physical_units=3, slots=1)


@pytest.mark.parametrize(
    "defect", ["contention", "premature reuse", "cyclic", "stale", "unknown", "duplicate"]
)
def test_preflight_hazards(defect):
    jobs = transition()
    if defect == "contention":
        jobs[2].update(unit="AIC", rank=0)
    if defect == "premature reuse":
        jobs[-1]["after"] = ["local"]
    if defect == "cyclic":
        jobs[0]["after"] = ["next"]
    if defect == "stale":
        jobs[1]["reads"]["r0.kv"] = "old"
    if defect == "unknown":
        jobs[1]["after"] = ["old"]
    if defect == "duplicate":
        jobs.append(jobs[0])
    err = campaign.invalid_source({campaign.PLAN: json.dumps(jobs)}, {"csrc/target40.asc": "kernel"})
    assert defect in err
