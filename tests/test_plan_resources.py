"""Static jobs need existing ordering edges to share a compute role or scratch."""

import pytest

from plans.generate import PLANS, check_exclusive, verify


def test_each_plan_has_one_ordered_job_stream_per_role():
    for _, depth, drain, _, cube, vec in PLANS:
        roles = verify(depth, cube, vec, 3, drain)
        assert list(roles) == ["AIC", "AIV0", "AIV1"]
        assert roles["AIV1"] == [("G", i) for i in range(6)]
        for role, seq in (("AIC", cube), ("AIV0", vec)):
            assert roles[role] == [
                (job[0], base + int(job[1])) for base in (0, 2, 4) for job in seq.split()
            ]


@pytest.mark.parametrize(
    ("resource", "a", "b"), [("AIC", "Q", "P"), ("AIV0", "F", "U"), ("AIV1", "G", "G")]
)
def test_an_arbitrary_topological_sort_is_not_an_ordering_edge(resource, a, b):
    with pytest.raises(ValueError, match=resource + " contention"):
        check_exclusive({(a, 0): set(), (b, 1): set()})


def test_one_scratch_requires_time_sharing():
    # A single L1 slot forces G1 after P0, which follows F0. With two slots
    # F0 and G1 can be active independently and cannot share a scratch region.
    extra = {"scratch": "GF"}
    roles = verify(1, "Q0 P0 Q1 P1", "F0 U0 F1 U1", 2, extra_exclusive=extra)
    assert roles["scratch"] == [(op, i) for i in range(4) for op in "GF"]
    with pytest.raises(ValueError, match="scratch contention"):
        verify(2, "Q0 Q1 P0 P1", "F0 F1 U0 U1", 2, extra_exclusive=extra)


def test_resource_checks_cannot_replace_the_hardware_roles():
    with pytest.raises(ValueError, match="invalid exclusive resource"):
        check_exclusive({}, {"AIV0": "G"})
    with pytest.raises(ValueError, match="unassigned job"):
        check_exclusive({("X", 0): set()})
