"""Regression tests for the numerical study, no simulator required."""

import numpy as np
import pytest
from stage1.planning.reference import (
    corridor,
    reference,
    required_wrench,
    rotation,
    norm,
)
from stage1.planning.evaluate import reversals, violations

START = np.array(
    [7.9068084, 0.98631686, -1.9690773, 0.98829514, 0.06954057, -0.08692571, 0.10431086]
)
GOAL = np.array([-0.5648086, -0.06895772, 0, 1, 0, 0, 0])
AXIS = np.array([1.0, 0, 0])
T = np.arange(9001) * 0.003


@pytest.mark.parametrize("kind,duration", [("A", 23.63344), ("B", 25.03411)])
def test_reproduce_plan(kind, duration):
    plan = reference(kind, T, START, GOAL, AXIS)
    assert plan["duration"] == pytest.approx(duration, abs=0.0001)
    np.testing.assert_allclose(plan["ref"][0], START, atol=1e-7)
    np.testing.assert_allclose(plan["ref"][-1], GOAL, atol=1e-7)
    np.testing.assert_allclose(plan["v"][[0, -1]], 0, atol=1e-8)
    np.testing.assert_allclose(plan["omega"][[0, -1]], 0, atol=1e-8)
    assert norm(plan["a"]).max() < 0.15
    assert norm(plan["omega"]).max() < 0.04
    r = rotation(plan["ref"][:, 3:])
    np.testing.assert_allclose(
        (r[:-1].inv() * r[1:]).as_rotvec() / 0.003,
        (plan["omega"][:-1] + plan["omega"][1:]) / 2,
        atol=1e-8,
    )
    p = plan["ref"][:, :3]
    np.testing.assert_allclose(
        np.diff(p, axis=0) / 0.003, (plan["v"][:-1] + plan["v"][1:]) / 2, atol=0.0001
    )
    _, m = corridor(plan["ref"], plan["v"], plan["omega"], GOAL, AXIS)
    if kind == "A":
        assert violations(m).sum() * 0.003 == pytest.approx(6.855)
    else:
        assert not violations(m).any()
        wrench = required_wrench(
            plan, 516.713, np.array([0.982845, 0.078292, 0.102403])
        )
        assert abs(wrench[:, :3]).max() == pytest.approx(62.272, abs=0.002)
        assert abs(wrench[:, 3:]).max() == pytest.approx(38.828, abs=0.002)


def test_nonzero_transverse_recovery_and_short_range_rejection():
    p = reference("B", T, START, GOAL, AXIS)
    assert p["v"][500, 0] == 0 and norm(p["v"][500, 1:]) > 0
    with pytest.raises(ValueError):
        reference("B", T, GOAL, GOAL, AXIS)


def test_deadband_does_not_count_noise_as_oscillation():
    assert reversals(np.array([1.0, -0.00001, 0.5, 0.00001, -0.5]), 0.002) == 1
