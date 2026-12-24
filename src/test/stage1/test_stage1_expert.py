"""Analytic, frame and frozen H1 regressions. No simulator required."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from stage1.planning import Constraints, ExpertPlanner, h1_setpoints
from stage1.planning.benchmark import AXIS, GOAL, distribution, make_pose
from stage1.planning.reference import corridor, reference, rotation

PLANNER = ExpertPlanner()
C = Constraints(axis=AXIS)
START = np.array(
    [7.9068084, 0.98631686, -1.9690773, 0.98829514, 0.06954057, -0.08692571, 0.10431086]
)


@pytest.mark.parametrize(
    "kind,brake,duration", [("B1", 0.05, 1.25), ("B2", 0.065, 1.625)]
)
def test_braking(kind, brake, duration):
    T = reference(kind, np.array([0.0]), START, GOAL, AXIS)["duration"]
    t = np.r_[0.0, T - duration, T - duration / 2, T, T + 1]
    p = reference(kind, t, START, GOAL, AXIS)
    s = (p["ref"][:, :3] - GOAL[:3]) @ AXIS
    np.testing.assert_allclose(s[[1, 3, 4]], [brake, 0, 0], atol=1e-12)
    np.testing.assert_allclose(p["v"][1:] @ AXIS, [-0.08, -0.04, 0, 0], atol=1e-12)
    np.testing.assert_allclose(
        p["a"][1:] @ AXIS, [0, 0.12 / duration, 0, 0], atol=1e-12
    )


@pytest.mark.parametrize(
    "s,f,angle",
    [
        (0, 0, 0),
        (0, 0.95, 1),
        (0.01, 0, 0),
        (0.35, 0.95, 3),
        (2, 0.95, 10),
        (3.381666666666667, 0, 0),
        (5, 0.95, 18),
        (8.7, 0.95, 18),
        (9, 0.95, 18),
    ],
)
def test_short_and_long(s, f, angle):
    start = make_pose(s, f, 1.0, angle, np.array([1.0, -1.0, 1.0]))
    r = PLANNER.plan(start, GOAL, C)
    assert r.feasible, r
    tr = r.trajectory
    assert not r.reason and tr.duration + 1.02 <= 27
    json.dumps(r.metadata, allow_nan=False)
    t = np.r_[np.arange(0.0, tr.duration, 0.001), tr.duration, tr.duration + 1]
    p = tr.kinematics(t)
    np.testing.assert_allclose(p["ref"][[0, -2, -1]], [start, GOAL, GOAL], atol=1e-10)
    for key in ["v", "omega"]:
        np.testing.assert_allclose(p[key][[0, -2, -1]], 0.0, atol=1e-10)
    _, m = corridor(p["ref"], p["v"], p["omega"], GOAL, AXIS)
    assert min(x.min() for x in m.values()) >= -1e-6
    assert np.all(np.diff(tr.times) > 0)
    if s < 3:
        assert max(tr.speeds) < 0.58


def test_frames_clock_and_player():
    start = START.copy()
    start[3:] *= -1
    r = PLANNER.plan(start, GOAL, C, timestamp=12.5)
    tr = r.trajectory
    assert tr.timestamp == 12.5
    t = np.arange(9001) * 0.003
    local = tr.sample_local(t)
    world = tr.sample(t)
    np.testing.assert_allclose(local[0], [0, 0, 0, 1, 0, 0, 0], atol=1e-12)
    base = rotation(start[3:])
    np.testing.assert_allclose(
        base.apply(local[:, :3]) + start[:3], world[:, :3], atol=1e-12
    )
    np.testing.assert_allclose(
        (base * rotation(local[:, 3:])).as_quat(scalar_first=True),
        world[:, 3:],
        atol=1e-12,
    )
    assert ((world[1:, 3:] * world[:-1, 3:]).sum(axis=1) > 0).all()
    offset = [-0.35, 0.75, 0.2]
    rot = Rotation.from_euler("xyz", [0.2, 0.1, -0.3])
    link = np.r_[
        start[:3] + base.apply(offset), (base * rot).as_quat(scalar_first=True)
    ]
    cmd = h1_setpoints(tr, link, np.arange(9000))
    rw = rotation(world[1:, 3:])
    np.testing.assert_allclose(
        cmd,
        np.c_[world[1:, :3] + rw.apply(offset), (rw * rot).as_euler("xyz")],
        atol=1e-12,
    )
    np.testing.assert_allclose(h1_setpoints(tr, link, 0), cmd[0], atol=1e-12)
    np.testing.assert_allclose(tr.sample(tr.duration + 100), world[-1])
    with pytest.raises(ValueError):
        tr.sample(-1)


@pytest.mark.parametrize(
    "s,f,angle,reason",
    [
        (-1, 0, 0, "initial_axial"),
        (2, 1.2, 0, "initial_cone"),
        (2, 0, 18, "initial_attitude"),
        (11, 0, 0, "time_budget"),
    ],
)
def test_geometric_rejections(s, f, angle, reason):
    r = PLANNER.plan(make_pose(s, f, 0, angle, np.array([0, 1, 0])), GOAL, C)
    assert not r.feasible and r.reason == reason and r.trajectory is None


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        (dict(initial_twist=[1] * 6), "nonzero_initial_twist"),
        (dict(target_twist=[1] * 6), "moving_target"),
        (dict(constraints=Constraints(axis=(0, 0, 0))), "invalid_axis"),
        (dict(constraints=Constraints(hold_s=0.5)), "invalid_constraints"),
        (dict(constraints=Constraints(force_N=1)), "force_N"),
        (dict(constraints=Constraints(torque_Nm=1)), "torque_Nm"),
        (dict(constraints=Constraints(budget_s=22)), "time_budget"),
    ],
)
def test_limits(kwargs, reason):
    r = PLANNER.plan(START, GOAL, **kwargs)
    assert r.reason == reason and r.trajectory is None


def test_distribution_and_invalid_inputs():
    rows = list(distribution())
    assert len(rows) == 1000 and len({tuple(r["layer"]) for r in rows}) == 100
    assert rows[0] == next(distribution())
    assert PLANNER.plan([np.nan] * 7, GOAL).reason == "invalid_pose"
    assert PLANNER.plan(np.zeros(7), GOAL).reason == "invalid_pose"
