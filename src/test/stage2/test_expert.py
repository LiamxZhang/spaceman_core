"""Unit checks for M0-M2. No simulation or renderer required."""

import numpy as np
from scipy.spatial.transform import Rotation

from stage2.execution import score
from stage2.expert import (
    AMAX,
    DT,
    VMAX,
    compose,
    disturbances,
    errors,
    interpolate,
    inverse,
    perturb,
    rotation,
    waypoints,
    wxyz,
)
from stage2.validate import marker_check, summarize


def test_handoff_sampling():
    d = disturbances(30000, 42)
    np.testing.assert_array_equal(d[:17], disturbances(10, 42))
    np.testing.assert_allclose(d[1:7:2, :3], 0.06 * np.eye(3))
    np.testing.assert_allclose(d[2:7:2], -d[1:7:2])
    assert abs(np.linalg.norm(d[7:, :3], axis=1).mean() - 0.06) < 0.001
    assert abs(d[7:, 3:].std() - 0.0017) < 0.00005
    nominal = np.array(
        [[2.0, 3.0, 4.0, *wxyz(Rotation.from_euler("z", 90, degrees=True))]]
    )
    np.testing.assert_allclose(perturb(nominal, d[1:2])[0, :3], [2.0, 3.06, 4.0])


def test_wrist_marker_pixel_center_and_absence():
    rgb = np.zeros((2, 3, 16, 16), dtype=np.uint8)
    rgb[0, 0, 4:6, 8:10] = 100
    offset = marker_check(rgb, np.array([[9 / 16, 5 / 16], [0.5, 0.5]]))
    assert offset[0] == 0 and np.isinf(offset[1])


def test_tool_transform_and_local_labels():
    rng = np.random.default_rng(42)

    def poses():
        return np.c_[
            rng.normal(size=(3, 3)), wxyz(Rotation.random(3, random_state=rng))
        ]

    tcp, grasp, reference = poses(), poses(), poses()
    tool = np.r_[0.002, -0.2, 0.0004, wxyz(Rotation.from_rotvec([0.1, 0.2, 0.3]))]
    np.testing.assert_allclose(
        errors(compose(compose(tcp, tool), inverse(tool)), tcp), 0, atol=1e-12
    )
    distances = np.array([0.08, 0.04, 0.01])
    path, labels = waypoints(tcp, grasp, reference, tool, distances)
    assert labels.shape == (3, 12, 6)
    np.testing.assert_allclose(path[:, -1, :3], grasp[:, :3])
    axes = rotation(reference[:, 3:]).apply(tool[:3] / np.linalg.norm(tool[:3]))
    np.testing.assert_allclose(path[:, 7, :3], grasp[:, :3] - axes * distances[:, None])
    for i in range(12):
        np.testing.assert_allclose(
            tcp[:, :3] + rotation(tcp[:, 3:]).apply(labels[:, i, :3]), path[:, i, :3]
        )
        decoded = rotation(tcp[:, 3:]) * Rotation.from_rotvec(labels[:, i, 3:])
        np.testing.assert_allclose(
            (decoded.inv() * rotation(path[:, i, 3:])).magnitude(), 0, atol=1e-12
        )
    np.testing.assert_allclose(np.diff(path[:, 7:, 3:], axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(
        errors(compose(path[:, -1], inverse(tool)), reference)[1], 0, atol=1e-12
    )


def test_interpolation_limits_and_stops():
    nodes = np.random.default_rng(4).uniform(-0.5, 0.5, (13, 6))
    command, times = interpolate(nodes)
    assert times[-1] > 4.2 and (len(command) - 1) % 4 == 0
    velocity = np.diff(command, axis=0) / DT
    assert abs(velocity).max() <= VMAX
    assert abs(np.diff(velocity, axis=0) / DT).max() <= AMAX
    for j in (0, 8, 12):
        i = round(times[j] / DT)
        np.testing.assert_allclose(command[i], nodes[j], atol=1e-9)
        assert abs(velocity[min(i, len(velocity) - 1)]).max() <= DT * AMAX


def test_each_case_scored_at_own_end_with_full_hold():
    n = 8
    data = {
        k: np.zeros((40, n))
        for k in ("distance", "speed", "angle", "drift", "tracking")
    }
    data.update(view=np.ones((40, n), bool), contact=np.zeros((40, n), bool))
    paths = dict(valid=np.ones(n, bool), times=np.full((n, 1), 0.12))
    # Ends at 35 except slot 0 ends at 34. Later padding must not count.
    paths["times"][0, 0] = 0.108
    data["distance"][35:, 0] = 1.0
    data["distance"][26, 1] = 0.026
    data["speed"][27, 2] = 0.041
    data["angle"][29, 3] = np.deg2rad(16)
    data["view"][28, 4] = False
    data["contact"][5:, 5] = True
    paths["valid"][6] = False
    data["tracking"][:, 6] = 1.0
    data["distance"][25, 7] = 1.0
    row = score(paths, data)
    assert np.flatnonzero(row["success"]).tolist() == [0, 4, 7]
    assert np.flatnonzero(row["with_view"]).tolist() == [0, 7]
    stats = summarize(dict(id=np.arange(n), valid=paths["valid"], **row), slice(None))
    assert stats["total"] == 8 and stats["success"] == 3
    assert stats["executed_tracking_p95_mm"] == 0


def test_retry_preserves_feasible_paths_and_parks_rejected_cases(monkeypatch):
    from types import SimpleNamespace
    import torch
    from stage2 import planning

    def limits(_):
        return torch.full((6,), -2.0), torch.full((6,), 2.0)

    task = SimpleNamespace(
        num_envs=3,
        satellite_manipulator=SimpleNamespace(
            robot=SimpleNamespace(get_dofs_limit=limits), motors_dof=list(range(6))
        ),
    )
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (3, 1))
    truth = dict(grasp=pose, tcp=pose, reference=pose, tool=pose[0].copy())
    truth["tool"][1] = -0.2

    def fake_ik(task, truth, poses):
        nodes = np.zeros((3, 13, 6))
        nodes[:, :, 0] = np.arange(13) * 0.03
        err = np.zeros((3, 12, 2))
        if poses[1, 7, 1] > 0.041:
            err[1, 7, 0] = 0.03
        return nodes, err

    monkeypatch.setattr(planning, "solve", fake_ik)
    monkeypatch.setattr(
        planning, "validate", lambda *a: (np.array([False, False, True]), np.zeros(3))
    )
    fixed = planning.plan(task, truth, adaptive=False)
    retry = planning.plan(task, truth)
    assert fixed["valid"].tolist() == [True, False, False]
    assert retry["valid"].tolist() == [True, True, False]
    np.testing.assert_array_equal(fixed["labels"][0], retry["labels"][0])
    np.testing.assert_allclose(retry["standoff"], [0.08, 0.04, 0.08])
    np.testing.assert_allclose(retry["commands"][:, 2], 0.0)
    np.testing.assert_allclose(retry["commands"][-1, 1, 0], 0.36)


def test_waypoint_screen_checks_only_discrete_poses_and_restores_state(monkeypatch):
    from types import SimpleNamespace
    import torch
    from stage2 import planning

    n = 5
    initial = torch.zeros(n, 6)
    state = initial.clone()
    samples = []

    def detect():
        samples.append(state.clone())

    def contacts(with_entity):
        mask = torch.zeros(n, 1, dtype=torch.bool)
        mask[1] = len(samples) == 7
        return {"valid_mask": mask}

    robot = SimpleNamespace(
        get_qpos=lambda: state,
        set_qpos=lambda q, **kw: state.copy_(q),
        get_dofs_limit=lambda _: (torch.full((6,), -1.0), torch.full((6,), 1.0)),
        get_contacts=contacts,
    )
    solver = SimpleNamespace(
        _kernel_detect_collision=detect,
        collider=SimpleNamespace(reset=lambda **kw: None),
    )
    task = SimpleNamespace(
        num_envs=n,
        satellite_manipulator=SimpleNamespace(
            robot=robot,
            motors_qs=range(6),
            motors_dof=range(6),
            update_state=lambda: None,
        ),
        target_object=SimpleNamespace(robot=object()),
        gsim=SimpleNamespace(scene=SimpleNamespace(rigid_solver=solver)),
    )
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1))
    truth = dict(grasp=pose, tcp=pose, reference=pose, tool=pose[0].copy())
    truth["tool"][1] = -0.2
    nodes = np.zeros((n, 13, 6))
    nodes[:, :, 0] = np.arange(13) * 0.03
    nodes[2, :, 0] = np.arange(13) * 0.1  # exceeds limits
    nodes[3, 6, 0] = 0.9  # discontinuity
    residual = np.zeros((n, 12, 2))
    residual[4, 8, 0] = 0.002
    monkeypatch.setattr(planning, "solve", lambda *args: (nodes, residual))
    monkeypatch.setattr(planning, "interpolate", None)
    result = planning.plan_waypoints(task, truth, adaptive=False)
    assert result["valid"].tolist() == [True, False, False, False, False]
    assert len(samples) == 13
    np.testing.assert_allclose(torch.stack(samples)[:, 0], nodes[0])
    np.testing.assert_array_equal(state, initial)
    assert "commands" not in result and "times" not in result
