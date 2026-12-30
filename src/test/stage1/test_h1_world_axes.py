"""Targeted PID frame regressions. No scene or physics steps required."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from controllers.pid import PIDController, rpy_error_to_world
from stage1.planning.debug_analysis import local_mode


def controller(aligned):
    # Avoid building a simulator singleton just to run the real control() method.
    pid = PIDController.__new__(PIDController)
    pid.device = "cpu"
    pid.datatype = torch.float64
    pid.dt = 0.003
    pid.init_P = torch.tensor([6000.0] * 3 + [4000.0] * 3)
    pid.init_D = torch.tensor([3000.0] * 3 + [3500.0] * 3)
    pid.init_I = torch.zeros(6)
    pid.init_setpoint = torch.zeros(6, dtype=torch.float64)
    pid.prev_error = None
    pid.output_limits = None
    pid.reset()
    pid.world_frame_attitude = aligned
    return pid


def test_world_projection_signs_and_finite_rotations():
    current = torch.tensor(
        [[-1.49, 0.174, -1.742], [-1.57, -0.09, -1.752], [0.0, 0.0, -np.pi / 2]],
        dtype=torch.float64,
    )
    error = torch.tensor(
        [[0.002, -0.003, 0.005], [-0.004, 0.003, -0.005], [0.001, 0.0, 0.0]],
        dtype=torch.float64,
    )
    exact = (
        Rotation.from_euler("xyz", current + error)
        * Rotation.from_euler("xyz", current).inv()
    ).as_rotvec()
    approx = rpy_error_to_world(error, current)
    np.testing.assert_allclose(approx, exact, atol=5e-8)
    np.testing.assert_allclose(approx[-1], [0, -0.001, 0], atol=1e-12)


def test_controller_uses_same_frame_for_p_and_d():
    for aligned in [True, False]:
        pid = controller(aligned)
        q = torch.tensor([0.0, 0.0, -np.pi / 2], dtype=torch.float64)
        z = torch.zeros_like(q)
        pid.update_setpoint(
            torch.cat((z, q + torch.tensor([0.001, 0.0, 0.0], dtype=q.dtype)))
        )
        _, first = pid.control(z, q)
        _, second = pid.control(z, q)
        direction = np.array([0.0, -1.0, 0.0] if aligned else [1.0, 0.0, 0.0])
        np.testing.assert_allclose(first, direction * (4 + 3.5 / 0.003), atol=1e-8)
        np.testing.assert_allclose(second, direction * 4, atol=1e-8)
        pid.reset()
        assert not pid.world_frame_attitude and not pid.prev_error.any()


def test_wrap_and_batch_isolation():
    pid = controller(True)
    q = torch.tensor(
        [[0.0, 0.0, np.pi - 0.0001], [0.0, 0.0, -np.pi + 0.0001]], dtype=torch.float64
    )
    z = torch.zeros_like(q)
    pid.update_setpoint(torch.cat((z, -q), dim=-1))
    _, torque = pid.control(z, q)
    np.testing.assert_allclose(
        torque[:, 2], [1, -1] * np.array(0.0002 * (4000 + 3500 / 0.003)), atol=1e-8
    )
    pid.reset_envs([0])
    assert not pid.prev_error[0].any() and pid.prev_error[1].any()


def test_coupled_mode_at_516():
    root = np.array(
        [7.768829, -0.35138494, 1.092729, 0.99157, 0.08291808, -0.04800622, -0.08722924]
    )
    args = (
        root,
        np.array([-0.35, 0.75, 0.2]),
        np.array([-1.492498, 0.173947, -1.74238]),
    )
    pole = local_mode(*args, False)
    assert pole.real > 1 and 1.15 < abs(pole.imag) / (2 * np.pi) < 1.25
    assert local_mode(*args, True).real < -0.7


def test_static_geometry_lower_bound():
    from stage1.planning.terminal_geometry import separation

    # Two parallel diagonal segments, world AABBs overlap.
    a = np.array([[0.0, 1, 0], [1, 0, 0]])
    assert (
        0 < separation(a, a + 0.25 * np.array([1.0, 1, 0])) <= 0.25 * np.sqrt(2) + 1e-10
    )
    assert separation(a, a) == 0
