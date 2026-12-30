"""M1. Batched continuous IK, FK and sampled collision checks in Genesis."""

import numpy as np
import torch

from stage2.expert import (
    compose,
    errors,
    interpolate,
    inverse,
    waypoints,
    decode_waypoints,
)
from stage2.scene import host, pose


def contact(task):
    robot = task.satellite_manipulator.robot
    return robot.get_contacts(with_entity=task.target_object.robot)["valid_mask"].any(
        -1
    )


def solve(task, truth, poses):
    m = task.satellite_manipulator
    robot = m.robot
    link = robot.get_link(task.reference_yaw_link_name)
    q = robot.get_qpos().contiguous().clone()
    tool = truth["tool"]
    nodes, residual = [host(q[:, m.motors_qs])], []
    for tcp in poses.transpose(1, 0, 2):
        target = torch.as_tensor(
            compose(tcp, inverse(tool)), device=q.device, dtype=q.dtype
        )
        solution = robot.inverse_kinematics(
            link=link,
            pos=target[:, :3].contiguous(),
            quat=target[:, 3:].contiguous(),
            init_qpos=q.clone(),
            dofs_idx_local=m.motors_dof,
            respect_joint_limit=True,
            max_samples=1,
            max_solver_iters=60,
            damping=0.015,
            max_step_size=0.15,
            pos_tol=2e-5,
            rot_tol=1e-4,
        )
        arm = solution[:, m.motors_qs]
        finite = torch.isfinite(arm).all(dim=1)
        q[:, m.motors_qs] = torch.where(finite[:, None], arm, q[:, m.motors_qs])
        pos, quat = robot.forward_kinematics(q, links_idx_local=[link.idx_local])
        actual = compose(host(torch.cat([pos[:, 0], quat[:, 0]], dim=1)), tool)
        err = np.stack(errors(actual, tcp), axis=-1)
        err[~host(finite)] = np.inf
        residual.append(err)
        nodes.append(host(q[:, m.motors_qs]))
    return np.stack(nodes, axis=1), np.stack(residual, axis=1)


def _static_contact(task, arm):
    m = task.satellite_manipulator
    m.robot.set_qpos(arm, qs_idx_local=m.motors_qs, zero_velocity=True)
    # Genesis 0.4.3 detect_collision returns one index. Refresh the batched
    # contacts directly without stepping the scene.
    solver = task.gsim.scene.rigid_solver
    solver._kernel_detect_collision()
    solver.collider.reset(cache_only=True)
    return contact(task)


def validate(task, truth, paths):
    """Sample interpolated arm poses before execution, restoring the exposure state."""
    m = task.satellite_manipulator
    robot = m.robot
    q0 = robot.get_qpos().contiguous().clone()
    collision = np.zeros(task.num_envs, dtype=bool)
    deviation = np.zeros(task.num_envs)
    start = truth["tcp"][:, :3]
    pre = paths["tcp_world"][:, 7, :3]
    end = paths["tcp_world"][:, -1, :3]
    commands = torch.as_tensor(paths["commands"], device=q0.device, dtype=q0.dtype)
    try:
        for tick in range(0, len(commands), 4):
            collision |= host(_static_contact(task, commands[tick]))
            after = (tick * task.satellite_manipulator.pid.dt >= paths["times"][:, 8])[
                :, None
            ]
            a, b = np.where(after, pre, start), np.where(after, end, pre)
            link = pose(task._get_reference_yaw_link_pose())
            diff = compose(link, truth["tool"])[:, :3] - a
            direction = b - a
            frac = (diff * direction).sum(1) / np.maximum((direction**2).sum(1), 1e-12)
            offset = diff - np.clip(frac, 0, 1)[:, None] * direction
            deviation = np.maximum(deviation, np.linalg.norm(offset, axis=1))
    finally:
        robot.set_qpos(q0, zero_velocity=True)
        m.update_state()
    return collision, deviation


def _inverse_path(task, state, poses):
    nodes, residual = solve(task, state, poses)
    ik = (residual[:, :, 0] <= 0.001) & (residual[:, :, 1] <= np.deg2rad(0.5))
    jump = abs(np.diff(nodes, axis=1)).max(axis=(1, 2))
    return nodes, residual, ik, jump, ik.all(1) & (jump <= 0.5)


def _expert_ik(task, truth, adaptive):
    standoff = np.full(task.num_envs, 0.08)
    valid = np.zeros(task.num_envs, dtype=bool)
    for distance in (0.08, 0.04, 0.02, 0.01, 0.005) if adaptive else (0.08,):
        standoff[~valid] = distance
        poses, labels = waypoints(
            truth["tcp"], truth["grasp"], truth["reference"], truth["tool"], standoff
        )
        solution = _inverse_path(task, truth, poses)
        valid = solution[-1]
        if valid.all():
            break
    return poses, labels, standoff, solution


def plan_waypoints(task, truth, adaptive=True):
    """Supervision only. Screen q0 and the 12 IK nodes without a control time base."""
    poses, labels, standoff, solution = _expert_ik(task, truth, adaptive)
    nodes, residual, ik, jump, valid = solution
    m = task.satellite_manipulator
    lo, hi = [host(t).reshape(-1, 1, 6) for t in m.robot.get_dofs_limit(m.motors_dof)]
    bounded = ((nodes >= lo) & (nodes <= hi)).all(axis=(1, 2))
    valid &= bounded
    q0 = m.robot.get_qpos().contiguous().clone()
    # Park invalid worlds while checking the rest of the batch.
    sample = np.where(valid[:, None, None], nodes, nodes[:, :1])
    arms = torch.as_tensor(
        sample.transpose(1, 0, 2).copy(), device=q0.device, dtype=q0.dtype
    )
    hit = torch.zeros(task.num_envs, dtype=torch.bool, device=q0.device)
    try:
        for arm in arms:
            hit |= _static_contact(task, arm)
    finally:
        m.robot.set_qpos(q0, zero_velocity=True)
        m.update_state()
    collision = host(hit)
    return dict(
        tcp_world=poses,
        labels=labels,
        standoff=standoff,
        joints=nodes,
        residual=residual,
        ik=ik,
        jump=jump,
        bounded=bounded,
        collision=collision,
        valid=valid & ~collision,
    )


def plan(task, truth, adaptive=True):
    """Full interpolated plan for execution and controller validation."""
    return _finish(task, truth, *_expert_ik(task, truth, adaptive))


def plan_prediction(task, initial, tool, prediction):
    """Only the initial TCP, tool calibration and network output define these waypoints."""
    state = dict(tcp=initial, tool=tool)
    poses, standoff = decode_waypoints(initial, prediction, tool)
    return _finish(
        task, state, poses, prediction, standoff, _inverse_path(task, state, poses)
    )


def _finish(task, truth, poses, labels, standoff, solution):
    nodes, residual, ik, jump, valid = solution
    m = task.satellite_manipulator
    lo, hi = [host(t).reshape(-1, 6) for t in m.robot.get_dofs_limit(m.motors_dof)]
    plans = [
        interpolate(row if ok else np.repeat(row[:1], 13, axis=0))
        for row, ok in zip(nodes, valid)
    ]
    length = max(len(p) for p, _ in plans)
    commands = np.stack(
        [np.pad(p, ((0, length - len(p)), (0, 0)), mode="edge") for p, _ in plans],
        axis=1,
    )
    bounded = ((commands >= lo) & (commands <= hi)).all(axis=(0, 2))
    valid &= bounded
    commands[:, ~valid] = nodes[~valid, 0]
    paths = dict(
        tcp_world=poses,
        standoff=standoff,
        labels=labels,
        joints=nodes,
        residual=residual,
        times=np.stack([t for _, t in plans]),
        commands=commands,
        ik=ik,
        jump=jump,
        bounded=bounded,
    )
    collision, deviation = validate(task, truth, paths)
    valid &= ~collision & (deviation <= 0.01)
    commands[:, ~valid] = nodes[~valid, 0]
    return dict(**paths, collision=collision, deviation=deviation, valid=valid)
