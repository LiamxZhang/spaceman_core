"""Batched Genesis execution of single-exposure predictions with frozen H1 PID."""

from types import SimpleNamespace

import numpy as np
import torch

from stage1.planning import h1_setpoints
from stage1.planning.expert import DT
from .data import observation
from .generate import dock_axis, privileged
from .geometry import SurfaceGeometry, check_mount
from .metrics import TICKS
from .settling import FIELDS
from .ranging import Beams, RANGE_MODES, calibration, measure, scan


def expose(collector, names, data, indices, mode, ranging=None):
    """Reset both entities with zero twist, then use only the fresh frame and own pose."""
    options = {"with_depth": True} if mode in RANGE_MODES else {}
    batch = collector.capture(
        names, data["self_state"][indices], data["target_world"][indices], **options
    )
    truth = batch.truth
    if tuple(names) != batch.sample_id:
        raise RuntimeError("exposure ID mismatch")
    base = truth["base_world"]
    goal = truth["goal_world"]
    axes = np.stack([dock_axis(g) for g in truth["grasp_world"]])
    for actual, key in (
        (base, "self_state"),
        (goal, "goal_world"),
        (axes, "axis_world"),
    ):
        np.testing.assert_allclose(actual, data[key][indices], atol=1e-5, rtol=0)
    if mode == "state":
        states = np.stack([privileged(*args) for args in zip(base, goal, axes)])
        obs = observation(mode, privileged_state=states)
    else:
        measured = None
        if mode in RANGE_MODES:
            if ranging is None or calibration(batch.metadata) != ranging["camera"]:
                raise ValueError("live sensor calibration differs from checkpoint")
            clean = scan(
                truth.pop("depth"), ranging["camera"], Beams(**ranging["beams"])
            )
            measured = np.stack(
                [measure(d, key, ranging) for d, key in zip(clean, names)]
            )
        if mode == "fusion_geo":
            check_mount(ranging["mount"], base, truth)
            geometry = SurfaceGeometry(ranging).batch(measured)
            obs = observation(mode, rgb=batch.rgb, self_state=base, geometry=geometry)
        else:
            obs = observation(mode, rgb=batch.rgb, self_state=base, ranging=measured)
    return obs, base, goal, axes, [r["sha256"] for r in batch.metadata["rows"]]


def prepare(task):
    from tasks.RL_task_parallel_stage2 import ParallelStage2ArmTask
    from stage1.planning.replay import configure_arm_fixture

    manip = task.satellite_manipulator
    pid = manip.pid
    if (
        pid.dt != DT
        or task.base_control_decimation != 10
        or task.max_steps != 900
        or task.success_hold_steps != 34
        or abs(task.control_dt - 0.03) > 1e-8
    ):
        raise RuntimeError("Stage 1 time base or hold criterion changed")
    grasp, quat = task._get_target_grasp_pose()
    nominal = SimpleNamespace(
        initial_base_pos=task.nominal_base_pos,
        initial_base_quat=task.nominal_base_quat,
        target_dock_dir_local=task.target_dock_dir_local,
        stage2_base_distance=1.1,
    )
    handoff = ParallelStage2ArmTask._compute_stage2_base_hold_pose(nominal, grasp, quat)
    goal = task._compute_desired_base_pose(grasp, quat)
    torch.testing.assert_close(
        torch.cat(handoff, -1), torch.cat(goal, -1), atol=1e-6, rtol=0
    )
    task.prev_base_pos, task.prev_base_quat = [x.clone() for x in task._get_base_pose()]
    task.base_to_target_dir_nominal = torch.nn.functional.normalize(
        grasp - task.prev_base_pos
    )
    task.base_goal_hold_count.zero_()
    manip.update_state()
    fixture = configure_arm_fixture(manip)
    pid.reset()
    manip.set_pid_enabled(True)
    pid.world_frame_attitude = True
    pid.update_gains(P=[6000] * 3 + [4000] * 3, D=[3000] * 3 + [3500] * 3)
    if pid.Ki.any():
        raise RuntimeError("expected zero integral gain")
    pid.update_state(*task._get_pid_link_pose())
    pid.update_setpoint(
        torch.cat((pid._current_position, pid._current_orientation), -1)
    )
    pid.prev_error.zero_()
    return fixture


@torch.no_grad()
def replay(task, trajectories):
    """Invalid or padding slots hold their initial link pose and are never scored."""
    dofs, fixture = prepare(task)
    manip = task.satellite_manipulator
    pid = manip.pid
    link = torch.cat(task._get_pid_link_pose(), -1).cpu().numpy()
    ticks = np.arange(len(TICKS))
    command = pid.setpoint.unsqueeze(0).repeat(len(ticks), 1, 1)
    for slot, tr in enumerate(trajectories):
        if tr is not None:
            command[:, slot] = torch.as_tensor(
                h1_setpoints(tr, link[slot], ticks),
                device=task.device,
                dtype=pid.datatype,
            )
    root = command.new_empty((len(ticks), task.num_envs, 13))
    periods = len(ticks) // task.base_control_decimation
    status = command.new_empty((periods, task.num_envs, 3))
    terminal = command.new_empty((task.success_hold_steps, task.num_envs, len(FIELDS)))
    first = periods - task.success_hold_steps
    wrench = torch.empty_like(command)
    contact = torch.empty(command.shape[:2], dtype=torch.bool, device=task.device)
    limits = command.new_tensor([hi for _, hi in pid.output_limits])
    for i in range(len(ticks)):
        pid.update_setpoint(command[i])
        manip.robot.control_dofs_position(fixture, dofs_idx_local=dofs)
        manip.step()
        output = pid.input_reference()
        wrench[i] = torch.cat([output["position"], output["orientation"]], -1)
        task.target_object.step()
        task.gsim.step()
        root[i] = torch.cat(
            (*task._get_base_pose(), manip.robot.get_vel(), manip.robot.get_ang()), -1
        )
        contacts = manip.robot.get_contacts(with_entity=task.target_object.robot)
        contact[i] = contacts["valid_mask"].any(-1)
        if (i + 1) % task.base_control_decimation == 0:
            task._update_io_tensors()
            step = i // task.base_control_decimation
            status[step] = torch.stack(
                (task.is_success(), task.is_failure(), task.base_goal_hold_count), -1
            )
            if step >= first:
                terminal[step - first] = torch.stack(
                    [getattr(task, field) for field in FIELDS], -1
                )
    saturation = (wrench.abs() >= limits).any(-1)
    return [
        x.cpu().numpy() for x in (root, status, contact, wrench, saturation, terminal)
    ]
