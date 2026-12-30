"""M2. Track precomputed joint references on a free base, without visual feedback."""

import numpy as np
import torch

from stage2.expert import DECIMATION, DT, HOLD, compose, errors
from stage2.planning import contact
from stage2.scene import host, pose


def execute(task, truth, paths, *, on_step=None):
    from utils.utils import as_rotation_matrix

    m = task.satellite_manipulator
    if (
        m.pid.dt != DT
        or task.arm_control_decimation != DECIMATION
        or not np.isclose(task.control_dt, DT * DECIMATION)
    ):
        raise ValueError("Unexpected simulation time base")
    np.testing.assert_allclose(host(m.robot.get_qpos()), truth["qpos"], atol=1e-6)
    m.pid.reset()
    m.set_pid_enabled(True)
    m.pid.world_frame_attitude = True
    m.pid.update_gains(P=[6000] * 3 + [4000] * 3, D=[3000] * 3 + [3500] * 3)
    # Match the feedback link at exposure, including the actual docking error.
    m.capture_current_base_pose_as_pid_setpoint()
    m.pid.prev_error.zero_()
    commands = torch.as_tensor(
        paths["commands"], device=task.device, dtype=task.datatype
    )
    count = task.num_envs
    stopped = torch.zeros(count, dtype=torch.bool, device=task.device)
    stop_q = commands[0].clone()
    opening = commands.new_full((count,), task.gripper_open_value)
    target = task.target_object.robot.get_link(task.target_link_name)
    trace = []
    for tick in range(len(commands) + HOLD):
        new = None
        if tick:
            cmd = torch.where(
                stopped[:, None], stop_q, commands[min(tick, len(commands) - 1)]
            )
            if not m.control_joint_pos(cmd) or not m.control_gripper(opening):
                raise RuntimeError("Joint or gripper command rejected")
            m.step()
            task.target_object.step()
            task.gsim.step()
            hit = contact(task)
            if hit.any():
                new = hit & ~stopped
                stop_q[new] = m.robot.get_qpos(qs_idx_local=m.motors_qs)[new]
                stopped |= hit
        if on_step is not None:
            on_step(tick, new)
        if tick % DECIMATION:
            continue
        link = pose(task._get_reference_yaw_link_pose())
        tcp = compose(link, truth["tool"])
        r = target.get_quat()
        g = (
            target.get_pos()
            + as_rotation_matrix(r, order="wxyz") @ task.target_grasp_offset_local
        )
        goal = host(g)
        ref = pose(task._compute_desired_reference_pose(g, r))
        view, uv, _ = task._compute_target_wrist_camera_visibility(
            task._get_grasp_marker_pos(g, r)
        )
        qpos = host(m.robot.get_qpos())
        trace.append(
            dict(
                qpos=qpos,
                tcp=tcp,
                link=link,
                goal=goal,
                view=host(view),
                uv=host(uv),
                contact=host(stopped),
                angle=errors(link, ref)[1],
            )
        )
    data = {k: np.stack([row[k] for row in trace]) for k in trace[0]}
    speed = [
        np.linalg.norm(np.diff(data[key][:, :, :3], axis=0), axis=-1) / task.control_dt
        for key in ("tcp", "link")
    ]
    data["speed"] = np.pad(np.maximum(*speed), ((1, 0), (0, 0)))
    data["distance"] = np.linalg.norm(data["tcp"][:, :, :3] - data["goal"], axis=-1)
    data["tracking"] = np.linalg.norm(
        data["tcp"][:, :, :3] - paths["tcp_world"][:, -1, :3], axis=-1
    )
    data["drift"] = np.linalg.norm(
        data["qpos"][:, :, :3] - truth["base"][:, :3], axis=-1
    )
    data["t"] = np.arange(len(trace)) * task.control_dt
    return data


def score(paths, data):
    end = (
        np.rint(paths["times"][:, -1] / (DT * DECIMATION)).astype(int)
        + HOLD // DECIMATION
    )
    ids = np.arange(len(end))
    last = (end, ids)
    window = (end[:, None] - np.arange(10), ids[:, None])
    stable = (
        (data["distance"][window] <= 0.025)
        & (data["angle"][window] <= np.deg2rad(15))
        & (data["speed"][window] <= 0.04)
    ).all(axis=1)
    passed = paths["valid"] & ~data["contact"][last] & stable
    peak = np.where(
        np.arange(len(data["drift"]))[:, None] <= end, data["drift"], 0
    ).max(0)
    return dict(
        success=passed,
        with_view=passed & data["view"][window].all(1),
        contact=data["contact"][last],
        final_mm=data["distance"][last] * 1000,
        tracking_mm=data["tracking"][last] * 1000,
        angle_deg=np.rad2deg(data["angle"][last]),
        hold_max_mm_s=data["speed"][window].max(1) * 1000,
        base_peak_mm=peak * 1000,
    )
