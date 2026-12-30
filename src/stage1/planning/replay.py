"""Headless Stage 1 reference replay. Run a batch of independent PID cases."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import genesis as gs
from configs.configs import APP_SETTINGS, SCENE_SETTINGS, TPV_CAM_SETTINGS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from stage1_pid_long_range_test import (
    _dock_axis_world,
    build_stage1_env,
    configure_arm_fixture,
)


def build(count):
    APP_SETTINGS.update(backend=gs.cpu, logging_level="warning")
    SCENE_SETTINGS.update(show_viewer=False, renderer=None)
    TPV_CAM_SETTINGS["enable_recording"] = False
    env = build_stage1_env(
        num_envs=count,
        enable_visual_obs=False,
        target_position_noise=False,
        enable_camera_recording=False,
    )
    env.reset(seed=42)
    return env


def cases(group):
    base = (1000, 1400, 300, 1478)
    if group == "braking":
        return [
            (kind, "H1", i, 6000, 3000, 4000, 3500)
            for i in range(5)
            for kind in ("B", "B1", "B2")
        ]
    if group == "baseline":
        return [(kind, mode, 0, *base) for kind in "AB" for mode in ("H0", "H1")]
    if group == "sweep":
        gains = [(1000, d, 300, 1478) for d in (1050, 700, 350, 70)]
        gains += [(1000, 1400, 300, d) for d in (1100, 740, 370)]
        gains += [(1500, 1400, 300, 1478), (1000, 1400, 500, 1478)]
        return [("B", mode, 0, *g) for mode in ("H0", "H1") for g in gains]
    if group == "tuning":
        gains = [
            (1500, 1400, 500, 1478),
            (2000, 1400, 800, 1478),
            (2500, 1400, 1200, 1478),
            (3000, 1400, 1500, 1478),
            (3000, 1800, 1500, 1800),
            (3500, 2000, 2000, 2200),
            (5000, 2500, 3000, 3000),
            (6000, 3000, 4000, 3500),
        ]
        return [("B", "H1", 0, *g) for g in gains]
    if group == "random":
        candidate = (6000, 3000, 4000, 3500)
        return [
            (kind, "H1", sample, *gain)
            for sample in range(1, 5)
            for kind in "AB"
            for gain in (base, candidate)
        ]
    raise ValueError(group)


def check_handoff(task, grasp, gquat, goal):
    from types import SimpleNamespace
    from tasks.RL_task_parallel_stage2 import ParallelStage2ArmTask

    # Evaluate the unchanged Stage 2 formula at its original scene pose.
    nominal = SimpleNamespace(
        initial_base_pos=task.nominal_base_pos,
        initial_base_quat=task.nominal_base_quat,
        target_dock_dir_local=task.target_dock_dir_local,
        stage2_base_distance=1.1,
    )
    hold = ParallelStage2ArmTask._compute_stage2_base_hold_pose(nominal, grasp, gquat)
    np.testing.assert_allclose(torch.cat(hold, -1).numpy(), goal, atol=1e-6)


def run(
    env,
    group,
    out,
    steps,
    *,
    batch=None,
    starts=None,
    make_plan=None,
    budget_s=27.0,
    debug=False,
    world_frame_attitude=False
):
    from stage1.planning.reference import reference, rotation, corridor, required_wrench

    task = env.task
    manip = task.satellite_manipulator
    pid = manip.pid
    if batch is None:
        batch = cases(group)
    n = len(batch)
    assert task.num_envs == n and pid.dt == 0.003 and task.base_control_decimation == 10
    grasp, gquat = task._get_target_grasp_pose()
    goal = torch.cat(task._compute_desired_base_pose(grasp, gquat), -1).numpy().copy()
    check_handoff(task, grasp, gquat, goal)
    axes = _dock_axis_world(task, gquat).numpy()
    if starts is not None:
        manip.robot.set_qpos(
            torch.as_tensor(starts, dtype=task.datatype),
            qs_idx_local=list(range(7)),
            zero_velocity=True,
        )
        manip.update_state()
    elif group in ("random", "braking"):
        # The same six-dimensional perturbation is used for every paired replay.
        rng = np.random.default_rng(20261217)
        jitter = rng.uniform(-1, 1, (max(c[2] for c in batch), 6))
        jitter *= [0.15, 0.12, 0.12, 2.0, 2.0, 2.0]
        jitter = np.vstack([np.zeros(6), jitter])
        delta = torch.tensor(jitter[[c[2] for c in batch]], dtype=task.datatype)
        pos, quat = task._get_base_pose()
        dq = task._rotation_vector_to_quaternion_wxyz(torch.deg2rad(delta[:, 3:]))
        q = task._quaternion_multiply_wxyz(quat, dq)
        manip.robot.set_qpos(
            torch.cat((pos + delta[:, :3], q), -1),
            qs_idx_local=list(range(7)),
            zero_velocity=True,
        )
        manip.update_state()
    start = torch.cat(task._get_base_pose(), -1).numpy().copy()
    assert task.grasp_point_marker is not None
    task.base_goal_hold_count.zero_()
    task.prev_base_pos, task.prev_base_quat = [x.clone() for x in task._get_base_pose()]
    task.base_to_target_dir_nominal = torch.nn.functional.normalize(
        grasp - task.prev_base_pos
    )
    fixture = configure_arm_fixture(manip)
    pid.reset()
    pid.world_frame_attitude = world_frame_attitude
    factors = torch.tensor([c[3:] for c in batch], dtype=torch.float32)
    pid.update_gains(P=factors[:, [0, 0, 0, 2, 2, 2]], D=factors[:, [1, 1, 1, 3, 3, 3]])
    assert not pid.Ki.any()
    np.testing.assert_allclose(pid.init_P.numpy(), [1000] * 3 + [300] * 3)
    np.testing.assert_allclose(pid.init_D.numpy(), [1400] * 3 + [1478] * 3)
    dt = pid.dt
    t = np.arange(steps * 10 + 1) * dt
    plans = [
        (make_plan or reference)(c[0], t, s, g, a)
        for c, s, g, a in zip(batch, start, goal, axes)
    ]
    refs = np.stack([p["ref"] for p in plans], axis=1)
    np.testing.assert_allclose(refs[0], start, atol=2e-6)
    link = torch.cat(task._get_pid_link_pose(), -1).numpy().copy()
    r0 = rotation(start[:, 3:])
    offset = r0.inv().apply(link[:, :3] - start[:, :3])
    rot = r0.inv() * rotation(link[:, 3:])
    com = task.gsim.rigid.get_links_root_COM(links_idx=[manip.robot.link_start])
    com = r0.inv().apply(com[:, 0].numpy() - start[:, :3])
    trace = {}
    if group == "braking" or make_plan is not None:
        for p, g, a, center in zip(plans, goal, axes, com):
            _, margins = corridor(p["ref"], p["v"], p["omega"], g, a)
            assert all(np.min(x) >= -1e-6 for x in margins.values())
            demand = required_wrench(p, float(manip.robot.get_mass()), center)
            assert np.all(abs(demand) <= [250] * 3 + [400] * 3)
            assert p["duration"] + 1.02 <= budget_s
        trace["root"] = np.empty((steps * 10, n, 13))
        trace["duration"] = np.array([p["duration"] for p in plans])
    command = []
    for i, case in enumerate(batch):
        idx = np.arange(1, len(t))
        if case[1] == "H0":
            idx = 10 * ((idx - 1) // 10 + 1)
        pose = refs[idx, i]
        r = rotation(pose[:, 3:])
        command.append(
            np.c_[pose[:, :3] + r.apply(offset[i]), (r * rot[i]).as_euler("xyz")]
        )
    command = torch.tensor(np.stack(command, axis=1), dtype=pid.datatype)
    # Check the cached rigid transform against the task's live conversion.
    for sample in [0, len(t) // 2, -1]:
        root = torch.tensor(refs[sample], dtype=task.datatype)
        live = task._root_target_to_pid_link_setpoint(root[:, :3], root[:, 3:])
        r = rotation(refs[sample, :, 3:])
        check = np.c_[refs[sample, :, :3] + r.apply(offset), (r * rot).as_euler("xyz")]
        np.testing.assert_allclose(live.numpy(), check, atol=2e-5)
    pid.update_state(*task._get_pid_link_pose())
    initial = torch.cat((pid._current_position, pid._current_orientation), -1)
    pid.update_setpoint(initial.clone())
    pid.prev_error.zero_()
    if debug:
        assert not pid.integral.any() and not pid.prev_error.any()
        trace["feedback"] = np.empty_like(command.numpy())
        trace["error"] = np.empty_like(command.numpy())
        trace["link_start"] = link
        trace["world_frame_attitude"] = world_frame_attitude
    print("M0", batch, start[0], goal[0], offset[0], com[0], flush=True)
    pose_log = np.empty((steps, n, 7))
    status = np.empty((steps, n, 5))
    wrench = np.empty((steps * 10, n, 6))
    raw = np.empty_like(wrench)
    contacts = np.zeros((steps * 10, n), dtype=bool)
    arm_error = np.zeros((steps, n))
    started = time.monotonic()
    for k in range(steps):
        for j in range(10):
            i = 10 * k + j
            # Mixed batches share a setter. H0 rows hold an identical value for ten ticks.
            pid.update_setpoint(command[i])
            manip.robot.control_dofs_position(fixture[1], dofs_idx_local=fixture[0])
            prev = pid.prev_error
            manip.step()
            if debug:
                trace["feedback"][i] = torch.cat(
                    (pid._current_position, pid._current_orientation), -1
                ).numpy()
                trace["error"][i] = pid.prev_error.numpy()
            diff = pid.prev_error - prev
            if not world_frame_attitude:
                angles = diff[:, 3:]
                angles[angles > np.pi] -= 2 * np.pi
                angles[angles < -np.pi] += 2 * np.pi
            raw[i] = (pid.Kp * pid.prev_error + pid.Kd * diff / dt).numpy()
            output = pid.input_reference()
            wrench[i] = torch.cat(
                [output["position"], output["orientation"]], -1
            ).numpy()
            task.target_object.step()
            task.gsim.step()
            if trace:
                trace["root"][i] = torch.cat(
                    (
                        *task._get_base_pose(),
                        manip.robot.get_vel(),
                        manip.robot.get_ang(),
                    ),
                    -1,
                ).numpy()
            mask = manip.robot.get_contacts(with_entity=task.target_object.robot)[
                "valid_mask"
            ]
            contacts[i] = mask.any(-1).numpy()
        task._update_io_tensors()
        pose_log[k] = torch.cat(task._get_base_pose(), -1).numpy()
        status[k] = torch.stack(
            [
                task.is_success(),
                task.is_failure(),
                task.base_goal_hold_count,
                task.base_angular_speed,
                task.dock_pos_error,
            ],
            -1,
        ).numpy()
        arm_error[k] = (
            (manip.robot.get_dofs_position(dofs_idx_local=fixture[0]) - fixture[1])
            .abs()
            .amax(-1)
            .numpy()
        )
        if k % 100 == 99 or k + 1 == steps:
            print(
                k + 1,
                round(time.monotonic() - started, 1),
                "errors",
                status[k, :, 4].round(4),
                "success",
                status[k, :, 0],
                "contact",
                contacts.any(0),
                flush=True,
            )
    out.mkdir(parents=True, exist_ok=True)
    limits = np.array([pair[1] for pair in pid.output_limits])
    np.testing.assert_allclose(np.clip(raw, -limits, limits), wrench, atol=0.001)
    np.savez_compressed(
        out / (group + ".npz"),
        batch=json.dumps(batch),
        goal=goal,
        start=start,
        axis=axes,
        offset=offset,
        com=com,
        time=t,
        pose=pose_log,
        status=status,
        contact=contacts,
        arm_error=arm_error,
        raw=raw,
        wrench=wrench,
        command=command.numpy(),
        limits=limits,
        initial=initial.numpy(),
        mass=float(manip.robot.get_mass()),
        grasp=grasp.numpy(),
        final_grasp=task._get_target_grasp_pose()[0].numpy(),
        refs=refs,
        **trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=["baseline", "sweep", "tuning", "random", "braking"]
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage1_m0_m2"))
    args = parser.parse_args()
    env = build(len(cases(args.group)))
    try:
        run(env, args.group, args.out, env.task.max_steps)
    finally:
        env.close()


if __name__ == "__main__":
    main()
