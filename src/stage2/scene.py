"""M0. Fresh batched Stage 1 handoffs with one wrist exposure per world."""

from unittest.mock import patch

import numpy as np
import torch

from stage2.expert import perturb


def host(tensor):
    return tensor.detach().cpu().numpy().copy()


def pose(pair):
    return host(torch.cat(pair, dim=-1))


def build(n, size, *, madrona=False):
    import genesis as gs
    from configs.configs import (
        APP_SETTINGS,
        SCENE_SETTINGS,
        EARTH_BACKGROUND_SETTINGS,
        SPACE_BACKGROUND_SETTINGS,
        TPV_CAM_SETTINGS,
    )
    from configs.schema import SceneCameraSpec
    from robots.satellite_manipulator import SatelliteManipulator
    from tasks.RL_task_parallel_stage2 import ParallelStage2ArmTask

    backend = gs.gpu if torch.cuda.is_available() else gs.cpu
    renderer = gs.renderers.BatchRenderer(use_rasterizer=True) if madrona else None
    with (
        patch.dict(APP_SETTINGS, backend=backend, logging_level="warning"),
        patch.dict(SCENE_SETTINGS, renderer=renderer, show_viewer=False),
        patch.dict(TPV_CAM_SETTINGS, enable_recording=False),
    ):
        task = ParallelStage2ArmTask(
            num_envs=n,
            env_spacing=(0.0, 0.0),
            center_envs_at_origin=True,
            enable_visual_obs=False,
            enable_target_relative_obs=False,
            enable_camera_recording=False,
            target_position_noise=False,
            image_shape=(3, size, size),
            stage2_base_distance=1.1,
        )
        sim = task.gsim
        if not madrona:
            sim.scene.visualizer._context.rendered_envs_idx = [0]
        # Only the wrist sensor is constructed. No policy observation on reset/step.
        with patch.dict(
            task.satellite_manipulator_spec.camera.wrist.camera, res=(size, size)
        ):
            task.satellite_manipulator = SatelliteManipulator(
                name=task.satellite_manipulator_id,
                scene_camera_spec=SceneCameraSpec(wrist=task.scene_spec.cameras.wrist),
                sensors=[],
                backends=[],
            )
        if not task.initialize():
            raise RuntimeError("Stage 2 initialization failed")
    for entity, cfg in (
        (sim.space_background, SPACE_BACKGROUND_SETTINGS),
        (sim.earth_background, EARTH_BACKGROUND_SETTINGS),
    ):
        if entity is not None and n > 1:
            entity.set_pos(torch.tensor(cfg["pos"], device=task.device).repeat(n, 1))
    sensor = task.satellite_manipulator.rl_wrist_camera
    if (
        sensor is None
        or sensor._batch_cam is None
        or tuple(sensor._batch_cam.res) != (size, size)
    ):
        raise RuntimeError("Wrist sensor or requested resolution missing")
    if madrona:
        renderer = sim.scene.visualizer.batch_renderer
        if (
            renderer is None
            or len(renderer.cameras) != 1
            or renderer.cameras[0] is not sensor._batch_cam
            or sensor.num_envs != n
        ):
            raise RuntimeError("Expected one batched wrist camera")
    # Use the real view projection for scoring. Never call the PPO observation loop.
    task.enable_visual_obs = True
    return task


def expose(task, delta, nominal=None, *, madrona=False, render=True):
    manip = task.satellite_manipulator
    base = manip.robot
    if nominal is None:
        nominal = pose((task.stage2_base_hold_pos, task.stage2_base_hold_quat))
    start = perturb(nominal, delta)
    before = task.gsim.scene.t
    base.set_qpos(
        torch.as_tensor(start, device=task.device, dtype=task.datatype),
        qs_idx_local=list(range(7)),
        zero_velocity=True,
    )
    manip.update_state()
    task.stage2_base_hold_pos, task.stage2_base_hold_quat = [
        t.clone() for t in task._get_base_pose()
    ]
    current = pose(task._get_base_pose())
    np.testing.assert_allclose(current, start, atol=1e-6, rtol=0)
    g, r = task._get_target_grasp_pose()
    task._sync_grasp_point_marker(g, r)
    truth = dict(
        nominal=nominal,
        delta=delta,
        base=current,
        qpos=host(base.get_qpos()),
        target=host(task.target_object.robot.get_qpos()),
        grasp=pose((g, r)),
        tcp=pose(task._get_tcp_pose()),
        reference=pose(task._compute_desired_reference_pose(g, r)),
        tool=np.r_[host(task.tcp_offset_local), host(task.tcp_quaternion_local)],
    )
    if not render:
        return None, truth
    marker = task._get_grasp_marker_pos(g, r)
    visible, uv, depth = task._compute_target_wrist_camera_visibility(marker)
    sensor = manip.rl_wrist_camera
    cam = sensor._batch_cam
    if madrona:
        sensor.prepare_batch_render(force_render=True)
        eye, look, up = sensor.cam_pos, sensor.cam_lookat, sensor.cam_up
        raw, *_ = cam.render(rgb=True, force_render=True)
        rgb = sensor._format_batched_rgb(raw)
    else:
        ctx = task.gsim.scene.visualizer._context
        eye, look, up = sensor._update_batched_pose()
        frames = []
        try:
            for i in range(task.num_envs):
                ctx.rendered_envs_idx[0] = i
                cam.set_pose(pos=eye[i], lookat=look[i], up=up[i])
                frame, *_ = cam.render(rgb=True, force_render=True)
                frames.append(np.array(frame, copy=True))
        finally:
            ctx.rendered_envs_idx[0] = 0
        rgb = sensor._format_batched_rgb(np.stack(frames))
    if not rgb.flatten(1).any(1).all() or task.gsim.scene.t != before:
        raise RuntimeError("Black frame or simulation advanced during exposure")
    rgb = host(sensor._apply_image_effects(rgb))
    if rgb.shape != (task.num_envs, *task.image_shape) or rgb.dtype != np.uint8:
        raise RuntimeError("Invalid wrist RGB")
    return rgb, dict(
        **truth,
        camera_pos=host(eye),
        camera_lookat=host(look),
        camera_up=host(up),
        visible=host(visible),
        uv=host(uv),
        depth=host(depth),
    )


class HandoffScene:
    """Reuse the scene but restore both free bodies and all joints before each batch."""

    def __init__(self, worker, n, size, renderer):
        self.madrona = renderer == "madrona"
        for rank in range(worker.world):
            if rank == worker.rank:
                self.task = build(n, size, madrona=self.madrona)
            worker.sync()
        task = self.task
        self.nominal = pose((task.stage2_base_hold_pos, task.stage2_base_hold_quat))
        self.initial = [
            (robot, robot.get_qpos().contiguous().clone())
            for robot in (task.satellite_manipulator.robot, task.target_object.robot)
        ]

    def capture(self, delta, *, render=True):
        for robot, q in self.initial:
            robot.set_qpos(q.clone(), zero_velocity=True)
        rgb, truth = expose(
            self.task, delta, self.nominal, madrona=self.madrona, render=render
        )
        np.testing.assert_allclose(
            truth["qpos"][:, 7:], host(self.initial[0][1])[:, 7:], atol=1e-6
        )
        np.testing.assert_allclose(truth["target"], host(self.initial[1][1]), atol=1e-6)
        return rgb, truth
