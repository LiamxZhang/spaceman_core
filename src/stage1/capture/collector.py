"""Stage 1 offline RGB capture. One Genesis scene per worker process."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch


def array(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.array(x, copy=True)


class Collector:
    def __init__(self, batch_size=1, size=84, backend="madrona"):
        import genesis as gs
        from configs.configs import (
            APP_SETTINGS,
            EARTH_BACKGROUND_SETTINGS,
            SCENE_SETTINGS,
            SPACE_BACKGROUND_SETTINGS,
            TPV_CAM_SETTINGS,
        )
        from configs.schema import SceneCameraSpec
        from robots.satellite_manipulator import SatelliteManipulator
        from tasks.RL_task_parallel_stage1 import build_stage1_env

        if backend not in ("rasterizer", "madrona") or batch_size < 1 or size < 1:
            raise ValueError("Invalid backend, batch size or image size")
        self.backend, self.n, self.size = backend, batch_size, size
        renderer = gs.renderers.BatchRenderer(use_rasterizer=True) if backend == "madrona" else None
        # Skip policy observation construction during startup. The actual RL base
        # sensor is enabled separately from the task's observation switch.
        with patch.dict(SCENE_SETTINGS, renderer=renderer, show_viewer=False), patch.dict(
            TPV_CAM_SETTINGS, enable_recording=False
        ):
            self.env = build_stage1_env(
                num_envs=batch_size,
                env_spacing=(0.0, 0.0),
                enable_visual_obs=False,
                enable_camera_recording=False,
                target_position_noise=False,
                image_shape=(3, size, size),
            )
        task = self.task = self.env.task
        sim = task.gsim
        self.scene = sim.scene
        self.context = self.scene.visualizer._context
        if backend == "rasterizer":
            # Allocate exactly one instance per visual geom, select its source
            # environment on each forced update. Zero spacing keeps local frames.
            self.context.rendered_envs_idx = [0]
        # Use the same name-based asset lookup as RLTask.initialize. Older Robot
        # versions only accept SatelliteSpec when given an explicit asset_spec.
        # The sensor copies this configuration during construction.
        with patch.dict(task.satellite_manipulator_spec.camera.base.camera, res=(size, size)):
            task.satellite_manipulator = SatelliteManipulator(
                name=task.satellite_manipulator_id,
                scene_camera_spec=SceneCameraSpec(base=task.scene_spec.cameras.base),
                sensors=[],
                backends=[],
            )
        if not task.initialize():
            raise RuntimeError("Stage 1 scene initialization failed")
        self.sensor = task.satellite_manipulator.rl_base_camera
        if self.sensor is None or self.sensor._batch_cam is None or task.grasp_point_marker is None:
            raise RuntimeError("Missing base camera or grasp marker")
        # GenesisSim hides the duplicate spheres for its shared viewer. Restore
        # each environment's own sky and Earth for isolated rendering.
        for entity, cfg in (
            (sim.space_background, SPACE_BACKGROUND_SETTINGS),
            (sim.earth_background, EARTH_BACKGROUND_SETTINGS),
        ):
            if entity is not None and batch_size > 1:
                entity.set_pos(torch.tensor(cfg["pos"], device=task.device).repeat(batch_size, 1))
        if backend == "rasterizer":
            from OpenGL import GL

            renderer = self.scene.visualizer.rasterizer._renderer
            renderer.make_current()
            try:
                device = GL.glGetString(GL.GL_RENDERER)
                if not device:
                    raise RuntimeError(
                        "No OpenGL renderer. Check EGL/GL dispatch libraries, see scripts/stage1/local.sh"
                    )
                self.render_device = device.decode()
            finally:
                renderer.make_uncurrent()
        else:
            batch_renderer = self.scene.visualizer.batch_renderer
            if (
                batch_renderer is None
                or len(batch_renderer.cameras) != 1
                or batch_renderer.cameras[0] is not self.sensor._batch_cam
                or not self.sensor.use_batch_renderer
                or self.sensor.num_envs != batch_size
                or self.scene.n_envs != batch_size
                or tuple(self.sensor._batch_cam.res) != (size, size)
                or self.sensor.normalize
                or not self.sensor.channels_first
            ):
                raise RuntimeError(
                    "Expected one BatchRenderer base camera covering every environment"
                )
            self.render_device = torch.cuda.get_device_name()
        self.base = task.satellite_manipulator.robot
        self.target = task.target_object.robot
        self.start_base = array(self.base.get_qpos()).reshape(batch_size, -1)
        self.start_target = array(self.target.get_qpos()).reshape(batch_size, -1)
        self.seed = APP_SETTINGS["seed"]
        self.genesis_version = gs.__version__

    def _render(self, diagnostics=False, effects=True, with_depth=False):
        s = self.sensor
        cam = s._batch_cam
        if self.backend == "madrona":
            # One pose update and one render call for all environments.
            s.prepare_batch_render(force_render=True)
            raw, depth, seg, _ = cam.render(
                depth=diagnostics or with_depth, segmentation=diagnostics, force_render=True
            )
            if not torch.is_tensor(raw) or raw.device != self.task.device:
                raise RuntimeError("BatchRenderer RGB is not on the simulation GPU")
            rgb = s._format_batched_rgb(raw)
            if not rgb.flatten(1).any(1).all():
                raise RuntimeError("Black BatchRenderer frame before glare")
        else:
            pos, look, up = s._update_batched_pose()
            frames, depths, masks = [], [], []
            try:
                for i in range(self.n):
                    self.context.rendered_envs_idx[0] = i
                    cam.set_pose(pos=pos[i], lookat=look[i], up=up[i])
                    raw, *_ = cam.render(rgb=True, force_render=True)
                    frames.append(array(raw))
                    if not frames[-1].any():
                        raise RuntimeError(f"Black camera frame before effects in environment {i}")
                    if diagnostics or with_depth:
                        # Depth-only and segmentation use the same single sample.
                        # The multisampled RGB pass resolves edge depth differently.
                        _, d, m, _ = cam.render(
                            rgb=False, depth=True, segmentation=diagnostics, force_render=True
                        )
                        depths.append(array(d))
                        if diagnostics:
                            masks.append(array(m))
            finally:
                self.context.rendered_envs_idx[0] = 0
            rgb = s._format_batched_rgb(np.stack(frames))
            depth = np.stack(depths) if depths else None
            seg = np.stack(masks) if masks else None
        if effects:
            rgb = s._apply_image_effects(rgb)
        return (
            array(rgb),
            array(depth) if diagnostics or with_depth else None,
            array(seg) if diagnostics else None,
        )

    def _readback(self):
        task = self.task
        p, q = task._get_base_pose()
        if self.backend == "madrona":
            # Same link transform as ParallelRLTask, without a Python loop over worlds.
            from utils.utils import as_rotation_matrix

            link = self.target.get_link(task.target_link_name)
            h = link.get_quat().reshape(self.n, 4)
            g = (
                link.get_pos().reshape(self.n, 3)
                + as_rotation_matrix(h, order="wxyz") @ task.target_grasp_offset_local
            )
        else:
            g, h = task._get_target_grasp_pose()
        task._sync_grasp_point_marker(g, h)
        marker = task.grasp_point_marker.get_pos().reshape(self.n, 3)
        goal, goal_q = task._compute_desired_base_pose(g, h)
        target = self.target.get_qpos().reshape(self.n, -1)[:, :7]

        def relative(pos, quat):
            return torch.cat(
                (
                    task._world_vector_to_base_local(pos - p, q),
                    task._quaternion_multiply_wxyz(task._quaternion_conjugate_wxyz(q), quat),
                ),
                dim=1,
            )

        if not torch.allclose(marker, task._get_grasp_marker_pos(g, h), atol=1e-6, rtol=0):
            raise RuntimeError("Grasp marker desynchronized")
        return {
            k: array(v)
            for k, v in {
                "base_world": torch.cat((p, q), dim=1),
                "target_world": target,
                "grasp_world": torch.cat((g, h), dim=1),
                "marker_world": marker,
                "goal_world": torch.cat((goal, goal_q), dim=1),
                "target_in_base": relative(target[:, :3], target[:, 3:]),
                "grasp_in_base": relative(g, h),
                "goal_in_base": relative(goal, goal_q),
                "arm_q": self.base.get_qpos().reshape(self.n, -1)[:, 7:],
            }.items()
        }

    @torch.no_grad()
    def capture(self, sample_id, base_world, target_world, *, diagnostics=False, effects=True, with_depth=False):
        """Capture an ordered batch of static pose pairs (xyz metres, wxyz)."""
        ids = tuple(sample_id)
        if (
            isinstance(sample_id, str)
            or len(ids) != self.n
            or not all(isinstance(i, str) and i.strip() and "\0" not in i for i in ids)
            or len(set(ids)) != self.n
        ):
            raise ValueError("Supply a unique nonempty string sample_id per environment")
        poses = [array(x).astype(np.float32) for x in (base_world, target_world)]
        for pose in poses:
            if (
                pose.shape != (self.n, 7)
                or not np.isfinite(pose).all()
                or np.any(abs(np.linalg.norm(pose[:, 3:], axis=1) - 1) > 1e-5)
            ):
                raise ValueError("Expected finite (batch,7) poses with unit wxyz quaternions")
        t = self.scene.t
        begin = perf_counter()
        for entity, initial, pose in zip(
            (self.base, self.target), (self.start_base, self.start_target), poses
        ):
            state = initial.copy()
            state[:, :7] = pose
            entity.set_qpos(
                torch.as_tensor(state, device=self.task.device),
                zero_velocity=True,
                skip_forward=False,
            )
        truth = self._readback()
        for key, pose in zip(("base_world", "target_world"), poses):
            if not np.allclose(truth[key], pose, rtol=0, atol=1e-5):
                raise RuntimeError(f"{key} readback mismatch for {ids}")
        updated = perf_counter()
        rgb, depth, seg = self._render(diagnostics, effects, with_depth)
        rendered = perf_counter()
        if self.scene.t != t:
            raise RuntimeError("Simulation advanced during zero-step capture")
        if (
            rgb.shape != (self.n, 3, self.size, self.size)
            or rgb.dtype != np.uint8
            or np.any(rgb.max(axis=(1, 2, 3)) == 0)
        ):
            raise RuntimeError(f"Invalid or black RGB for {ids}")
        if diagnostics or with_depth:
            truth["depth"] = depth
        if diagnostics:
            truth["segmentation"] = seg
        sensor = self.sensor
        cam = sensor._batch_cam
        truth.update(
            camera_pos=array(sensor.cam_pos),
            camera_lookat=array(sensor.cam_lookat),
            camera_up=array(sensor.cam_up),
        )
        meta = dict(
            scene_t=int(t),
            seed=self.seed,
            backend=self.backend,
            genesis=self.genesis_version,
            light=self.task.gsim.light_preset,
            effects=effects,
            camera=sensor.config,
            image_shape=list(rgb.shape[1:]),
            num_envs=self.n,
            scene=self.task.scene_spec.scene_id,
            carrier=self.task.satellite_manipulator_id,
            target=self.task.target_satellite_id,
            renderer=self.render_device,
            layout="uint8 CHW RGB",
            K=[[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1]],
            clipping_m=[cam.near, cam.far],
            state_ms=1000 * (updated - begin),
            render_read_ms=1000 * (rendered - updated),
            rows=[
                dict(sample_id=k, env_idx=i, sha256=sha256(rgb[i].tobytes()).hexdigest())
                for i, k in enumerate(ids)
            ],
        )
        if diagnostics:
            renderer = (
                self.context
                if self.backend == "rasterizer"
                else self.scene.visualizer.batch_renderer
            )
            meta["segmentation_codes"] = {str(i): k for i, k in renderer.seg_idxc_map.items()}
        return CaptureBatch(ids, rgb, truth, meta)


@dataclass
class CaptureBatch:
    sample_id: tuple[str, ...]
    rgb: np.ndarray
    truth: dict
    metadata: dict

    def prefix(self, length):
        """Remove internal tail padding before persistence."""
        if not 0 < length <= len(self.sample_id):
            raise ValueError("Invalid number of valid rows")
        return CaptureBatch(
            self.sample_id[:length],
            self.rgb[:length],
            {k: v[:length] for k, v in self.truth.items()},
            dict(self.metadata, rows=self.metadata["rows"][:length]),
        )

    def save(self, directory):
        """Save one new shard. A manifest written last marks a complete shard."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        np.save(path / "rgb.npy", self.rgb, allow_pickle=False)
        np.savez(path / "truth.npz", sample_id=self.sample_id, **self.truth)
        (path / "manifest.json").write_text(json.dumps(self.metadata, indent=2, allow_nan=False))
