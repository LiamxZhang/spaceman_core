"""CPU contracts only. Synthetic pixels, real expert, no Genesis scene."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stage1.capture.collector import CaptureBatch
from stage1.planning import ExpertPlanner, h1_setpoints
from stage1.vision.generate import Sampling, split_rows, collect, finalize, label, B2
from stage1.vision.data import Samples, observation
from stage1.vision.network import load
from stage1.vision.train import train
from stage1.vision.evaluate import evaluate
from stage1.vision.closed_loop import expose
from stage1.vision.runtime import worker
from stage1.vision.metrics import TICKS, prediction, execution

BASE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
TARGET = np.array([-1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


class FakeCamera:
    n = 3

    def _readback(self):
        return dict(
            goal_world=BASE[None], target_world=TARGET[None], grasp_world=TARGET[None]
        )

    def capture(self, names, base, target):
        measured = np.asarray(base, dtype=np.float32).copy()
        measured[:, 0] += 2e-6
        goal = np.tile(BASE, (self.n, 1))
        goal[:, :2] = target[:, :2] - TARGET[:2]
        rgb = np.stack(
            [
                np.full(
                    (3, 84, 84),
                    1 + int(sha256(key.encode()).hexdigest()[:4], 16) % 255,
                    dtype=np.uint8,
                )
                for key in names
            ]
        )
        rows = [
            dict(sample_id=k, sha256=sha256(x.tobytes()).hexdigest())
            for k, x in zip(names, rgb)
        ]
        return CaptureBatch(
            tuple(names),
            rgb,
            dict(
                base_world=measured,
                target_world=target,
                goal_world=goal,
                grasp_world=target,
            ),
            dict(rows=rows),
        )


def synthetic_data(root):
    sampling = Sampling()
    groups = split_rows(11, sampling.seed, 0.1, 0.3)
    for rank in range(2):
        folder = root / f"rank_{rank:04d}"
        folder.mkdir(parents=True)
        collect(FakeCamera(), folder, sampling, groups, rank, 2, 3)
    finalize(root, sampling, groups, 84)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("images")
    synthetic_data(root)
    return root


@pytest.mark.parametrize("distance", [2.0, 8.4])
def test_compact_exact(distance):
    s = Sampling(axial=(distance, distance), shift=0, angle=(1.0, 1.0))
    start, _ = s.sample(10, 0, BASE, np.array([1, 0, 0]), TARGET)
    tr = ExpertPlanner().plan(start, BASE).trajectory
    compact, _ = label(tr)
    decoded = B2.decode(compact, start)
    for key in ("ref", "v", "omega", "a"):
        np.testing.assert_allclose(
            decoded.kinematics(TICKS)[key], tr.kinematics(TICKS)[key], atol=1e-9
        )
    np.testing.assert_allclose(
        h1_setpoints(decoded, start, [0, 100, 8999]),
        h1_setpoints(tr, start, [0, 100, 8999]),
        atol=1e-9,
    )
    result = prediction(decoded, compact, BASE, np.array([1, 0, 0]))
    assert result["prediction"]["rmse_mm"] < 1e-7
    assert result["planned"]["strict_corridor"]
    p = decoded.kinematics(TICKS)
    status = np.zeros((900, 3))
    status[-1] = [1, 0, 34]
    trace = (
        np.c_[p["ref"], p["v"], p["omega"]],
        status,
        np.zeros(9000),
        np.zeros((9000, 6)),
        np.zeros(9000),
    )
    scored = execution(decoded, trace, BASE, np.array([1, 0, 0]))
    assert scored["task"]["success"] and scored["tracking"]["rmse_mm"] == 0


def test_alignment_and_split(data):
    with np.load(data / "index.npz") as z:
        assert len(set(z["sample_id"])) == 11
        assert list(z["split"]).count("test") == 3
        for i, y in enumerate(z["b2"]):
            tr = B2.decode(y, z["self_state"][i])
            np.testing.assert_allclose(
                tr.sample(tr.duration), z["goal_world"][i], atol=1e-7
            )
        idx = [0, 2, 4]
        obs, *_ = expose(FakeCamera(), z["sample_id"][idx].tolist(), z, idx, "fusion")
        assert set(obs) == {"rgb", "self_state"}
    rgb = Samples(data, "train", "rgb", "b2")
    assert "self_state" not in rgb.data and "privileged_state" not in rgb.data
    rgb.data["sha256"][0] = "wrong"
    with pytest.raises(ValueError, match="RGB mismatch"):
        rgb[0]
    with pytest.raises(ValueError):
        split_rows(2, 42, 0.1, 0.2)
    with pytest.raises(ValueError):
        Sampling(fraction=(0.0, 1.1))


@pytest.mark.parametrize(
    "mode,kind", [("state", "b2"), ("rgb", "brake_spline"), ("fusion", "b2")]
)
def test_pipeline(data, mode, kind, tmp_path):
    args = SimpleNamespace(
        mode=mode,
        kind=kind,
        data=data,
        batch=2,
        epochs=1,
        workers=0,
        lr=1e-4,
        seed=1,
        closed_loop=False,
        limit=None,
        checkpoint=tmp_path / "train" / "best.pt",
    )
    with worker(tmp_path / "train", "cpu") as w:
        train(w, args)
    model, _, codec, size = load(args.checkpoint, "cpu")
    assert codec.kind == kind and size == 84
    if mode != "state":
        obs = observation(
            mode, rgb=np.zeros((1, 3, 84, 84), np.uint8), self_state=BASE[None]
        )
        with pytest.raises(ValueError):
            model(dict(obs, privileged_state=torch.zeros(1, 9)))
    with worker(tmp_path / "eval", "cpu") as w:
        evaluate(w, args)
    report = json.loads((tmp_path / "eval" / "summary.json").read_text())
    assert report["valid"] == report["total"] == 3 and "prediction" in report


def test_h1_adapter_with_static_feedback(monkeypatch, data):
    """Drive the actual PID and H1 with mocked plant I/O through the full terminal window."""
    from unittest.mock import Mock
    from controllers.pid import PIDController
    from stage1.vision import closed_loop
    from tasks.RL_task_parallel_stage1 import ParallelStage1BaseTask

    with np.load(data / "index.npz") as index:
        tr = B2.decode(index["b2"][0], index["self_state"][0])
    root = torch.tensor(tr.start, dtype=torch.float32).repeat(2, 1)
    grasp = torch.tensor(TARGET, dtype=torch.float32).repeat(2, 1)
    pid = PIDController.__new__(PIDController)
    pid.datatype = torch.float32
    pid.device = "cpu"
    pid.dt = 0.003
    pid.init_P = pid.init_I = pid.init_D = pid.init_setpoint = torch.zeros(6)
    pid.output_limits = [(-250.0, 250.0)] * 3 + [(-400.0, 400.0)] * 3
    pid.prev_error = None
    pid.logger = Mock()
    robot = Mock()
    robot.get_dofs_position.return_value = torch.zeros(2, 8)
    robot.get_vel.return_value = robot.get_ang.return_value = torch.zeros(2, 3)
    robot.get_contacts.return_value = {
        "valid_mask": torch.zeros(2, 0, dtype=torch.bool)
    }
    manip = SimpleNamespace(
        pid=pid,
        robot=robot,
        device="cpu",
        datatype=torch.float32,
        motors_dof=list(range(6)),
        fingers_dof=[6, 7],
        step=pid.step,
        set_pid_enabled=pid.set_enabled,
        update_state=Mock(),
    )
    task = SimpleNamespace(
        satellite_manipulator=manip,
        num_envs=2,
        device="cpu",
        target_object=Mock(),
        gsim=Mock(),
        base_control_decimation=10,
        max_steps=900,
        success_hold_steps=34,
        control_dt=0.03,
        base_goal_threshold=1.1,
        nominal_base_pos=torch.zeros(2, 3),
        nominal_base_quat=torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1),
        target_dock_dir_local=torch.tensor([-1.0, 0.0, 0.0]),
        base_goal_hold_count=torch.ones(2, dtype=torch.int32),
        _get_target_grasp_pose=lambda: (grasp[:, :3], grasp[:, 3:]),
        _get_base_pose=lambda: (root[:, :3], root[:, 3:]),
        _get_pid_link_pose=lambda: (root[:, :3], root[:, 3:]),
        _update_io_tensors=Mock(),
        is_success=lambda: torch.zeros(2, dtype=torch.bool),
        is_failure=lambda: torch.zeros(2, dtype=torch.bool),
    )
    task._compute_desired_base_pose = (
        lambda g, q: ParallelStage1BaseTask._compute_desired_base_pose(task, g, q)
    )
    for i, field in enumerate(closed_loop.FIELDS):
        setattr(task, field, torch.tensor([i, i + 1.0]))
    task._update_io_tensors.side_effect = lambda: task.base_linear_speed.add_(1)
    monkeypatch.setattr(closed_loop, "TICKS", TICKS[:350])
    trace = closed_loop.replay(task, [tr, None])
    assert pid.world_frame_attitude and pid.Kp.tolist() == [6000] * 3 + [4000] * 3
    assert task.gsim.step.call_count == 350 and task._update_io_tensors.call_count == 35
    assert trace[-1].shape == (34, 2, 8)
    np.testing.assert_array_equal(trace[-1][:, 0, 0], np.arange(2, 36))
    np.testing.assert_array_equal(trace[-1][-1, 1, 1:], np.arange(2, 9))
    assert trace[0].shape == (350, 2, 13) and not trace[2].any()
    np.testing.assert_allclose(
        pid.setpoint[0].numpy(), h1_setpoints(tr, root[0].numpy(), 349), atol=1e-6
    )


class DepthCamera(FakeCamera):
    distance = 8.0
    focal = 50.0

    def capture(self, names, base, target, *, with_depth=False):
        batch = super().capture(names, base, target)
        batch.metadata.update(
            K=[[self.focal, 0, 42], [0, self.focal, 42], [0, 0, 1]],
            clipping_m=[0.1, 100.0],
            image_shape=[3, 84, 84],
            scene="test",
            carrier="base",
            target="sat",
            backend="mock",
        )
        batch.truth.update(
            camera_pos=base[:, :3],
            camera_lookat=base[:, :3] - 1,
            camera_up=np.ones((self.n, 3)),
            arm_q=np.zeros((self.n, 8)),
        )
        if with_depth:
            depth = np.full((self.n, 84, 84), self.distance, np.float32)
            depth[:, :30, :] = 100.0
            depth[:, 42, 42] += batch.rgb[:, 0, 0, 0] / 255
            batch.truth["depth"] = depth
        return batch


def create_range_data(root):
    from stage1.vision.ranging import Beams

    sampling = Sampling()
    groups = split_rows(11, sampling.seed, 0.1, 0.3)
    for rank in range(2):
        folder = root / f"rank_{rank:04d}"
        folder.mkdir(parents=True)
        collect(
            DepthCamera(), folder, sampling, groups, rank, 2, 3, Beams(9, 60, 0.3, 20)
        )
    finalize(root, sampling, groups, 84, Beams(9, 60, 0.3, 20))


@pytest.fixture(scope="module")
def range_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("range_images")
    create_range_data(root)
    return root


def test_beam_geometry_and_noise():
    from dataclasses import asdict
    from stage1.vision.ranging import Beams, Noise, scan, measure, noise_from

    camera = dict(
        image_shape=[3, 5, 5],
        K=[[2, 0, 2.5], [0, 2, 2.5], [0, 0, 1]],
        clipping_m=[0.1, 100],
    )
    depth = np.full((2, 5, 5), 4.0)
    depth[1, 2, 2] = 99.99
    depth[1, 1, 1:4] = [0.2, np.nan, 21]
    grid = Beams(grid=3, fov_deg=60, min_m=0.3)
    d = scan(depth, camera, grid)
    assert d[0, 1, 1] == 4 and d[0, 0, 0] == pytest.approx(4 * np.sqrt(1.5))
    assert not d[1, 0].any() and d[1, 1, 1] == 0
    np.testing.assert_array_equal(scan(depth, camera, Beams(grid=1)), d[:, 1:2, 1:2])
    with pytest.raises(ValueError, match="outside camera"):
        scan(depth, camera, Beams(grid=3, fov_deg=150))
    with pytest.raises(ValueError, match="repeated pixels"):
        scan(depth, camera, Beams(grid=3, fov_deg=1))
    with pytest.raises(ValueError):
        Noise(dropout=1.1)
    cfg = dict(beams=asdict(grid), seed=42, center_only=False, noise=asdict(Noise()))
    first = measure(d[1], "abc", cfg)
    assert not first[:, 0].any()
    np.testing.assert_array_equal(first, measure(d[1], "abc", cfg))
    assert not np.array_equal(first, measure(d[1], "abc", cfg, 1))
    assert not measure(d[0], "abc", dict(cfg, noise=asdict(Noise(dropout=1)))).any()
    cfg["noise"] = noise_from(SimpleNamespace(ideal_range=True))
    np.testing.assert_allclose(measure(d[0], "abc", cfg)[0], d[0] / 20)
    cfg["center_only"] = True
    assert measure(d[0], "abc", cfg).shape == (2, 1, 1)


def test_range_backfill(range_data, tmp_path):
    from stage1.vision.backfill import backfill
    from stage1.vision.range_store import merge_ranges, read_ranges, digest
    from stage1.vision.ranging import Beams

    original = digest(range_data / "index.npz")
    for rank in range(3):
        folder = tmp_path / f"rank_{rank:04d}"
        folder.mkdir()
        backfill(DepthCamera(), range_data, folder, rank, 3, Beams(9, 60, 0.3, 20))
        if not rank:
            with pytest.raises(ValueError, match="incomplete"):
                merge_ranges(range_data, tmp_path, Beams(9, 60, 0.3, 20))
    merge_ranges(range_data, tmp_path, Beams(9, 60, 0.3, 20))
    assert digest(range_data / "index.npz") == original
    with np.load(next(range_data.glob("rank_*/batch_*/truth.npz"))) as truth:
        assert "depth" not in truth and "segmentation" not in truth
    with np.load(range_data / "index.npz") as z:
        ids = z["sample_id"]
    a, cfg = read_ranges(range_data, tmp_path, ids, 84)
    b, _ = read_ranges(range_data, range_data, ids, 84)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (11, 9, 9) and cfg["beams"]["grid"] == 9
    with pytest.raises(ValueError, match="sample_id"):
        read_ranges(range_data, tmp_path, ids[::-1], 84)
    cam = DepthCamera()
    cam.focal += 1
    with pytest.raises(ValueError, match="camera or scene"):
        backfill(cam, range_data, folder, 0, 1, Beams(9, 60, 0.3, 20))
    with (tmp_path / "ranges.npz").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        read_ranges(range_data, tmp_path, ids, 84)


@pytest.mark.parametrize(
    "mode,center,kind",
    [
        ("fusion_range", False, "b2"),
        ("self_range", False, "brake_spline"),
        ("fusion_range", True, "b2"),
    ],
)
def test_range_pipeline(range_data, tmp_path, mode, center, kind):
    args = SimpleNamespace(
        mode=mode,
        kind=kind,
        data=range_data,
        batch=3,
        epochs=1,
        workers=0,
        lr=1e-4,
        seed=42,
        closed_loop=False,
        limit=None,
        center_only=center,
        checkpoint=tmp_path / "train" / "best.pt",
    )
    with worker(tmp_path / "train", "cpu") as w:
        train(w, args)
    model, _, _, _ = load(args.checkpoint, "cpu")
    ds = Samples(range_data, "test", mode, kind, ranging=model.ranging)
    assert (
        not {"target_world", "axis_world", "goal_world", "privileged_state"}
        & ds.data.keys()
    )
    assert ("shard" in ds.data) == (mode == "fusion_range")
    with np.load(range_data / "index.npz") as z:
        names = z["sample_id"][ds.rows].tolist()
        fresh, *_ = expose(DepthCamera(), names, z, ds.rows, mode, model.ranging)
        cam = DepthCamera()
        cam.distance += 1
        changed, *_ = expose(cam, names, z, ds.rows, mode, model.ranging)
        assert not torch.equal(changed["ranging"], fresh["ranging"])
    for j in range(len(ds)):
        obs, _ = ds[j]
        assert set(obs) == (
            {"ranging", "self_state", "rgb"}
            if mode == "fusion_range"
            else {"ranging", "self_state"}
        )
        torch.testing.assert_close(fresh["ranging"][j], obs["ranging"])
    assert fresh["ranging"].shape == (3, 2, 1 if center else 9, 1 if center else 9)
    with pytest.raises(ValueError, match="fields"):
        model(dict(fresh, goal_world=torch.ones(3, 7)))
    with pytest.raises(ValueError, match="mismatch"):
        Samples(range_data, "test", mode, kind, ranging=dict(model.ranging, camera={}))
    args.range_dropout = 1.0
    with worker(tmp_path / "eval", "cpu") as w:
        evaluate(w, args)
    report = json.loads((tmp_path / "eval" / "summary.json").read_text())
    assert report["range_coverage"]["empty_frames"] == 3
    assert report["valid"] == 3 and "stop_axial_mm" in report["prediction"]


def test_thin_surface_and_blocked_center():
    from dataclasses import asdict
    from stage1.vision.ranging import (
        Beams,
        Noise,
        beam_pixels,
        scan,
        measure,
        beams_from,
    )
    from stage1.vision.range_store import coverage, grid_comparison
    from stage1.vision.network import build

    camera = dict(
        image_shape=[3, 336, 336],
        K=[[193.2618924, 0, 168], [0, 193.2618924, 168], [0, 0, 1]],
        clipping_m=[0.1, 20],
    )
    args = SimpleNamespace(range_grid=None, range_fov=80, range_min=3, range_max=20)
    beams = beams_from(args, 336)
    assert beams.grid == 129 and beams_from(args, 84).grid == 33
    u, v, _ = beam_pixels(camera, beams)
    depth = np.full((3, 336, 336), 20.0)
    depth[:, 168, 168] = 0.89
    depth[0, v[91], u[38] : u[52]] = 8.0
    depth[1, v[91] + 1, u[38] : u[52]] = 8.0
    diagnostics = {}
    clean = scan(depth, camera, beams, diagnostics=diagnostics)
    assert clean[:, 64, 64].sum() == 0 and (clean[0] > 0).sum() == 14
    assert not clean[1:].any()
    stats = coverage(clean, **diagnostics)
    assert stats["empty_frames"] == 2 and stats["grid_miss_frames"] == 1
    assert stats["no_visible_frames"] == 1 and stats["mean_near_rejected"] == 1
    comparison = grid_comparison(clean)
    assert (
        comparison["129"]["empty_frames"] == 2 and comparison["65"]["empty_frames"] == 3
    )
    cfg = dict(
        beams=asdict(beams),
        noise=asdict(Noise(0, 0, 0, 0)),
        center_only=False,
        seed=42,
        pool_limit=17,
    )
    for stride in (1, 2, 4):
        cfg["stride"] = stride
        g = 128 // stride + 1
        np.testing.assert_array_equal(
            scan(depth, camera, Beams(grid=g)), clean[:, ::stride, ::stride]
        )
        pair = measure(clean[0], "a", cfg)
        assert pair.shape == (2, g, g)
        np.testing.assert_allclose(pair[0], clean[0, ::stride, ::stride] / 20)
        model = build("self_range", 336, torch.randn(3, 14), torch.zeros(3, 7), cfg)
        assert sum(p.numel() for p in model.encoder.sensor.parameters()) < 200000
        pred = model(
            {"self_state": torch.zeros(1, 7), "ranging": torch.from_numpy(pair[None])}
        )
        assert pred.shape == (1, 14) and torch.isfinite(pred).all()
        pred.sum().backward()
    with pytest.raises(ValueError, match="stride"):
        measure(clean[0], "a", dict(cfg, stride=3))


@pytest.mark.parametrize("mode", ["fusion_range", "fusion_geo"])
def test_large_grid_checkpoint_and_replay(tmp_path, mode):
    from stage1.vision.ranging import Beams
    from stage1.vision.backfill import backfill
    from stage1.vision.range_store import merge_ranges

    class ThinCamera(DepthCamera):
        def capture(self, names, base, target, *, with_depth=False):
            from scipy.spatial.transform import Rotation

            batch = super().capture(names, base, target)
            rot = Rotation.from_quat(np.roll(base[:, 3:], -1, axis=1))
            batch.truth.update(
                camera_pos=base[:, :3] + rot.apply([0.25, 0.5, 0.4]),
                camera_lookat=base[:, :3] + rot.apply([-0.5, 0.55, 0.75]),
                camera_up=rot.apply([0, 0, 1]),
            )
            batch.rgb = np.repeat(np.repeat(batch.rgb, 4, axis=2), 4, axis=3)
            for row, x in zip(batch.metadata["rows"], batch.rgb):
                row["sha256"] = sha256(x.tobytes()).hexdigest()
            batch.metadata.update(
                image_shape=[3, 336, 336],
                K=[[193.26189, 0, 168], [0, 193.26189, 168], [0, 0, 1]],
            )
            if with_depth:
                depth = np.full((self.n, 336, 336), 20.0, np.float32)
                depth[:, :, 164:174] = 0.89
                depth[:, 240:244, 120:158] = 8.0
                batch.truth["depth"] = depth
            return batch

    root = tmp_path / "old"
    folder = root / "rank_0000"
    folder.mkdir(parents=True)
    sampling = Sampling()
    groups = split_rows(8, sampling.seed, 0.125, 0.375)
    collect(ThinCamera(), folder, sampling, groups, 0, 1, 3)
    finalize(root, sampling, groups, 336)
    ranges = tmp_path / "new"
    rank = ranges / "rank_0000"
    rank.mkdir(parents=True)
    backfill(ThinCamera(), root, rank, 0, 1, Beams())
    merge_ranges(root, ranges, Beams())
    summary = json.loads((ranges / "ranges.json").read_text())
    assert summary["coverage"]["center_hit_rate"] == 0
    assert summary["coverage"]["frame_hit_rate"] == 1
    assert set(summary["train_grids"]) == {"33", "65", "129"}
    args = SimpleNamespace(
        mode=mode,
        kind="b2",
        data=root,
        ranges=ranges,
        seed=42,
        range_stride=2,
        center_only=False,
        batch=2,
        workers=0,
        epochs=1,
        lr=1e-4,
    )
    with worker(tmp_path / "train", "cpu") as w:
        train(w, args)
    model, mode, _, _ = load(tmp_path / "train" / "best.pt", "cpu")
    ds = Samples(root, "test", mode, "b2", ranges=ranges, ranging=model.ranging)
    with np.load(root / "index.npz") as z:
        obs, *_ = expose(
            ThinCamera(),
            z["sample_id"][ds.rows].tolist(),
            z,
            ds.rows,
            mode,
            model.ranging,
        )
    if mode == "fusion_geo":
        assert set(obs) == {"geometry", "rgb", "self_state"}
        assert obs["geometry"].shape == (3, 22)
        assert (obs["geometry"][:, -1] == 1).all()
        assert (
            not {"target_world", "privileged_state", "goal_world", "axis_world"}
            & ds.data.keys()
        )
        with pytest.raises(ValueError, match="fields"):
            model(dict(obs, axis_world=torch.ones(3, 3)))
        with pytest.raises(ValueError, match="training data"):
            ds.training_geometry()
        train_data = Samples(
            root, "train", mode, "b2", ranges=ranges, ranging=model.ranging
        )
        fit = train_data.training_geometry()
        torch.testing.assert_close(
            model.encoder.geo.mean, fit[fit[:, -1] > 0, :-1].mean(0)
        )
        args.checkpoint = tmp_path / "train" / "best.pt"
        args.range_dropout = 1.0
        args.limit = None
        args.closed_loop = False
        with worker(tmp_path / "eval", "cpu") as w:
            evaluate(w, args)
        report = json.loads((tmp_path / "eval" / "summary.json").read_text())
        assert report["range_coverage"]["empty_frames"] == 3
    else:
        assert obs["ranging"].shape == (3, 2, 65, 65)
        assert not obs["ranging"][:, :, 32, 32].any()
    for i in range(3):
        key = "geometry" if mode == "fusion_geo" else "ranging"
        torch.testing.assert_close(obs[key][i], ds[i][0][key])
    with torch.no_grad():
        assert torch.isfinite(model(obs)).all()


def test_settling_in_evaluation(data, tmp_path, monkeypatch):
    """Serialize a batch with an invalid prediction, one valid row and one pad."""
    from stage1.vision import closed_loop, network

    with np.load(data / "index.npz") as index:
        test = index["split"] == "test"
        params = index["b2"][test]
        sample_id = index["sample_id"][test][1]
    params[0, 12] = -1

    class FixedOutput:
        ranging = None

        def __call__(self, obs):
            return torch.tensor(params)

    monkeypatch.setattr(
        network, "load", lambda *args: (FixedOutput(), "fusion", B2, 84)
    )
    camera = FakeCamera()
    camera.task = SimpleNamespace(
        success_hold_steps=34,
        base_control_decimation=10,
        max_steps=900,
        base_goal_band=0.05,
        base_axial_position_band=0.04,
        base_lateral_position_band=0.03,
        base_attitude_band=0.03,
        base_stop_speed_threshold=0.025,
        base_stop_axial_speed_threshold=0.020,
        base_stop_lateral_speed_threshold=0.010,
        base_stop_angular_speed_threshold=0.010,
        base_to_target_dir_nominal=torch.tensor([[1.0, 0.0, 0.0]]).repeat(3, 1),
    )

    def replay(task, trajectories):
        assert trajectories[0] is None and len(trajectories) == 2
        root = np.zeros((9000, 3, 13))
        root[:, 1, :7] = trajectories[1].sample(TICKS)
        window = np.zeros((34, 3, 8))
        window[:, 1, 4:6] = 0.08
        return (
            root,
            np.zeros((900, 3, 3)),
            np.zeros((9000, 3)),
            np.zeros((9000, 3, 6)),
            np.zeros((9000, 3)),
            window,
        )

    monkeypatch.setattr(closed_loop, "replay", replay)
    args = SimpleNamespace(
        data=data, checkpoint="mock", limit=2, envs_per_gpu=3, closed_loop=True
    )
    out = tmp_path / "test"
    with worker(out, "cpu") as w:
        monkeypatch.setattr(w, "collector", lambda *args: camera)
        evaluate(w, args)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["invalid"] == 1
    assert summary["settling"]["position_only_miss"]["count"] == 1
    assert summary["settling"]["settled_not_arrived"] == {"count": 1, "rate_all": 0.5}
    with np.load(out / "rank_0000" / "settling_000000.npz") as z:
        assert z["sample_id"].tolist() == [sample_id]
        assert z["root"].shape == (341, 1, 13)
        assert z["task"].shape == (34, 1, 8)
        np.testing.assert_allclose(z["root"][-1, :, :7], z["stop"])
