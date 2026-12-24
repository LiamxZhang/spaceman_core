"""CPU tests for dispatch, batch rendering contracts and expert pairing."""

import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from stage1.capture.checks import check_depth, check_rgb, diagnose_replay, replay_check
from stage1.capture.collector import CaptureBatch, Collector
from stage1.capture.server import (
    bind_device,
    capture_shards,
    image_probe,
    load_states,
    partitions,
)


def test_depth_roundoff_depends_on_distance():
    # Synthetic example matching the server's count and approximate peak at 10 m.
    reference = np.full((2, 84, 84), 10, np.float32)
    sample = reference.copy()
    sample[1, 3, :59] += 0.00017643
    stats = check_depth(sample, reference, (0.1, 20), "swap")
    assert stats["changed_pixels"] == 59 and stats["total_pixels"] == 14112
    assert stats["max_abs_m"] == pytest.approx(0.00017643, abs=1e-6)
    assert stats["failed_pixels"] == 0
    reference[1, 3, 0] = 1
    sample[1, 3, 0] = 1.00017643
    with pytest.raises(AssertionError, match="swap.*env=1 x=0 y=3"):
        check_depth(sample, reference, (0.1, 20), "swap")


@pytest.mark.parametrize("value", [np.nan, np.inf, 0, -1, 9.999, 10.0004, 20])
def test_depth_rejects_invalid_and_shifted_pixels(value):
    expected = np.full((2, 1, 1), 10, np.float32)
    actual = expected.copy()
    actual[0] = value
    with pytest.raises(AssertionError, match="aba.*depth"):
        check_depth(actual, expected, (0.1, 20), "aba")


def test_depth_metric_cap_even_with_long_far_plane():
    expected = np.array([[[80.0]]])
    with pytest.raises(AssertionError, match="repeat.*depth mismatch"):
        check_depth(expected + 0.002, expected, (0.1, 100), "repeat")


@pytest.mark.parametrize("delta", [-1, 1])
def test_slot_swap_rgb_rounding(delta):
    original = np.full((2, 3, 84, 84), 234, np.uint8)
    original[0] = 100
    moved = CaptureBatch(("b", "a"), original[::-1].copy(), {}, {})
    moved.rgb[0, 0, 0, 0] = 234 + delta
    stats = check_rgb(moved, original[::-1], "swap")
    assert stats["max_abs"] == stats["changed_channels"] == 1
    assert stats["mean_abs"] == stats["changed_fraction"] == pytest.approx(1 / 42336)
    assert stats["mismatches"] == 0
    with pytest.raises(AssertionError, match="sample_id.*b.*env_idx.*0"):
        check_rgb(moved, original, "wrong slot")


@pytest.mark.parametrize("value,channels", [(2, 1), (255, 1), (1, 22)])
def test_rgb_limits_are_per_frame(value, channels):
    original = np.zeros((2, 3, 84, 84), np.uint8)
    batch = CaptureBatch(("a", "b"), original.copy(), {}, {})
    # 22 changed values exceed 0.1% of one image but not of the whole batch.
    batch.rgb[1].flat[:channels] = value
    with pytest.raises(AssertionError, match=f"sample_id.*b.*env_idx.*1.*max_abs.*{value},"):
        check_rgb(batch, original, "repeat")


def test_replay_checks_ids_and_separates_hash_changes_from_wrong_frames():
    ids = ["a", "b", "c", "d"]
    poses = np.arange(4)
    reference = np.full((4, 3, 84, 84), 100, np.uint8)
    reference[:, 0, 0, 0] = poses * 10
    seen = {name: sha256(image.tobytes()).hexdigest() for name, image in zip(ids, reference)}
    delta = 1
    wrong_id = False

    def capture(names, base, target):
        rgb = reference[base]
        if "b" in names:
            rgb[names.index("b"), 1, 0, 0] = 100 + delta
        rows = [
            dict(sample_id=name, env_idx=i, sha256=sha256(rgb[i].tobytes()).hexdigest())
            for i, name in enumerate(names)
        ]
        if wrong_id:
            rows.reverse()
        return CaptureBatch(names, rgb, {}, dict(rows=rows))

    args = SimpleNamespace(n=2, capture=capture), ids, poses, poses, seen, reference
    hashes, stats = replay_check(*args)
    assert hashes == 1 and stats["mismatches"] == 0
    assert stats["mean_abs"] == pytest.approx(1 / reference.size)
    delta = 2
    with pytest.raises(AssertionError, match="stress replay.*sample_id.*b.*env_idx.*0"):
        replay_check(*args)
    delta = 0
    wrong_id = True
    with pytest.raises(AssertionError):
        replay_check(*args)


@pytest.mark.parametrize("source", ["slot", "effects", "diagnostics"])
def test_replay_isolates_slot_effects_and_output_flags(tmp_path, source):
    ids = ["a", "b", "c", "d"]
    poses = np.arange(4)
    order = []

    def capture(names, base, target, diagnostics=False, effects=True):
        order.append(tuple(names))
        rgb = np.full((2, 3, 84, 84), 100, np.uint8)
        rgb[:, 0, 0, 0] = base * 10
        if source == "slot" or (source == "effects" and effects):
            rgb[1, 2, 1, 1] += 14
        if source == "diagnostics" and diagnostics:
            rgb[:, 2, 1, 1] += 14
        rows = [
            dict(sample_id=name, env_idx=i, sha256=sha256(rgb[i].tobytes()).hexdigest())
            for i, name in enumerate(names)
        ]
        truth = dict.fromkeys(
            (
                "camera_pos",
                "camera_lookat",
                "camera_up",
                "target_in_base",
                "base_world",
                "target_world",
                "marker_world",
                "segmentation",
            ),
            base,
        )
        return CaptureBatch(tuple(names), rgb, truth, dict(rows=rows))

    c = SimpleNamespace(n=2, size=84, capture=capture)
    reference = np.concatenate(
        [
            capture(ids[i : i + 2], poses[i : i + 2], poses[i : i + 2], diagnostics=True).rgb
            for i in (0, 2)
        ]
    )
    seen = {name: sha256(image.tobytes()).hexdigest() for name, image in zip(ids, reference)}
    swapped, same = {}, {}
    args = c, ids, poses, poses, seen, reference
    _, cross_rgb = replay_check(*args, failures=swapped)
    _, same_rgb = replay_check(*args, swap=False, failures=same)
    assert order[-4:] == [("d", "c"), ("b", "a"), ("c", "d"), ("a", "b")]
    assert cross_rgb["mismatches"] == 4 and cross_rgb["max_abs"] == 14
    assert same_rgb["mismatches"] == (4 if source == "diagnostics" else 0)
    summary = diagnose_replay(c, ids, poses, poses, reference, swapped, same, tmp_path)
    assert summary["reproduced_both"] == 4
    assert summary["raw_swap_over_limit"] == (4 if source == "slot" else 0)
    assert summary["rgb_swap_over_limit"] == (0 if source == "diagnostics" else 4)
    assert summary["diagnostics_changed"] == (4 if source == "diagnostics" else 0)
    assert summary["truth_changed"] == summary["segmentation_changed"] == 0
    assert json.loads((tmp_path / "replay.json").read_text())["summary"] == summary
    assert len(list(tmp_path.glob("cross_*.png"))) == 4


def test_visibility():
    env = dict(LOCAL_RANK="1", LOCAL_WORLD_SIZE="2", CUDA_VISIBLE_DEVICES="4,2")
    assert bind_device(env) == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == env["EGL_DEVICE_ID"] == "2"
    env.update(CUDA_VISIBLE_DEVICES="GPU-first,GPU-second", STAGE1_EGL_DEVICES="1,0")
    assert bind_device(env) == "GPU-second" and env["EGL_DEVICE_ID"] == "0"
    for invalid in ("0", "0,0", "", "-1"):
        with pytest.raises(ValueError):
            bind_device(dict(env, CUDA_VISIBLE_DEVICES=invalid))


@pytest.mark.parametrize("total,world,n", [(1, 4, 8), (17, 3, 4), (32, 4, 8), (1000, 4, 128)])
def test_partition(total, world, n):
    seen = []
    for rank in range(world):
        for rows, slots in partitions(total, rank, world, n):
            assert len(slots) == n and rows == slots[: len(rows)]
            assert all(row % world == rank for row in slots)
            seen.extend(rows)
    assert sorted(seen) == list(range(total))


def test_padding_and_ids(tmp_path):
    def capture(ids, b, t):
        assert len(ids) == len(set(ids)) == 4
        return CaptureBatch(
            tuple(ids),
            np.zeros((4, 3, 2, 2), np.uint8),
            dict(base_world=b, target_world=t),
            dict(rows=[dict(sample_id=i) for i in ids]),
        )

    ids = ["a", "b", "__pad_3", "d", "e", "f", "g"]
    pose = np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (7, 1))
    pose[:, 0] = np.arange(7)
    p = tmp_path / "input.npz"
    np.savez(p, sample_id=ids, base_world=pose, target_world=pose)
    source = load_states(p)
    seen = []
    for rank in range(2):
        out = tmp_path / str(rank)
        capture_shards(SimpleNamespace(n=4, capture=capture), source, rank, 2, out)
        folder = out / "batch_000000"
        rows = json.loads((folder / "manifest.json").read_text())["rows"]
        assert len(rows) == len(np.load(folder / "rgb.npy"))
        with np.load(folder / "truth.npz") as data:
            for j, row in enumerate(rows):
                i = row["source_row"]
                assert ids[i] == row["sample_id"] == data["sample_id"][j]
                assert data["base_world"][j, 0] == i
                seen.append(i)
    assert sorted(seen) == list(range(7))
    ids[-1] = ids[0]
    np.savez(p, sample_id=ids, base_world=pose, target_world=pose)
    with pytest.raises(ValueError):
        load_states(p)


def test_one_render_for_all_slots():
    c = Collector.__new__(Collector)
    c.n = 5
    c.backend = "madrona"
    c.task = SimpleNamespace(device=torch.device("cpu"))
    s = c.sensor = Mock()
    raw = torch.ones((5, 84, 84, 3), dtype=torch.uint8)
    s._batch_cam.render.return_value = (raw, None, None, None)
    s._format_batched_rgb.side_effect = lambda x: x.permute(0, 3, 1, 2).contiguous()
    s._apply_image_effects.side_effect = lambda x: x
    rgb, _, _ = c._render()
    assert rgb.shape == (5, 3, 84, 84)
    s.prepare_batch_render.assert_called_once_with(force_render=True)
    s._batch_cam.render.assert_called_once_with(depth=False, segmentation=False, force_render=True)
    s._batch_cam.render.reset_mock()
    s._batch_cam.render.return_value = (raw, torch.full((5,84,84),8.0), None, None)
    _, depth, seg = c._render(with_depth=True)
    s._batch_cam.render.assert_called_once_with(depth=True, segmentation=False, force_render=True)
    assert depth.shape == (5,84,84) and (depth == 8).all() and seg is None
    raw[2].zero_()
    with pytest.raises(RuntimeError, match="Black"):
        c._render()


@pytest.mark.parametrize("size", [84, 336])
def test_encoder(size):
    rgb = np.ones((2, 3, size, size), np.uint8)
    result = image_probe(rgb, torch.device("cpu"), False)
    assert result["output"] == [2, 12] and result["gradient_norm"] > 0
