"""Genesis Stage 1 worker. Run one batch size per process via scripts/stage1/local.sh."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage1.capture.collector import Collector, array


def rgb_difference(actual, expected, sample_id, env_idx):
    """Measure one independently rendered CHW frame without uint8 wraparound."""
    if (
        actual.shape != expected.shape
        or actual.ndim != 3
        or actual.shape[0] != 3
        or actual.dtype != np.uint8
        or expected.dtype != np.uint8
    ):
        raise ValueError(f"Expected matching uint8 CHW RGB for {sample_id} in env {env_idx}")
    diff = np.abs(actual.astype(np.int16) - expected)
    changed = int(np.count_nonzero(diff))
    return dict(
        sample_id=sample_id,
        env_idx=env_idx,
        max_abs=int(diff.max()),
        mean_abs=float(diff.mean()),
        changed_channels=changed,
        changed_fraction=changed / diff.size,
    )


RGB_MAX_ABS = 1
RGB_MAX_FRACTION = 0.001


def rgb_exceeds_limit(diff):
    return diff["max_abs"] > RGB_MAX_ABS or diff["changed_fraction"] > RGB_MAX_FRACTION


def rgb_summary(differences, frames, context, *, strict=True):
    """Summarize equal-sized frames. Hash-identical frames can be omitted as zeros."""
    failures = [d for d in differences if rgb_exceeds_limit(d)]
    summary = dict(
        frames=frames,
        max_abs=max((d["max_abs"] for d in differences), default=0),
        mean_abs=sum(d["mean_abs"] for d in differences) / frames,
        changed_channels=sum(d["changed_channels"] for d in differences),
        changed_fraction=sum(d["changed_fraction"] for d in differences) / frames,
        max_frame_fraction=max((d["changed_fraction"] for d in differences), default=0),
        mismatches=len(failures),
    )
    if failures and strict:
        raise AssertionError(
            f"{context} RGB exceeds per-frame limits ({RGB_MAX_ABS}, {RGB_MAX_FRACTION:.1%}): "
            f"{summary}, first failure: {failures[0]}"
        )
    return summary


def check_rgb(batch, expected, context, *, strict=True):
    if batch.rgb.shape != expected.shape or len(expected) != len(batch.sample_id):
        raise ValueError(f"{context}: inconsistent RGB batch or sample count")
    differences = [
        rgb_difference(batch.rgb[i], expected[i], name, i) for i, name in enumerate(batch.sample_id)
    ]
    return rgb_summary(differences, len(expected), context, strict=strict)


def check_depth(actual, expected, clipping_m, context):
    """Compare repeated Madrona rasterizations in projected depth and metres."""
    near, far = map(float, clipping_m)
    if not 0 < near < far or actual.shape != expected.shape or actual.ndim != 3:
        raise ValueError(f"{context}: invalid clipping planes or depth shapes")
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    for depth in (a, b):
        if not np.isfinite(depth).all() or (depth <= 0).any():
            raise AssertionError(f"{context}: invalid depth in metres")
    diff = np.abs(a - b)
    # Invert calculateLinearDepth in Madrona's draw_deferred_rgb.hlsl.
    # Allow four float32 spacings at the far end of [0, 1), capped at 1 mm.
    projected = near * far / (far - near) * diff / (a * b)
    spacing = 2.0**-24
    failed = (projected > 4 * spacing) | (diff > 0.001)
    stats = dict(
        changed_pixels=int(np.count_nonzero(diff)),
        total_pixels=int(diff.size),
        max_abs_m=float(diff.max()),
        mean_abs_m=float(diff.mean()),
        max_projected_delta=float(projected.max()),
        failed_pixels=int(failed.sum()),
    )
    print(f"DEPTH {context} {stats}", flush=True)
    if failed.any():
        i, y, x = np.unravel_index(np.argmax(np.where(failed, diff, 0)), diff.shape)
        raise AssertionError(
            f"{context}: depth mismatch env={i} x={x} y={y}, "
            f"actual={a[i, y, x]} m expected={b[i, y, x]} m, {stats}"
        )
    return stats


def sample_states(c, count, seed):
    rng = np.random.default_rng(seed)
    b = np.tile(c.start_base[0, :7], (count, 1))
    t = np.tile(c.start_target[0, :7], (count, 1))
    b[:, :3] = rng.uniform([1.5, -0.6, -2.6], [7, 0.6, -1.5], (count, 3))
    t[:, :3] += rng.uniform([-0.3, -1.4, -0.5], [0.3, 1.4, 0.5], (count, 3))
    for pose in (b, t):
        r = Rotation.from_quat(np.roll(pose[:, 3:], -1, axis=1))
        r = r * Rotation.from_rotvec(rng.uniform(-0.09, 0.09, (count, 3)))
        pose[:, 3:] = np.roll(r.as_quat(), 1, axis=1)
    return [f"s{seed}_{i}" for i in range(count)], b, t


def measure(c, frames, out):
    repeats = max(3, int(np.ceil(frames / c.n)))
    data = sample_states(c, repeats * c.n, 51)
    batches = [tuple(x[i : i + c.n] for x in data) for i in range(0, len(data[0]), c.n)]
    for args in batches[:2]:
        c.capture(*args)
    usage = []

    def monitor(stream):
        for line in stream:
            pid, _, mib = line.partition(",")
            if pid.strip() == str(os.getpid()) and mib.strip().isdigit():
                usage.append(int(mib))

    with subprocess.Popen(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
            "-lms",
            "100",
        ],
        stdout=subprocess.PIPE,
        text=True,
    ) as smi:
        worker = Thread(target=monitor, args=(smi.stdout,))
        worker.start()
        try:
            times = []
            seen = set()
            torch.cuda.synchronize()
            start = perf_counter()
            for args in batches:
                batch = c.capture(*args)
                times.append([batch.metadata[k] for k in ("state_ms", "render_read_ms")])
                seen.update(row["sha256"] for row in batch.metadata["rows"])
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            with TemporaryDirectory(dir=out) as tmp:
                start = perf_counter()
                for i, args in enumerate(batches):
                    saved = c.capture(*args)
                    saved.save(Path(tmp) / str(i))
                with_io = perf_counter() - start
                np.testing.assert_array_equal(np.load(Path(tmp) / str(i) / "rgb.npy"), saved.rgb)
                repeat = check_rgb(saved, batch.rgb, "benchmark repeat")
                with np.load(Path(tmp) / str(i) / "truth.npz") as truth:
                    np.testing.assert_array_equal(truth["sample_id"], saved.sample_id)
                    np.testing.assert_array_equal(
                        truth["target_in_base"], saved.truth["target_in_base"]
                    )
                np.testing.assert_array_equal(saved.sample_id, batch.sample_id)
                np.testing.assert_array_equal(
                    saved.truth["target_in_base"], batch.truth["target_in_base"]
                )
        finally:
            smi.terminate()
            worker.join()
    count = c.n * repeats
    assert len(seen) == count
    return dict(
        frames=count,
        batches=repeats,
        seconds=elapsed,
        fps=count / elapsed,
        fps_save=count / with_io,
        repeat_rgb=repeat,
        state_mean_ms=np.mean(times, 0)[0],
        state_p95_ms=np.percentile(times, 95, axis=0)[0],
        render_read_mean_ms=np.mean(times, 0)[1],
        process_peak_MiB=max(usage, default=None),
        memory_samples=len(usage),
    )


def rotation(pose):
    return Rotation.from_quat(np.roll(pose[:, 3:], -1, axis=1))


def project(batch, point):
    v = batch.truth

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    fwd = unit(v["camera_lookat"] - v["camera_pos"])
    right = unit(np.cross(fwd, v["camera_up"]))
    down = np.cross(fwd, right)
    xyz = np.einsum("bij,bj->bi", np.stack([right, down, fwd], 1), point - v["camera_pos"])
    uv = xyz @ np.array(batch.metadata["K"]).T
    return uv[:, :2] / uv[:, 2:], xyz[:, 2]


def masks(c, batch, entity):
    renderer = c.context if c.backend == "rasterizer" else c.scene.visualizer.batch_renderer
    codes = [idx for idx, key in renderer.seg_idxc_map.items() if idx and key[0] == entity.idx]
    return np.isin(batch.truth["segmentation"], codes)


def pixel_center(mask):
    y, x = np.where(mask)
    assert len(x) > 0
    return np.array([x.mean() + 0.5, y.mean() + 0.5])


def save_image(out, c, name, rgb):
    Image.fromarray(rgb.transpose(1, 2, 0)).save(out / f"{name}_{c.size}.png")


def target_vertices():
    # Static Starlink visual meshes, URDF panel joint and YAML scale.
    import trimesh
    from scipy.spatial import ConvexHull

    folder = Path(__file__).resolve().parents[2] / "assets/urdf/starlink_new/meshes"
    pieces = []
    for path in sorted(folder.glob("*.[sS][tT][lL]")):
        v = trimesh.load_mesh(path).vertices.copy()
        if path.name == "panel_Link.STL":
            v += [3.1501, 0.12613, 0.143]
        pieces.append(v)
    v = np.vstack(pieces) * 0.7
    return v[ConvexHull(v).vertices]


def check_outline(vertices, b, t, K, x, y):
    from scipy.spatial import ConvexHull

    base = rotation(b[None]).inv()
    world = rotation(t[None]).apply(vertices) + t[:3]
    local = base.apply(world - b[:3]) - [0.25, 0.5, 0.4]
    f = np.array([-0.75, 0.05, 0.35])
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1])
    right /= np.linalg.norm(right)
    xyz = local @ np.stack([right, np.cross(f, right), f], axis=1)
    uv = xyz @ np.asarray(K).T
    planes = ConvexHull(uv[:, :2] / uv[:, 2:]).equations
    points = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
    return max(0.0, float((points @ planes.T).max())), xyz[:, 2].min(), xyz[:, 2].max()


def replay_check(c, ids, b, t, seen, reference, *, swap=True, failures=None):
    """Reverse batch order. Keep the original slots for the control run."""
    differences = []
    for i in range(len(ids), 0, -c.n):
        idx = np.arange(i - c.n, i)
        if swap:
            idx = idx[::-1].copy()
        names = tuple(ids[j] for j in idx)
        batch = c.capture(names, b[idx], t[idx])
        rows = batch.metadata["rows"]
        assert batch.sample_id == names and len(rows) == len(names), names
        for slot, name in enumerate(names):
            row = rows[slot]
            assert row["sample_id"] == name and row["env_idx"] == slot, (
                name,
                slot,
                row,
            )
            if seen[name] != row["sha256"]:
                diff = rgb_difference(batch.rgb[slot], reference[idx[slot]], name, slot)
                differences.append(diff)
                if failures is not None and rgb_exceeds_limit(diff):
                    failures[int(idx[slot])] = (diff, batch.rgb[slot].copy())
    # The full validation run defers the assertion until the static control is saved.
    return len(differences), rgb_summary(
        differences, len(ids), "stress replay", strict=failures is None
    )


def diagnose_replay(c, ids, b, t, reference, swapped, same, out):
    """Re-render only failing samples, with the same pose in every environment."""
    details = []
    for i in sorted(swapped.keys() | same.keys()):
        name = ids[i]
        original = i % c.n
        other = c.n - 1 - original
        # Both slots now have identical inputs and no unrelated neighbour.
        args = ([f"{name}_slot{k}" for k in range(c.n)], b[[i] * c.n], t[[i] * c.n])
        diag = c.capture(*args, diagnostics=True)
        plain = c.capture(*args)
        raw = c.capture(*args, effects=False)

        def compare(actual, expected, slot=other):
            return rgb_difference(actual, expected, name, slot)

        row = dict(
            sample_id=name,
            original_slot=original,
            swapped_slot=other,
            original_reproduced=bool(np.array_equal(diag.rgb[original], reference[i])),
            raw_swap=compare(raw.rgb[other], raw.rgb[original]),
            rgb_swap=compare(plain.rgb[other], plain.rgb[original]),
            diagnostics_swap=compare(diag.rgb[other], diag.rgb[original]),
            diagnostics_toggle=[compare(plain.rgb[j], diag.rgb[j], j) for j in range(c.n)],
            segmentation_changed=int(
                np.count_nonzero(
                    diag.truth["segmentation"][original] != diag.truth["segmentation"][other]
                )
            ),
            truth_changed=[
                key
                for key in (
                    "camera_pos",
                    "camera_lookat",
                    "camera_up",
                    "target_in_base",
                    "base_world",
                    "target_world",
                    "marker_world",
                )
                if not np.array_equal(diag.truth[key][original], diag.truth[key][other])
            ],
        )
        for label, failures, slot in (("cross", swapped, other), ("same", same, original)):
            if i not in failures:
                continue
            row[label], observed = failures[i]
            row[label + "_reproduced"] = bool(np.array_equal(plain.rgb[slot], observed))
            diff = np.abs(observed.astype(np.int16) - reference[i])
            amplified = np.minimum(diff * 16, 255).astype(np.uint8)
            strip = np.concatenate((reference[i], observed, amplified), axis=2)
            save_image(out, c, f"{label}_{name}", strip)
        details.append(row)
    summary = dict(
        samples=len(details),
        cross_slot=len(swapped),
        same_slot=len(same),
        reproduced_both=sum(
            r["original_reproduced"] and r.get("cross_reproduced", False) for r in details
        ),
        raw_swap_over_limit=sum(rgb_exceeds_limit(r["raw_swap"]) for r in details),
        rgb_swap_over_limit=sum(rgb_exceeds_limit(r["rgb_swap"]) for r in details),
        diagnostics_changed=sum(
            any(x["changed_channels"] for x in r["diagnostics_toggle"]) for r in details
        ),
        segmentation_changed=sum(r["segmentation_changed"] > 0 for r in details),
        truth_changed=sum(bool(r["truth_changed"]) for r in details),
    )
    (out / "replay.json").write_text(
        json.dumps(dict(summary=summary, samples=details), indent=2, allow_nan=False)
    )
    print("REPLAY_DIAG", summary, flush=True)
    return summary


def stress_check(c, count, out, rank=0):
    vertices = target_vertices()
    ids, b, t = sample_states(c, count, 20261217 + rank)
    # Keep the grasp projection clear of the arm for the geometry audit.
    rng = np.random.default_rng(19 + rank)
    rb = rotation(b)
    g = t[:, :3] + rotation(t).apply([-0.33519137, 0.06895784, 0.22731882])
    rays = rng.uniform([-1, 0.10, 0.32], [-1, 0.36, 0.62], (count, 3))
    b[:, :3] = g - rb.apply([0.25, 0.5, 0.4]) - rb.apply(rays) * rng.uniform(4, 10, (count, 1))
    seen = {}
    reference = np.empty((count, 3, c.size, c.size), dtype=np.uint8)
    errors = []
    marker_count = 0
    start = perf_counter()
    for i in range(0, count, c.n):
        sl = slice(i, i + c.n)
        batch = c.capture(ids[sl], b[sl], t[sl], diagnostics=True)
        reference[sl] = batch.rgb
        truth = batch.truth
        assert batch.sample_id == tuple(ids[sl])
        rot = rotation(b[sl])
        np.testing.assert_allclose(
            truth["camera_pos"], b[sl, :3] + rot.apply([0.25, 0.5, 0.4]), atol=3e-6
        )
        np.testing.assert_allclose(
            truth["camera_lookat"], b[sl, :3] + rot.apply([-0.5, 0.55, 0.75]), atol=3e-6
        )
        np.testing.assert_allclose(truth["marker_world"], g[sl], atol=2e-6)
        np.testing.assert_allclose(
            truth["target_in_base"][:, :3],
            rot.inv().apply(t[sl, :3] - b[sl, :3]),
            atol=6e-6,
        )
        np.testing.assert_allclose(
            rotation(truth["target_in_base"]).as_matrix(),
            (rot.inv() * rotation(t[sl])).as_matrix(),
            atol=1e-6,
        )
        marker = masks(c, batch, c.task.grasp_point_marker)
        marker_count += int(marker.any((1, 2)).sum())
        uv, z = project(batch, g[sl])
        for j, mask in enumerate(masks(c, batch, c.target) | marker):
            y, x = np.where(mask)
            assert x.size, ids[i + j]
            dist = np.hypot(x + 0.5 - uv[j, 0], y + 0.5 - uv[j, 1])
            depth = truth["depth"][j, y, x]
            outside, zmin, zmax = check_outline(
                vertices, b[i + j], t[i + j], batch.metadata["K"], x, y
            )
            in_range = (depth >= zmin - 0.01) & (depth <= zmax + 0.01)
            errors.append(
                [
                    dist.min(),
                    abs(depth[dist.argmin()] - z[j]),
                    len(x),
                    outside,
                    in_range.sum(),
                    (~in_range).sum(),
                ]
            )
            row = batch.metadata["rows"][j]
            assert row["sample_id"] == ids[i + j] and row["env_idx"] == j
            seen[ids[i + j]] = row["sha256"]
        if (i + c.n) % 100 == 0:
            print("STRESS", i + c.n, np.max(errors, 0), flush=True)
    duration = perf_counter() - start
    errors = np.array(errors)
    swapped, same = {}, {}
    args = c, ids, b, t, seen, reference
    hash_differences, replay = replay_check(*args, failures=swapped)
    print("REPLAY_CROSS_SLOT", replay, flush=True)
    same_hashes, same_rgb = replay_check(*args, swap=False, failures=same)
    print("REPLAY_SAME_SLOT", same_rgb, flush=True)
    diagnostics = diagnose_replay(c, ids, b, t, reference, swapped, same, out)
    result = dict(
        states=count,
        unique_rgb=len(set(seen.values())),
        black=0,
        replay_hash_differences=hash_differences,
        replay_mismatches=replay["mismatches"],
        replay_rgb=replay,
        same_slot_hash_differences=same_hashes,
        same_slot_rgb=same_rgb,
        replay_diagnostics=diagnostics,
        markers_visible=marker_count,
        grasp_to_mask_max_px=errors[:, 0].max(),
        nearest_grasp_depth_delta_max_m=errors[:, 1].max(),
        outside_hull_max_px=errors[:, 3].max(),
        depth_pixels_in_range=int(errors[:, 4].sum()),
        depth_pixels_outside=int(errors[:, 5].sum()),
        frames_without_depth=int((errors[:, 4] == 0).sum()),
        min_visible_pixels=int(errors[:, 2].min()),
        first_pass_s=duration,
    )
    print("STRESS_RESULT", result, flush=True)
    assert len(set(seen.values())) == count
    assert errors[:, 3].max() < 0.1
    assert result["frames_without_depth"] == 0 and result["depth_pixels_outside"] == 0
    return result


def validate(c, out, count, rank=0):
    assert c.n == 2 and count % 2 == 0
    b = c.start_base[:, :7].copy()
    t = c.start_target[:, :7].copy()
    ids = ["left", "right"]
    report = {}
    far = c.capture(ids, b, t, diagnostics=True)
    save_image(out, c, "start", far.rgb[0])
    mask = masks(c, far, c.target)[0]
    y, x = np.where(mask)
    report["start_10m"] = dict(
        area=int(mask.sum()),
        bbox_wh=[int(np.ptp(x) + 1), int(np.ptp(y) + 1)] if x.size else [0, 0],
        marker_pixels=int(masks(c, far, c.task.grasp_point_marker)[0].sum()),
    )
    # Opposite lateral displacements with fixed camera and target orientation.
    b[:, 0] = 4.0
    b[:, 1] = 1.4
    b[:, 2] = -2.0
    delta = np.array([0, 1.65, 0], dtype=np.float32)
    t[1, :3] += delta
    b2 = b.copy()
    b2[:, :3] -= delta
    for effects in (False, True):

        def snap(base, target):
            return c.capture(ids, base, target, diagnostics=True, effects=effects)

        a = snap(b, t)
        moved = snap(b, t[::-1])
        again = snap(b, t)
        fixed = snap(b, t)
        carrier = snap(b2, t)
        both = snap(b2, np.column_stack((t[:, :3] - delta, t[:, 3:])))
        comparisons = {}
        depth_comparisons = {}
        for name, sample, order in [
            ("aba", again, [0, 1]),
            ("repeat", fixed, [0, 1]),
            ("swap", moved, [1, 0]),
        ]:
            context = f"{name} effects={effects}"
            comparisons[name] = check_rgb(sample, a.rgb[order], context)
            for k in ("segmentation", "marker_world", "target_in_base"):
                np.testing.assert_array_equal(
                    sample.truth[k], a.truth[k][order], err_msg=f"{context} {k}"
                )
            depth, reference = sample.truth["depth"], a.truth["depth"][order]
            if c.backend == "madrona":
                depth_comparisons[name] = check_depth(
                    depth, reference, a.metadata["clipping_m"], context
                )
            else:
                np.testing.assert_array_equal(depth, reference, err_msg=f"{context} depth")
        np.testing.assert_allclose(
            both.truth["target_in_base"], a.truth["target_in_base"], atol=1e-6
        )
        np.testing.assert_array_equal(masks(c, both, c.target), masks(c, a, c.target))
        np.testing.assert_array_equal(carrier.truth["target_world"], a.truth["target_world"])
        np.testing.assert_array_equal(moved.truth["camera_pos"], a.truth["camera_pos"])

        def shift(x):
            return pixel_center(masks(c, x, c.target)[0]) - pixel_center(masks(c, a, c.target)[0])

        def uv(x):
            return project(x, x.truth["grasp_world"][:, :3])[0][0]

        for sample in (moved, carrier):
            assert shift(sample) @ (uv(sample) - uv(a)) > 0 and np.any(sample.rgb[0] != a.rgb[0])
        report["effects_" + str(effects)] = dict(
            target_shift_px=shift(moved).tolist(),
            base_shift_px=shift(carrier).tolist(),
            projected_shift_px=(uv(moved) - uv(a)).tolist(),
            aba_max=comparisons["aba"]["max_abs"],
            swap_max=comparisons["swap"]["max_abs"],
            repeat_max=comparisons["repeat"]["max_abs"],
            rgb=comparisons,
            depth=depth_comparisons,
            scene_t=c.scene.t,
        )
        if effects:
            for name, sample in [
                ("A", a),
                ("B", moved),
                ("return", again),
                ("base", carrier),
            ]:
                save_image(out, c, name, sample.rgb[0])
    # Oblique close-up makes the original thin marker visible.
    near = b.copy()
    r = Rotation.from_euler("y", -90, degrees=True)
    near[:, 3:] = np.roll(r.as_quat(), 1)
    near[:, :3] = (
        a.truth["grasp_world"][0, :3] - r.apply([0.25, 0.5, 0.4]) - r.apply([-0.7, 0.25, 0.4])
    )
    mt = t.copy()
    mt[1, 1] = 0.09
    mark = c.capture(ids, near, mt, diagnostics=True, effects=False)
    uv, _ = project(mark, mark.truth["marker_world"])
    marker = []
    for i, m in enumerate(masks(c, mark, c.task.grasp_point_marker)):
        center = pixel_center(m)
        red = mark.rgb[i, 0].astype(float) > 1.5 * mark.rgb[i, 1]
        error = float(np.linalg.norm(center - uv[i]))
        marker.append(
            dict(
                area=int(m.sum()),
                red=int((red & m).sum()),
                center=center.tolist(),
                projection=uv[i].tolist(),
                error_px=error,
            )
        )
        save_image(out, c, f"marker{i}", mark.rgb[i])
        print("MARKER", marker[-1])
        assert error < 2 * c.size / 84 and (red & m).any()
    report["marker"] = marker
    if count:
        report["stress"] = stress_check(c, count, out, rank)
    before = c.capture(ids, b, t, diagnostics=True)
    for entity in (c.target, c.base):
        assert not array(entity.get_dofs_velocity()).any()
    assert c.scene.t == 0
    c.scene.step()
    after = c._readback()
    rgb, depth, seg = c._render(diagnostics=True)
    diff = np.abs(rgb.astype(float) - before.rgb)
    contacts = int(array(c.base.get_contacts(c.target)["valid_mask"]).sum())
    drift = {k: float(np.max(abs(after[k] - before.truth[k]))) for k in after}
    report["static_step"] = dict(
        scene_t=c.scene.t,
        rgb_max=diff.max(),
        rgb_mean=diff.mean(),
        seg_diff=int(np.sum(seg != before.truth["segmentation"])),
        depth_max=float(np.max(abs(depth - before.truth["depth"]))),
        drift=drift,
        contacts=contacts,
    )
    print("STATIC", report["static_step"])
    if count:
        (out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    assert not contacts and max(drift.values()) < 1e-5 and diff.mean() < 0.1
    assert not report["static_step"]["seg_diff"] and report["static_step"]["depth_max"] < 1e-4
    if count and report["stress"]["replay_diagnostics"]["samples"]:
        raise AssertionError(f"Replay RGB exceeds limits. See {out / 'replay.json'}")
    return report


@contextmanager
def step_counts():
    from envs.genesis_env import GenesisSim
    from contextlib import ExitStack
    from tasks.RL_task_parallel_stage1 import ParallelStage1BaseEnv

    counters = {}

    def count(cls):
        original = cls.step
        counters[cls.__name__] = 0

        def counted(*a, **kw):
            counters[cls.__name__] += 1
            return original(*a, **kw)

        return patch.object(cls, "step", counted)

    with ExitStack() as stack:
        original_start = GenesisSim.start

        def instrument(sim):
            for cls in (type(sim.scene.sim), type(sim.scene), ParallelStage1BaseEnv):
                stack.enter_context(count(cls))
            original_start(sim)

        stack.enter_context(patch.object(GenesisSim, "start", instrument))
        yield counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--size", type=int, default=84)
    parser.add_argument("--backend", choices=["rasterizer", "madrona"], default="rasterizer")
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stress", type=int, default=0)
    parser.add_argument(
        "--states",
        type=Path,
        help="Capture one external NPZ batch, skipping tests and benchmarks",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/stage1_capture"))
    args = parser.parse_args()
    out = args.out
    if args.states:
        if args.check or args.stress or out.exists():
            parser.error(
                "--states needs a new --out directory and cannot be combined with validation"
            )
        with np.load(args.states, allow_pickle=False) as states:
            c = Collector(args.batch, args.size, args.backend)
            c.capture(states["sample_id"], states["base_world"], states["target_world"]).save(out)
        return
    if args.stress and not args.check:
        parser.error("--stress requires --check")
    if args.check and (args.batch != 2 or args.stress % 2 or args.stress < 0):
        parser.error("--check requires batch 2 and an even, nonnegative stress count")
    out.mkdir(exist_ok=True, parents=True)
    with step_counts() as counters:
        start = perf_counter()
        c = Collector(args.batch, args.size, args.backend)
        built = perf_counter()
        c.capture(*sample_states(c, c.n, 10))
        report = dict(
            batch=c.n,
            size=c.size,
            backend=c.backend,
            device=c.render_device,
            build_s=built - start,
            first_s=perf_counter() - built,
            startup_steps=counters.copy(),
            scene_t=c.scene.t,
        )
        start_steps = counters.copy()
        report["benchmark"] = measure(c, args.frames, out)
        print("MEASURE", report, flush=True)
        if args.check:
            report.update(validate(c, out, args.stress))
        report["steps_after_startup"] = {k: v - start_steps[k] for k, v in counters.items()}
        expected = int(args.check)
        assert list(report["steps_after_startup"].values()) == [expected, expected, 0]
        dest = out / f"{c.backend}_{c.size}_b{c.n}.json"
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("PASS", dest, flush=True)


if __name__ == "__main__":
    main()
