"""Genesis-only wrist video of rejected Stage 2 paths, with a static tilt comparison."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage1.vision.runtime import worker, write_json
from stage2.expert import (
    DECIMATION,
    DT,
    HOLD,
    compose,
    errors,
    interpolate,
    rotation,
    wxyz,
)
from stage2.supervised_compare import load_cases

# 2F-Body_Link yaw axis in the merged URDF. The TCP offset also has a lateral
# component, so normalizing that vector would measure a different direction.
FORWARD = np.array([0.0, -1.0, 0.0])
DOWN = np.array([0.0, 0.0, -1.0])


def tilt_deg(link_quat):
    axis = rotation(link_quat).apply(FORWARD)
    return np.degrees(np.arctan2(np.linalg.norm(axis[:, :2], axis=1), -axis[:, 2]))


def vertical_variant(world, tool):
    """Rotate the gripper onto world -Z by the shortest swing. Keep all XYZ fixed."""
    result = world.astype(float, copy=True)
    link = rotation(world[:, -1, 3:]) * rotation(tool[3:]).inv()
    axis = link.apply(FORWARD)
    cross = np.cross(axis, DOWN)
    norm = np.linalg.norm(cross, axis=1)
    direction = cross / np.maximum(norm[:, None], 1e-12)
    direction[norm < 1e-12] = [1, 0, 0]
    swing = direction * np.arctan2(norm, axis @ DOWN)[:, None]
    # The B decoder already shares a single orientation for points 8-12.
    for i in range(12):
        correction = Rotation.from_rotvec(swing * min((i + 1) / 8, 1))
        result[:, i, 3:] = wxyz(correction * rotation(world[:, i, 3:]))
    return result


def rejected(data, loop):
    cases = load_cases(data, loop)
    indices = [i for i, r in enumerate(cases["previous"]) if not r["valid"]]
    if not indices:
        raise ValueError("No planning rejections in this closed-loop evaluation")
    ids = cases["sample_id"][indices].tolist()
    if any(Path(key).name != key or not key for key in ids):
        raise ValueError("expected plain sample IDs")
    cached = {}
    for path in sorted(loop.glob("rank_*/predictions_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            for i, key in enumerate(z["sample_id"].tolist()):
                if key in ids:
                    cached[key] = z["joints"][i]
    nodes = np.stack([cached[key] for key in ids])
    if nodes.shape != (len(ids), 13, 6) or not np.isfinite(nodes).all():
        raise ValueError("invalid saved joint waypoints")
    return (
        ids,
        nodes,
        {k: cases[k][indices] for k in ("world", "delta", "grasp", "initial_tcp")},
        [cases["previous"][i] for i in indices],
    )


def references(nodes, lo, hi):
    # Reconstruct before the planner's rejection-to-hold substitution, including
    # jump rejects for which the archived times describe the parked arm.
    plans = [interpolate(row) for row in nodes]
    length = max(len(cmd) for cmd, _ in plans)
    commands = np.stack(
        [
            np.pad(cmd, ((0, length - len(cmd)), (0, 0)), mode="edge")
            for cmd, _ in plans
        ],
        axis=1,
    )
    return dict(
        commands=commands,
        times=np.stack([ts for _, ts in plans]),
        bounded=((commands >= lo) & (commands <= hi)).all(axis=(0, 2)),
        jump=np.abs(np.diff(nodes, axis=1)).max(axis=(1, 2)),
        end=np.array([len(cmd) - 1 for cmd, _ in plans]),
    )


def contact_pairs(task, index):
    from stage2.scene import host

    contacts = task.satellite_manipulator.robot.get_contacts(
        with_entity=task.target_object.robot
    )
    links = task.gsim.scene.rigid_solver.links
    valid = contacts["valid_mask"][index]
    pairs = zip(*(host(contacts[key][index][valid]) for key in ("link_a", "link_b")))
    return sorted({f"{links[int(a)].name} / {links[int(b)].name}" for a, b in pairs})


def measure(task, tool):
    from stage2.scene import host, pose

    link = pose(task._get_reference_yaw_link_pose())
    tcp = compose(link, tool)
    goal, quat = task._get_target_grasp_pose()
    target = pose(task._compute_desired_reference_pose(goal, quat))
    delta = (tcp[:, :3] - host(goal)) * 1000
    return dict(
        tilt_deg=tilt_deg(link[:, 3:]),
        attitude_error_deg=np.degrees(errors(link, target)[1]),
        distance_mm=np.linalg.norm(delta, axis=1),
        down_mm=delta @ DOWN,
        lateral_mm=np.linalg.norm(delta[:, :2], axis=1),
    )


def measurements_at(values, i):
    return {k: float(v[i]) for k, v in values.items()}


def inspect_static(task, truth, path, ik_ok):
    """Inspect sampled contacts only. No command is sent to the controller."""
    import torch
    from stage2.planning import _static_contact
    from stage2.scene import host

    m = task.satellite_manipulator
    q0 = m.robot.get_qpos().contiguous().clone()
    checked = ik_ok & path["bounded"]
    arms = torch.as_tensor(path["commands"], device=q0.device, dtype=q0.dtype)
    if not checked.all():
        mask = torch.as_tensor(checked, device=q0.device)
        arms = torch.where(mask[:, None], arms, q0[:, m.motors_qs])
    rows = [
        dict(
            ik_ok=bool(ik_ok[i]),
            bounded=bool(path["bounded"][i]),
            max_jump_rad=float(path["jump"][i]),
            jump_rejected=bool(path["jump"][i] > 0.5),
            checked=bool(ok),
            first_hit=None,
            endpoint_hit=None,
        )
        for i, ok in enumerate(checked)
    ]
    seen = np.zeros(len(rows), bool)
    try:
        for tick in range(0, len(arms), DECIMATION):
            hit = host(_static_contact(task, arms[tick])) & checked
            first = np.flatnonzero(hit & ~seen & (tick <= path["end"]))
            if len(first):
                values = measure(task, truth["tool"])
                for i in first:
                    rows[i]["first_hit"] = dict(
                        time_s=tick * DT,
                        phase=(
                            "approach" if tick * DT < path["times"][i, 8] else "insert"
                        ),
                        pairs=contact_pairs(task, i),
                        **measurements_at(values, i),
                    )
            seen |= hit
            for i in np.flatnonzero(checked & (tick == path["end"])):
                rows[i]["endpoint_hit"] = bool(hit[i])
    finally:
        m.robot.set_qpos(q0, zero_velocity=True)
        m.update_state()
    return rows


def annotate(image, name, seconds, values, status):
    from PIL import Image, ImageDraw, ImageFont

    picture = Image.fromarray(image)
    width = max(512, picture.width)
    if picture.width != width:
        picture = picture.resize((width, width))
    canvas = Image.new("RGB", (width, width + 112), "#0e1929")
    canvas.paste(picture, (0, 40))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    accent = "#ff9768" if status in ("FIRST CONTACT", "HOLD") else "#79e2d4"
    draw.text((12, 9), f"B  /  {name}    {seconds:5.3f} s", font=font, fill="white")
    draw.text((width - 154, 9), status, font=font, fill=accent)
    draw.text(
        (12, width + 48),
        f"Tilt to down  {values['tilt_deg']:.3f} deg    Target dR  {values['attitude_error_deg']:.3f} deg",
        font=font,
        fill=accent,
    )
    draw.text(
        (12, width + 79),
        f"TCP  {values['distance_mm']:.2f} mm    XY  {values['lateral_mm']:.2f}    Down  {values['down_mm']:+.2f}",
        font=font,
        fill="white",
    )
    return np.asarray(canvas)


class Recorder:
    def __init__(self, task, truth, paths, rows, writers, out, fps):
        self.task, self.tool, self.paths = task, truth["tool"], paths
        self.rows, self.writers, self.out, self.fps = rows, writers, out, fps
        self.frames = [0] * len(rows)
        self.next_frame = 0

    def __call__(self, tick, new):
        from PIL import Image
        from stage2.scene import host

        regular = tick * DT * self.fps + 1e-8 >= self.next_frame
        if regular:
            self.next_frame += 1
        last = self.paths["end"] + HOLD
        first = host(new) if new is not None else np.zeros(len(self.rows), bool)
        indices = np.flatnonzero((tick <= last) & (regular | first | (tick == last)))
        if not len(indices):
            return
        values = measure(self.task, self.tool)
        for i in indices:
            if first[i]:
                self.rows[i]["first_contact"] = dict(
                    time_s=tick * DT,
                    video_frame=self.frames[i],
                    pairs=contact_pairs(self.task, i),
                    **measurements_at(values, i),
                )
        sensor = self.task.satellite_manipulator.rl_wrist_camera
        sensor.prepare_batch_render(force_render=True)
        rgb = host(sensor.render_prepared_batch(force_render=True)).transpose(
            0, 2, 3, 1
        )
        if rgb.dtype != np.uint8 or rgb.shape[-1] != 3:
            raise ValueError("expected batched uint8 wrist RGB")
        if not tick and not rgb.any(axis=(1, 2, 3)).all():
            raise RuntimeError("black initial wrist frame")
        for i in indices:
            row = self.rows[i]
            name = row["sample_id"]
            if first[i]:
                status = "FIRST CONTACT"
            elif row["first_contact"]:
                status = "HOLD"
            elif tick * DT < self.paths["times"][i, 8]:
                status = "APPROACH"
            else:
                status = "INSERT" if tick < self.paths["end"][i] else "SETTLE"
            info = measurements_at(values, i)
            frame = annotate(rgb[i], name, tick * DT, info, status)
            if first[i]:
                Image.fromarray(frame).save(self.out / f"{name}_contact.png")
            if tick == last[i]:
                row["final"] = info
                Image.fromarray(frame).save(self.out / f"{name}_final.png")
            # Freeze the first contact so the single physics tick remains visible.
            for _ in range(self.fps if first[i] else 1):
                self.writers[i].append_data(frame)
                self.frames[i] += 1


def record(w, args):
    import imageio.v2 as imageio
    from stage2.scene import HandoffScene, host
    from stage2.supervised_data import read_header
    from stage2.execution import execute
    from stage2.planning import _inverse_path

    ids, nodes, cases, old = rejected(args.data, args.loop)
    header = read_header(args.data)
    size = args.size or header["size"]
    print(f"Genesis diagnostic replay: {ids}", flush=True)
    scene = HandoffScene(w, len(ids), size, "madrona")
    task = scene.task
    m = task.satellite_manipulator
    _, truth = scene.capture(cases["delta"], render=False)
    for key, field in (("tcp", "initial_tcp"), ("grasp", "grasp")):
        np.testing.assert_allclose(truth[key], cases[field], atol=1e-5, rtol=0)
    np.testing.assert_allclose(
        truth["qpos"][:, m.motors_qs], nodes[:, 0], atol=1e-5, rtol=0
    )
    lo, hi = [host(t).reshape(-1, 6) for t in m.robot.get_dofs_limit(m.motors_dof)]
    b = references(nodes, lo, hi)
    b["tcp_world"] = cases["world"]
    ik_ok = np.array([r["ik_ok"] for r in old])
    if not (ik_ok & b["bounded"]).all():
        invalid = [
            key for i, key in enumerate(ids) if not (ik_ok[i] and b["bounded"][i])
        ]
        raise ValueError(f"cannot replay invalid IK or joint limits for {invalid}")
    start = task.gsim.scene.t
    original = inspect_static(task, truth, b, ik_ok)
    adjusted = vertical_variant(cases["world"], truth["tool"])
    corrected, _, ik, _, _ = _inverse_path(task, truth, adjusted)
    vertical = inspect_static(task, truth, references(corrected, lo, hi), ik.all(1))
    if task.gsim.scene.t != start:
        raise RuntimeError("static inspection advanced time")
    desired = tilt_deg(truth["reference"][:, 3:])
    predicted = tilt_deg(
        wxyz(rotation(cases["world"][:, -1, 3:]) * rotation(truth["tool"][3:]).inv())
    )
    rows = [
        dict(
            sample_id=key,
            video=key + ".mp4",
            original_collision=old[i]["collision"],
            reference_tilt_deg=float(desired[i]),
            predicted_tilt_deg=float(predicted[i]),
            B=original[i],
            vertical=vertical[i],
            first_contact=None,
        )
        for i, key in enumerate(ids)
    ]
    write_json(w.out / "static.json", rows)
    print(
        "Static diagnostics saved. Recording original B paths with first-contact hold.",
        flush=True,
    )
    _, truth = scene.capture(cases["delta"], render=False)
    with ExitStack() as stack:
        writers = [
            stack.enter_context(
                imageio.get_writer(
                    w.out / row["video"],
                    format="FFMPEG",
                    fps=args.fps,
                    codec="libx264",
                    quality=8,
                    macro_block_size=2,
                    output_params=["-threads", "1", "-movflags", "+faststart"],
                )
            )
            for row in rows
        ]
        recorder = Recorder(task, truth, b, rows, writers, w.out, args.fps)
        execute(task, truth, b, on_step=recorder)
    for row, count in zip(rows, recorder.frames):
        if not count or not (w.out / row["video"]).stat().st_size:
            raise RuntimeError(f"empty video for {row['sample_id']}")
        row["frames"] = count
    write_json(
        w.out / "summary.json", dict(mode="simulation_only", fps=args.fps, samples=rows)
    )
    for row in rows:
        print(row["sample_id"], "first_contact", row["first_contact"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--loop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.fps <= 60 or (
        args.size is not None and (args.size < 36 or args.size % 2)
    ):
        parser.error("expected fps 1-60 and even resolution >=36")
    with worker(args.out) as w:
        if w.world != 1:
            parser.error("use GPUS=1 for wrist recording")
        import torch

        with torch.no_grad():
            record(w, args)


if __name__ == "__main__":
    main()
