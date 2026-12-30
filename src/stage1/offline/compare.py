"""Benchmark archived M0–M2 H1 references. Only this adapter uses M0 checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .trajectory import Codec, local_pose, rotation


def archive(folder):
    for group in ("baseline", "random"):
        with np.load(folder / (group + ".npz"), allow_pickle=False) as data:
            batch = json.loads(data["batch"].item())
            t, refs, commands = data["time"], data["refs"], data["command"]
            np.testing.assert_allclose(t, np.arange(9001) * 0.003, atol=1e-10)
            for i, (kind, mode, case, kp, *_) in enumerate(batch):
                if mode != "H1" or kp != 1000:
                    continue
                ref = refs[:, i]
                # Files contain the hold, not T. During the last 32 mm,
                # sqrt(distance) is affine in t. Its zero gives sub-tick T.
                d = np.linalg.norm(ref[:, :3] - ref[-1, :3], axis=1)
                m = (d > 0.0001) & (d < 0.020)
                slope, duration = np.polyfit(np.sqrt(d[m]), t[m], 1)
                np.testing.assert_allclose(slope, -np.sqrt(20.0), rtol=1e-6)
                np.testing.assert_allclose(
                    duration + slope * np.sqrt(d[m]), t[m], atol=1e-8, rtol=0
                )
                # Use the measured anchor, including sub-micron float32 offsets.
                start = data["start"][i].astype(float)
                yield dict(
                    kind=kind,
                    case=case,
                    start=start,
                    goal=data["goal"][i],
                    axis=data["axis"][i],
                    com=data["com"][i],
                    mass=float(data["mass"]),
                    t=t,
                    duration=duration,
                    ref=ref,
                    command=commands[:, i],
                    initial=data["initial"][i],
                )


def braking(path):
    """Optional domain-shift check on archived cubic-velocity B2 stops."""
    with np.load(path, allow_pickle=False) as data:
        t, refs, commands = data["time"], data["refs"], data["command"]
        for i, (kind, mode, case, *_) in enumerate(json.loads(data["batch"].item())):
            if kind == "B2" and mode == "H1":
                yield dict(
                    kind=kind,
                    case=case,
                    start=data["start"][i].astype(float),
                    goal=data["goal"][i],
                    axis=data["axis"][i],
                    com=data["com"][i],
                    mass=float(data["mass"]),
                    t=t,
                    duration=data["duration"][i],
                    ref=refs[:, i],
                    command=commands[:, i],
                    initial=data["initial"][i],
                )


def labels(record):
    t, ref, T = record["t"], record["ref"], record["duration"]
    mask = t < T
    return np.r_[t[mask], T], local_pose(
        record["start"], np.vstack((ref[mask], ref[-1]))
    )


def measure(record, codec, check_player=False, params=None):
    from stage1.planning.reference import corridor, required_wrench

    t, local = labels(record)
    y = codec.fit(t, local) if params is None else params
    tr = codec.decode(y, record["start"])
    pred = tr.kinematics(np.r_[t[:-1], tr.duration] if params is None else t)
    pose = pred["ref"]
    truth = np.vstack([record["ref"][: len(t) - 1], record["ref"][-1]])
    err = np.linalg.norm(pose[:, :3] - truth[:, :3], axis=1)
    angle = (rotation(truth[:, 3:]).inv() * rotation(pose[:, 3:])).magnitude()
    n = record["axis"]
    # Check learned paths to their own exact stop even if T differs.
    checked = pred
    if params is not None:
        grid = record["t"][record["t"] < tr.duration]
        checked = tr.kinematics(np.r_[grid, tr.duration])
    _, margins = corridor(
        checked["ref"], checked["v"], checked["omega"], record["goal"], n
    )
    wrench = required_wrench(checked, record["mass"], record["com"])
    cubic = record["kind"] == "B2"
    brake = t >= t[-1] - (1.625 if cubic else 0.8)
    remaining = truth[brake][0, :3] - truth[-1, :3]
    left = t[-1] - t[brake, None]
    u = left / 1.625
    speed = 0.08 * u**2 * (3 - 2 * u) if cubic else 0.1 * left
    v_ref = -speed * remaining / np.linalg.norm(remaining)
    dv = np.linalg.norm(pred["v"][brake] - v_ref, axis=1)
    dt = 0.003
    ticks = tr.sample(record["t"])
    assert np.all(np.sum(ticks[:-1, 3:] * ticks[1:, 3:], axis=1) > 0)
    result = dict(
        kind=record["kind"],
        case=record["case"],
        codec=codec.kind,
        count=codec.count if codec.kind != "analytic" else 0,
        dim=codec.dim,
        duration=tr.duration,
        duration_error_ms=1000 * abs(tr.duration - t[-1]),
        rmse_mm=np.sqrt(np.mean(err**2)) * 1000,
        max_mm=err.max() * 1000,
        max_mrad=angle.max() * 1000,
        end_mm=err[-1] * 1000,
        end_mrad=angle[-1] * 1000,
        brake_max_mm=err[brake].max() * 1000,
        brake_dv_mm_s=dv.max() * 1000,
        tick_mm=np.linalg.norm(np.diff(ticks[:, :3], axis=0), axis=1).max() * 1000,
        tick_mrad=(rotation(ticks[:-1, 3:]).inv() * rotation(ticks[1:, 3:]))
        .magnitude()
        .max()
        * 1000,
        max_delta_a=np.linalg.norm(np.diff(checked["a"], axis=0), axis=1).max(),
        end_left_acc=np.linalg.norm(tr.kinematics(tr.duration - 1e-8)["a"]),
        force_N=abs(wrench[:, :3]).max(),
        torque_Nm=abs(wrench[:, 3:]).max(),
        violation_s=dt
        * np.any(np.stack(list(margins.values()))[:, :-1] < -1e-6, axis=0).sum(),
        **{key: val.min() for key, val in margins.items()}
    )
    if check_player:
        from stage1.planning.player import h1_setpoints

        initial = record["initial"]
        q = Rotation.from_euler("xyz", initial[3:]).as_quat(scalar_first=True)
        commands = h1_setpoints(tr, np.r_[initial[:3], q], np.arange(len(ticks) - 1))
        diff = commands - record["command"]
        result["h1_m"] = abs(diff[:, :3]).max()
        result["h1_rad"] = abs((diff[:, 3:] + np.pi) % (2 * np.pi) - np.pi).max()
    return result


def evaluate_b(folder, checkpoint, check_player):
    from .train import load_checkpoint
    from .trajectory import pose_log
    import torch

    model, codec = load_checkpoint(checkpoint)
    records = [r for r in archive(folder) if r["kind"] == "B"]
    states = [
        np.r_[
            pose_log(local_pose(r["start"], r["goal"])),
            rotation(r["start"][3:]).inv().apply(r["axis"]),
        ]
        for r in records
    ]
    with torch.no_grad():
        obs = {"privileged_state": torch.tensor(np.stack(states), dtype=torch.float32)}
        predictions = model(obs).numpy()
    return codec, [
        measure(r, codec, check_player, y) for r, y in zip(records, predictions)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("artifacts/stage1_m0_m2"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-player", action="store_true")
    parser.add_argument("--braking", type=Path, help="optional B2 braking.npz")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="score a trained state model on the five B cases",
    )
    args = parser.parse_args()
    if args.checkpoint:
        codec, rows = evaluate_b(args.archive, args.checkpoint, args.check_player)
        codecs = [codec]
        if args.out is None:
            args.out = args.checkpoint.parent / "predictions.csv"
    else:
        codecs = [
            Codec(k, n)
            for k in ("waypoints", "spline", "brake_spline")
            for n in (16, 32)
        ]
        codecs.append(Codec("analytic"))
        rows = [
            measure(r, c, args.check_player)
            for r in archive(args.archive)
            for c in codecs
        ]
        if args.braking:
            rows.extend(
                measure(r, c, args.check_player)
                for r in braking(args.braking)
                for c in codecs
            )
        if args.out is None:
            args.out = Path("artifacts/stage1_offline/fits.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "kind codec count dim | mean RMSE mm | worst mm, mrad, brake mm, brake mm/s, violation s"
    )
    for kind in sorted({r["kind"] for r in rows}):
        for c in codecs:
            group = [
                r
                for r in rows
                if r["kind"] == kind
                and r["codec"] == c.kind
                and r["count"] in (0, c.count)
            ]
            print(
                kind,
                c.kind,
                group[0]["count"],
                c.dim,
                "%.5g" % np.mean([r["rmse_mm"] for r in group]),
                *(
                    "%.5g" % max(r[k] for r in group)
                    for k in (
                        "max_mm",
                        "max_mrad",
                        "brake_max_mm",
                        "brake_dv_mm_s",
                        "violation_s",
                    )
                )
            )


if __name__ == "__main__":
    main()
