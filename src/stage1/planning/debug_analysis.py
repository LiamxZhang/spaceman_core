"""Local frozen-pose dynamics and trace checks. No Genesis dependency."""

import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .debug import ARCHIVE, OUT, pairs, make_reference
from .expert import COM, MASS, DT
from .reference import rotation
from .diagnostics import score
from .evaluate import evaluate


def skew(x):
    return np.cross(x, np.eye(3)).T


def local_mode(start, offset, link_rpy, aligned):
    """Continuous small-signal model. World root translation and rotation increments."""
    R = rotation(start[3:]).as_matrix()
    c = skew(R @ COM)
    o = skew(R @ offset)
    inertia = np.array(
        [
            [217.085, -20.124, -22.755],
            [-20.124, 1183.528, -2.080],
            [-22.755, -2.080, 1392.493],
        ]
    )
    J = R @ np.linalg.inv(inertia) @ R.T
    B = np.block([[np.eye(3) / MASS - c @ J @ c, c @ J], [-J @ c, J]])
    _, pitch, yaw = link_rpy
    cp, cy = np.cos([pitch, yaw])
    sp, sy = np.sin([pitch, yaw])
    E = np.array([[cy * cp, -sy, 0], [sy * cp, cy, 0], [-sp, 0, 1]])
    H = np.block(
        [
            [np.eye(3), -o],
            [np.zeros((3, 3)), np.eye(3) if aligned else np.linalg.inv(E)],
        ]
    )
    P = B @ np.diag([6000] * 3 + [4000] * 3) @ H
    D = B @ np.diag([3000] * 3 + [3500] * 3) @ H
    A = np.block([[np.zeros((6, 6)), np.eye(6)], [-P, -D]])
    poles = np.linalg.eigvals(A)
    return poles[np.argmax(poles.real)]


def frozen():
    d = dict(np.load(ARCHIVE / "expert.npz"))
    idx = [x[2] for x in json.loads(str(d["batch"]))]
    starts, nearest = pairs()
    for i in dict.fromkeys([*nearest, *nearest.values()]):
        j = idx.index(i)
        print(
            i,
            "link yaw",
            d["initial"][j, 5],
            "old / aligned",
            *[
                local_mode(d["start"][j], d["offset"][j], d["initial"][j, 3:], a)
                for a in (False, True)
            ]
        )


def first_hit(mask):
    where = np.flatnonzero(mask)
    return int(where[0]) if len(where) else None


def trace_metrics(d, i):
    start = d["start"][i]
    raw = d["raw"][:, i]
    sat = first_hit((abs(raw) >= d["limits"]).any(axis=1))
    end = sat + 1 if sat is not None else len(raw)
    u = raw[:end]
    t = d["time"][1 : end + 1]
    feedback = d["feedback"][:end, i]
    error = d["error"][:end, i]
    link = d["link_start"][i]
    base = np.vstack((start, d["root"][: end - 1, i, :7]))
    r = rotation(base[:, 3:])
    relative = rotation(start[3:]).inv() * rotation(link[3:])
    reconstructed = r * relative
    p = base[:, :3] + r.apply(d["offset"][i])
    angle = (
        reconstructed.inv() * Rotation.from_euler("xyz", feedback[:, 3:])
    ).magnitude()
    euler = d["command"][:end, i, 3:] - feedback[:, 3:]
    old = np.diff(error[:, 3:], prepend=np.zeros((1, 3)), axis=0)
    torque = u[:, 3:]
    pitch = torque[:, 1]
    # Frequency from same-direction zero crossings of smoothed My.
    smooth = np.convolve(pitch, np.ones(21) / 21, mode="same")
    crossing = t[1:][(smooth[:-1] < 0) & (smooth[1:] >= 0)]
    crossing = crossing[crossing > 0.12]
    at = first_hit((abs(torque) > 80).any(axis=1))
    return dict(
        first80_s=t[at] if at is not None else None,
        first80_axis="XYZ"[np.argmax(abs(torque[at]))] if at is not None else "",
        sat_axis=(
            ["Fx", "Fy", "Fz", "Mx", "My", "Mz"][np.argmax(abs(raw[sat]) / d["limits"])]
            if sat is not None
            else ""
        ),
        My_P_Nm=4000 * error[-1, 4],
        My_D_Nm=3500 * old[-1, 1] / DT,
        My_Hz=1 / np.median(np.diff(crossing)) if len(crossing) > 1 else None,
        peak_start_Nm=abs(torque[0]).max(),
        pitch_abs_rad=abs(feedback[:, 4]).max(),
        wrap_count=int((abs(euler) > np.pi).sum()),
        max_delta_rad=abs(old).max(),
        angle_reconstruction_rad=angle.max(),
        position_reconstruction_m=abs(p - feedback[:, :3]).max(),
        init_diff=abs(feedback[0] - d["initial"][i]).max(),
    )


def report(mode):
    src = ARCHIVE / "expert.npz" if mode == "legacy" else OUT / (mode + ".npz")
    d = dict(np.load(src))
    rows = []
    _, nearest = pairs()
    ids = set(nearest) | set(nearest.values())
    for i, case in enumerate(json.loads(str(d["batch"]))):
        kind, _, idx, *_ = case
        if idx not in ids:
            continue
        start, g, a = (d[k][i] for k in ["start", "goal", "axis"])
        t = d["time"]
        plan = make_reference(case, t, start, g, a)
        row, _ = evaluate(d, i, mode, case, plan=plan)
        score(row, d, i)
        if "feedback" in d:
            row.update(trace_metrics(d, i))
        pole = local_mode(
            start, d["offset"][i], d["initial"][i, 3:], mode.startswith("aligned")
        )
        row.update(
            link_yaw=d["initial"][i, 5],
            pole_real=pole.real,
            pole_Hz=pole.imag / (2 * np.pi),
        )
        row["goal_hold_budget_s"] = (
            (36.0 if mode.endswith("slow") else 27.0) - 1.02 - plan["duration"]
        )
        row["analytic"] = (
            row["ref_bad_s"] == 0
            and row["goal_hold_budget_s"] >= 0
            and row["theory_force_N"] <= 250
            and row["theory_torque_Nm"] <= 400
        )
        if mode == "yaw":
            # Only the first 9 s were simulated. Check the entire analytic reference.
            full = make_reference(case, np.arange(9001) * DT, start, g, a)
            from .reference import corridor, required_wrench

            _, m = corridor(full["ref"], full["v"], full["omega"], g, a)
            w = required_wrench(full, MASS, COM)
            row["ref_bad_s"] = (
                DT * np.any(np.stack(list(m.values())) < -1e-6, axis=0).sum()
            )
            row["theory_force_N"] = abs(w[:, :3]).max()
            row["theory_torque_Nm"] = abs(w[:, 3:]).max()
            row["analytic"] = bool(
                row["analytic"]
                and row["ref_bad_s"] == 0
                and row["theory_force_N"] <= 250
                and row["theory_torque_Nm"] <= 400
            )
            for key in [
                "success",
                "engineering",
                "clean",
                "strict_3ms",
                "episode_success",
            ]:
                row[key] = None
        if not row["failure"]:
            actual = d["root"][:, i]
            s = (actual[:, :3] - g[:3]) @ a
            s_ref = (plan["ref"][1:, :3] - g[:3]) @ a
            v = -actual[:, 7:10] @ a
            zone = s_ref <= 0.065
            if zone.any():
                row["inward_tracking_mm"] = 1000 * (s_ref - s)[zone].max()
                row["lag_budget_mm"] = (
                    1000 * (s_ref - s + np.maximum(0, v) ** 2 / 0.2)[zone].max()
                )
                row["stop_deficit_mm"] = (
                    1000 * (np.maximum(0, v) ** 2 / 0.2 - s)[zone].max()
                )
                row["axial_end_mm"] = 1000 * s[-1]
                row["at_T_mm"] = 1000 * s[np.searchsorted(t[1:], plan["duration"])]
                row["axial_min_time_s"] = t[1:][s.argmin()]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (mode + ".csv"), index=False)
    print(mode)
    print(
        df[
            [
                "sample",
                "plan",
                "analytic",
                "success",
                "strict_3ms",
                "angular_first_s",
                "first_sat_s",
                "first_failure_s",
                "first_contact_s",
                "axial_3ms_excess",
                "closing_3ms_excess",
                "hold_steps",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )
    return df


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or ["legacy", "yaw", "slow", "aligned", "aligned_slow"]:
        report(name)
