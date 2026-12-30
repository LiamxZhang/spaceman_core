"""Rest-to-rest 10 m designs from the 2026-12-16 study. SI units, wxyz."""

import numpy as np
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def profile(t, times, speeds):
    """Exact integral of piecewise-linear speed, returned as distance to go."""
    dt = np.diff(times)
    speed = np.asarray(speeds)
    if np.any(dt <= 0):
        raise ValueError("non-positive phase duration")
    x = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) * 0.5 * dt)]
    index = np.searchsorted(times, t, side="right") - 1
    a = np.r_[np.diff(speed) / dt, 0][index]
    local = t - times[index]
    v = speed[index] + a * local
    remaining = x[-1] - x[index] - speed[index] * local - 0.5 * a * local**2
    return np.column_stack((np.maximum(0, remaining), -v, -a))


def smooth_stop(t, duration, speed):
    """Remaining distance and its derivatives for a cubic velocity brake."""
    u = np.clip(t / duration, 0, 1)
    return speed * np.column_stack(
        (
            duration * (1 - u) ** 3 * (1 + u) / 2,
            -((1 - u) ** 2) * (1 + 2 * u),
            6 * u * (1 - u) / duration,
        )
    )


def reference(kind, t, start, goal, axis):
    if kind not in ("A", "B", "B1", "B2") or t.min() < 0:
        raise ValueError("invalid profile or time")
    delta = start[:3] - goal[:3]
    n = delta / np.linalg.norm(delta) if kind == "A" else axis
    distance = delta @ n
    cruise = (distance - 0.33 - 0.58**2 / 0.24 - (0.58**2 - 0.08**2) / 0.20) / 0.58
    phases = np.cumsum([0.0, 0.58 / 0.12, cruise, 5.0, 3.725, 0.8])
    speeds = [0.0, 0.58, 0.58, 0.08, 0.08, 0.0]
    if kind != "A":
        phases = np.r_[0.0, phases + 1.9]
        speeds.insert(0, 0.0)
    if kind in ("B1", "B2"):
        brake = 0.050 if kind == "B1" else 0.065
        phases[-2] = phases[-3] + (0.33 - brake) / 0.08
        duration = 2 * brake / 0.08
        phases[-1] = phases[-2] + duration
        axial = profile(t, phases, speeds)
        mask = t >= phases[-2]
        axial[mask] = smooth_stop(t[mask] - phases[-2], duration, 0.08)
    else:
        axial = profile(t, phases, speeds)
    pva = axial[:, :, None] * n
    if kind != "A":
        times = np.array([0.0, 2.0, 13.0, 16.0, 20.0, 22.0, 23.0])
        weights = np.array([0.0, 0.145, 0.145, 0.075, 0.04, 0.015, 0.0])
        area = np.dot(np.diff(times), (weights[1:] + weights[:-1]) / 2)
        pva += profile(t, times, weights / area)[:, :, None] * (delta - distance * n)
    pva[:, 0] += goal[:3]
    r0 = rotation(start[3:])
    rv = (r0.inv() * rotation(goal[3:])).as_rotvec()
    u = np.minimum(t[:, None] / 15, 1.0)
    r = r0 * Rotation.from_rotvec(u**3 * (10 - 15 * u + 6 * u**2) * rv)
    w = 30 * u**2 * (1 - u) ** 2 * rv / 15
    alpha = 60 * u * (1 - u) * (1 - 2 * u) * rv / 225
    return dict(
        ref=np.c_[pva[:, 0], r.as_quat(scalar_first=True)],
        v=pva[:, 1],
        a=pva[:, 2],
        omega=w,
        alpha=alpha,
        duration=max(phases[-1], 15 if kind == "A" else 23),
    )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def required_wrench(plan, mass, com):
    """Locked-arm inertia in root axes, kg m², from the design's URDF sum.
    This check is offline only. Forces act at the root link origin.
    """
    inertia = np.array(
        [
            [217.085, -20.124, -22.755],
            [-20.124, 1183.528, -2.080],
            [-22.755, -2.080, 1392.493],
        ]
    )
    r = rotation(plan["ref"][:, 3:])
    w, alpha = plan["omega"], plan["alpha"]
    force = mass * (
        plan["a"] + r.apply(np.cross(alpha, com) + np.cross(w, np.cross(w, com)))
    )
    torque = r.apply(alpha @ inertia.T + np.cross(w, w @ inertia.T)) + np.cross(
        r.apply(com), force
    )
    return np.c_[force, torque]


def corridor(pose, v, omega, goal, axis):
    """Fixed-axis approach metrics, independent of RL reward and hold axes."""
    d = pose[:, :3] - goal[:3]
    s = d @ axis
    lateral = norm(d - s[:, None] * axis)
    closing = -v @ axis
    cross = norm(v + closing[:, None] * axis)
    angle = (rotation(goal[3:]).inv() * rotation(pose[:, 3:])).magnitude()
    k = [0.05, 0.10, 0.33, 1.5, 3.0]
    vcap = np.where(
        s < 0.33,
        np.minimum(0.10, np.sqrt(0.2 * np.maximum(0, s))),
        np.minimum(0.60, np.sqrt(0.01 + 0.30 * np.maximum(0, s - 0.33))),
    )
    margins = dict(
        cone=0.03 + np.maximum(0, s) * np.tan(np.deg2rad(16)) - lateral,
        axial=s,
        closing=vcap - closing,
        retreat=closing,
        lateral=np.interp(s, k, [0.010, 0.020, 0.050, 0.080, 0.150]) - cross,
        attitude=np.interp(s, k, [0.030, *np.deg2rad([2, 5, 10, 20])]) - angle,
        angular=np.interp(s, k, [0.010, 0.015, 0.050, 0.080, 0.120]) - norm(omega),
    )
    return (
        dict(s=s, lateral=lateral, closing=closing, cross_speed=cross, angle=angle),
        margins,
    )
