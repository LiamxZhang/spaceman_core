"""Stage 1, fixed-arm Starlink/Franka. SI units, active rotations, wxyz."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .reference import corridor, norm, profile, required_wrench, rotation, smooth_stop

VERSION = "analytic-b2-v1"
DT = 0.003
MASS = 516.71272588
COM = np.array([0.98284452, 0.07829165, 0.10240279])
LATERAL_TIMES = np.array([0.0, 2.0, 13.0, 16.0, 20.0, 22.0, 23.0])
WEIGHTS = np.array([0.0, 0.145, 0.145, 0.075, 0.040, 0.015, 0.0]) / 2.3625


@dataclass(frozen=True)
class Constraints:
    axis: tuple = (1.0, 0.0, 0.0)
    budget_s: float = 27.0
    hold_s: float = 1.02
    force_N: float = 250.0
    torque_Nm: float = 400.0


class Trajectory(Protocol):
    """Player input. Relative time in seconds, world root pose(s)."""

    start: np.ndarray
    timestamp: float
    duration: float

    def sample(self, t) -> np.ndarray: ...


@dataclass
class PlanResult:
    feasible: bool
    reason: str
    trajectory: "AnalyticTrajectory | None"
    metadata: dict


def _axial(distance, delay, cap):
    """Trapezoidal or triangular main leg, low-speed coast, cubic stop."""
    if distance < 1e-12:
        return np.array([0.0]), np.array([0.0]), 0.0
    # Scale the final brake distance quadratically for very short hops.
    k = 0.065 / 0.08**2
    vf = min(0.08, np.sqrt(distance / (1 / 0.24 + k)))
    brake = k * vf**2
    approach = min(0.33, max(brake, distance - vf**2 / 0.24))
    peak = min(
        cap, np.sqrt((distance - approach + vf**2 / 0.20) / (1 / 0.24 + 1 / 0.20))
    )
    peak = max(peak, vf)
    coast = (distance - approach - peak**2 / 0.24 - (peak**2 - vf**2) / 0.20) / peak
    times, speeds = [0.0], [0.0]
    for dt, v in [
        (delay, 0.0),
        (peak / 0.12, peak),
        (coast, peak),
        ((peak - vf) / 0.10, vf),
        ((approach - brake) / vf, vf),
        (2 * brake / vf, 0.0),
    ]:
        if dt > 1e-12:
            times.append(times[-1] + dt)
            speeds.append(v)
    return np.array(times), np.array(speeds), brake


class AnalyticTrajectory:
    def __init__(self, start, goal, axis, timestamp, axial, lateral_s, rotation_s):
        self.start, self.goal, self.axis = start, goal, axis
        self.timestamp = timestamp
        self.times, self.speeds, self.brake = axial
        self.lateral_s, self.rotation_s = lateral_s, rotation_s
        self.duration = float(max(self.times[-1], lateral_s, rotation_s))
        self._r0 = rotation(start[3:])
        self._rv = (self._r0.inv() * rotation(goal[3:])).as_rotvec()
        delta = start[:3] - goal[:3]
        self._y = delta - (delta @ axis) * axis

    def kinematics(self, t):
        """Time-major arrays. World linear and body angular derivatives."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if t.ndim != 1 or not np.isfinite(t).all() or (t < 0).any():
            raise ValueError("expected finite nonnegative scalar or 1D time")
        t = np.minimum(t, self.duration)
        axial = profile(t, self.times, self.speeds)
        if self.brake:
            b = self.times[-2]
            stop = t >= b
            axial[stop] = smooth_stop(t[stop] - b, self.times[-1] - b, self.speeds[-2])
        pva = axial[:, :, None] * self.axis
        if self.lateral_s:
            scale = self.lateral_s / LATERAL_TIMES[-1]
            cross = profile(t, LATERAL_TIMES * scale, WEIGHTS / scale)
            pva += cross[:, :, None] * self._y
        pva[:, 0] += self.goal[:3]
        duration = self.rotation_s or 1.0
        u = np.minimum(t[:, None] / duration, 1.0)
        r = self._r0 * Rotation.from_rotvec(u**3 * (10 - 15 * u + 6 * u**2) * self._rv)
        return dict(
            ref=np.c_[pva[:, 0], r.as_quat(scalar_first=True)],
            v=pva[:, 1],
            a=pva[:, 2],
            omega=30 * u**2 * (1 - u) ** 2 * self._rv / duration,
            alpha=60 * u * (1 - u) * (1 - 2 * u) * self._rv / duration**2,
            duration=self.duration,
        )

    def sample(self, t):
        poses = self.kinematics(t)["ref"]
        return poses[0] if np.ndim(t) == 0 else poses

    def sample_local(self, t):
        p = self.kinematics(t)["ref"]
        inv = self._r0.inv()
        q = (inv * rotation(p[:, 3:])).as_quat(scalar_first=True)
        local = np.c_[inv.apply(p[:, :3] - self.start[:3]), q]
        return local[0] if np.ndim(t) == 0 else local

    def parameters(self):
        return dict(
            axial_times_s=self.times.tolist(),
            axial_speeds_mps=self.speeds.tolist(),
            brake_m=float(self.brake),
            lateral_s=float(self.lateral_s),
            rotation_s=float(self.rotation_s),
            duration_s=self.duration,
        )


def _candidates(start, goal, axis, timestamp, s, y, theta, limits, available):
    # Time scaling respects both speed and acceleration at the initial aperture.
    lateral = 23 * max(
        y * WEIGHTS.max() / min(0.148, 0.99 * limits["lateral"]),
        np.sqrt(y * WEIGHTS.max() / (2 * 0.08)),
    )
    angle = max(
        1.875 * theta / min(0.04, 0.95 * limits["angular"]),
        np.sqrt(10 / np.sqrt(3) * theta / 0.010),
    )
    latest = max(0.0, available - _axial(s, 0.0, 0.58)[0][-1] - DT)
    lead = min(1.9, max(lateral, angle) * 1.9 / 22, latest)
    # Fixed preference order. Final fallback completes both motions outside.
    for delay, cap in dict.fromkeys(
        [
            (lead, 0.58),
            (0.0, 0.58),
            (2.0, 0.58),
            (3.5, 0.58),
            (lead, 0.48),
            (max(lateral, angle), 0.58),
        ]
    ):
        yield AnalyticTrajectory(
            start, goal, axis, timestamp, _axial(s, delay, cap), lateral, angle
        )


def _check(traj, c):
    slack = c.budget_s - c.hold_s - traj.duration
    margins = {"time_s": float(slack)}
    if slack < -1e-10:
        return "time_budget", margins
    # Include exact switches, their left limits, brake peak and the held endpoint.
    knots = np.r_[traj.times, LATERAL_TIMES * (traj.lateral_s / 23), traj.rotation_s]
    if traj.brake:
        knots = np.r_[knots, traj.times[-2:].mean()]
    t = np.r_[
        np.arange(0.0, traj.duration, DT),
        knots,
        np.maximum(0.0, knots - 1e-9),
        traj.duration,
        traj.duration + c.hold_s,
    ]
    p = traj.kinematics(t)
    _, envelope = corridor(p["ref"], p["v"], p["omega"], traj.goal, traj.axis)
    margins.update({key: float(x.min()) for key, x in envelope.items()})
    demand = required_wrench(p, MASS, COM)
    margins.update(
        force_N=float(c.force_N - abs(demand[:, :3]).max()),
        torque_Nm=float(c.torque_Nm - abs(demand[:, 3:]).max()),
    )
    for key, value in margins.items():
        if not np.isfinite(value):
            return "nonfinite", margins
        if value < -1e-6:
            return key, margins
    return "", margins


class ExpertPlanner:
    """Deterministic single-state planner. No simulator, target or PID mutation."""

    def plan(
        self,
        start,
        goal,
        constraints=Constraints(),
        *,
        timestamp=0.0,
        initial_twist=(0.0,) * 6,
        target_twist=(0.0,) * 6
    ):
        c = constraints
        meta = dict(version=VERSION, dt_s=DT, geometry_verified=False, attempts=[])

        def reject(reason):
            return PlanResult(False, reason, None, meta)

        try:
            start, goal, axis = [
                np.array(x, dtype=float) for x in (start, goal, c.axis)
            ]
            twists = np.asarray([initial_twist, target_twist], dtype=float)
            values = np.array([c.budget_s, c.hold_s, c.force_N, c.torque_Nm, timestamp])
        except (TypeError, ValueError, AttributeError):
            return reject("invalid_input")
        if (
            values.shape != (5,)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
        ):
            return reject("invalid_input")
        if (
            c.budget_s <= 0
            or c.hold_s < 1.02
            or not 0 < c.force_N <= 250
            or not 0 < c.torque_Nm <= 400
        ):
            return reject("invalid_constraints")
        if twists.shape != (2, 6) or not np.isfinite(twists).all():
            return reject("invalid_twist")
        if twists.any():
            return reject(
                "nonzero_initial_twist" if twists[0].any() else "moving_target"
            )
        for p in (start, goal):
            if (
                p.shape != (7,)
                or not np.isfinite(p).all()
                or abs(norm(p[3:]) - 1) > 1e-4
            ):
                return reject("invalid_pose")
            p[3:] /= norm(p[3:])
        if (
            axis.shape != (3,)
            or not np.isfinite(axis).all()
            or abs(norm(axis) - 1) > 1e-4
        ):
            return reject("invalid_axis")
        axis /= norm(axis)
        zero = np.zeros((1, 3))
        state, margins = corridor(start[None], zero, zero, goal, axis)
        for key in ("axial", "cone", "attitude"):
            if margins[key][0] < -1e-10:
                return reject("initial_" + key)
        if norm(start[:3] - goal[:3]) > 12.0:
            return reject("initial_range")
        s = max(0.0, state["s"][0])
        failure = "time_budget"
        for traj in _candidates(
            start,
            goal,
            axis,
            float(timestamp),
            s,
            state["lateral"][0],
            state["angle"][0],
            {k: v[0] for k, v in margins.items()},
            c.budget_s - c.hold_s,
        ):
            reason, margin = _check(traj, c)
            meta["attempts"].append(reason or "ok")
            if not reason:
                meta.update(parameters=traj.parameters(), margins=margin)
                return PlanResult(True, "", traj, meta)
            if failure == "time_budget":
                failure = reason
                meta["margins"] = margin
        return reject(failure)
