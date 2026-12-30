"""Rest-to-rest local pose codecs. No planner, simulation or training dependencies."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def local_pose(start, world):
    inv = rotation(start[3:]).inv()
    world = np.asarray(world)
    return np.concatenate(
        [
            inv.apply(world[..., :3] - start[:3]),
            (inv * rotation(world[..., 3:])).as_quat(scalar_first=True),
        ],
        axis=-1,
    )


def pose_log(pose):
    return np.concatenate([pose[..., :3], rotation(pose[..., 3:]).as_rotvec()], axis=-1)


def body_rates(phi, d, dd):
    """Right Jacobian and its time derivative, with series at the identity."""
    x = (phi * phi).sum(-1, keepdims=True)
    dot = (phi * d).sum(-1, keepdims=True)
    r = np.sqrt(np.maximum(x, 1e-4))
    a = (1 - np.cos(r)) / r**2
    b = (r - np.sin(r)) / r**3
    da = np.where(x < 1e-4, -1 / 12 + x / 180, (np.sin(r) / r - 2 * a) / r**2) * dot
    db = np.where(x < 1e-4, -1 / 60 + x / 1260, (a - 3 * b) / r**2) * dot
    a = np.where(x < 1e-4, 0.5 - x / 24 + x * x / 720, a)
    b = np.where(x < 1e-4, 1 / 6 - x / 120 + x * x / 5040, b)
    c = np.cross(phi, d)
    dc = np.cross(phi, dd)
    cc = np.cross(phi, c)
    omega = d - a * c + b * cc
    alpha = dd - da * c - a * dc + db * cc + b * (np.cross(d, c) + np.cross(phi, dc))
    return omega, alpha


def progress(knots, speeds):
    """Unit displacement from a piecewise linear speed, held outside its support."""
    integral = make_interp_spline(knots, speeds, k=1).antiderivative()
    area = integral(knots[-1])

    def evaluate(t, order):
        values = integral(np.clip(t, knots[0], knots[-1]), nu=order) / area
        if order:
            values = np.where((t >= knots[0]) & (t < knots[-1]), values, 0.0)
        return values[:, None]

    return evaluate


_LATERAL = progress(
    [0, 2, 13, 16, 20, 22, 23], [0, 0.145, 0.145, 0.075, 0.04, 0.015, 0]
)


def axial(duration, delay, brake):
    if delay < 0 or brake <= 0 or duration < 23:
        raise ValueError("outside long-range A/B template")
    return progress(
        [
            delay,
            delay + 0.58 / 0.12,
            duration - brake - 8.725,
            duration - brake - 3.725,
            duration - brake,
            duration,
        ],
        [0, 0.58, 0.58, 0.08, 0.08, 0],
    )


def turn(t, order):
    u = np.minimum(t[:, None] / 15.0, 1.0)
    if order == 0:
        return u**3 * (10 - 15 * u + 6 * u**2)
    if order == 1:
        return 30 * u**2 * (1 - u) ** 2 / 15
    return 60 * u * (1 - u) * (1 - 2 * u) / 225


def fit_analytic(t, x):
    """Variable projection. Fit two clocks nonlinearly, displacements linearly."""
    lateral = _LATERAL(t, 0)

    def solve(clocks):
        # Eliminate the lateral displacement by imposing the endpoint.
        basis = axial(t[-1], *clocks)(t, 0) - lateral
        rhs = x[:, :3] - lateral * x[-1, :3]
        main = np.linalg.lstsq(basis, rhs, rcond=None)[0][0]
        return np.r_[main, x[-1, :3] - main], (basis * main - rhs).ravel()

    fit = least_squares(
        lambda z: solve(z)[1],
        [1.0, 1.0],
        bounds=([0, 0.1], [4, 2.0]),
        gtol=1e-14,
        xtol=1e-12,
    )
    if not fit.success:
        raise ValueError(fit.message)
    rot = np.linalg.lstsq(turn(t, 0), x[:, 3:], rcond=None)[0]
    return np.r_[solve(fit.x)[0], rot.ravel(), fit.x, np.log(t[-1])]


@dataclass(frozen=True)
class Codec:
    kind: str
    count: int = 16

    def __post_init__(self):
        if self.kind not in ("waypoints", "spline", "brake_spline", "analytic", "b2"):
            raise ValueError(self.kind)
        if self.count < 6:
            raise ValueError("need at least six points")

    @property
    def dim(self):
        if self.kind == "b2":
            return 14
        if self.kind == "analytic":
            return 12
        return 6 * (self.count - (1 if self.kind == "waypoints" else 4)) + 1

    def curve(self, free):
        """A linear map from free rows to a curve on [0,1]."""
        zero = np.zeros_like(free[:1])
        if self.kind == "waypoints":
            return CubicSpline(
                np.linspace(0, 1, self.count),
                np.vstack([zero, free]),
                bc_type="clamped",
            )
        # Two equal initial and three equal final controls fix v0, vT, aT.
        grid = np.linspace(0, 1, self.count - 2)
        if self.kind == "brake_spline":
            grid = 1 - (1 - grid) ** 1.5
        knots = np.r_[np.zeros(3), grid, np.ones(3)]
        return BSpline(knots, np.vstack([zero, zero, free, free[-1], free[-1]]), 3)

    def basis(self, u):
        if self.kind in ("analytic", "b2"):
            raise ValueError("no fixed phase basis for clock-dependent profiles")
        return self.curve(np.eye((self.dim - 1) // 6))(u)

    def fit(self, t, local):
        """t includes exact 0 and T. local is [N,7], F-frame xyz,wxyz."""
        if self.kind == "b2":
            raise ValueError("use encode_b2 with the original expert plan")
        t, local = np.asarray(t, float), np.asarray(local, float)
        if (
            t.ndim != 1
            or len(t) < 2
            or local.shape != (len(t), 7)
            or not np.isfinite(t).all()
            or not np.isfinite(local).all()
            or t[0] != 0
            or np.any(np.diff(t) <= 0)
            or np.max(abs(np.linalg.norm(local[:, 3:], axis=1) - 1)) > 1e-4
        ):
            raise ValueError("invalid time or local poses")
        x = pose_log(local)
        if (
            np.linalg.norm(x[0]) > 1e-5
            or np.max(np.linalg.norm(x[:, 3:], axis=1)) >= np.pi - 1e-4
        ):
            raise ValueError("expected local identity start and small rotations")
        if self.kind == "analytic":
            return fit_analytic(t, x)
        u = t / t[-1]
        if self.kind == "waypoints":
            rows = CubicSpline(u, x, bc_type="clamped")(
                np.linspace(0, 1, self.count)[1:]
            )
        else:
            basis = self.basis(u)
            # Fix final position and rotation, solve for all remaining rows.
            interior = basis[:, :-1]
            rhs = x - basis[:, -1:] * x[-1]
            rows, _, rank, _ = np.linalg.lstsq(interior, rhs, rcond=None)
            if rank < interior.shape[1]:
                raise ValueError("undersampled spline")
            rows = np.vstack([rows, x[-1]])
        return np.r_[rows.ravel(), np.log(t[-1])]

    def decode(self, params, start, timestamp=0.0):
        return Trajectory(self, params, start, timestamp)


class Trajectory:
    """Player-compatible world reference anchored at exposure, with local labels."""

    def __init__(self, codec, params, start, timestamp):
        y = np.array(params, float)
        self.start = np.array(start, float)
        self.timestamp = float(timestamp)
        if (
            y.shape != (codec.dim,)
            or self.start.shape != (7,)
            or not np.isfinite(np.r_[y, self.start, self.timestamp]).all()
            or abs(np.linalg.norm(self.start[3:]) - 1) > 1e-4
        ):
            raise ValueError("invalid parameters or anchor")
        self.r0 = rotation(self.start[3:])
        self.duration = float(np.exp(y[-1]))
        if not 0 < self.duration < np.inf:
            raise ValueError("invalid duration")
        if codec.kind == "b2":
            from .b2 import b2_curve

            evaluate = b2_curve(y, self.duration)
        elif codec.kind == "analytic":
            main = axial(self.duration, *y[9:11])

            def evaluate(t, order):
                return np.hstack(
                    [
                        main(t, order) * y[:3] + _LATERAL(t, order) * y[3:6],
                        turn(t, order) * y[6:9],
                    ]
                )

        else:
            curve = codec.curve(y[:-1].reshape(-1, 6))

            def evaluate(t, order):
                return curve(t / self.duration, nu=order) / self.duration**order

        self._evaluate = evaluate

    def _time(self, t):
        times = np.asarray(t, float)
        if (
            times.ndim > 1
            or not times.size
            or not np.isfinite(times).all()
            or (times < 0).any()
        ):
            raise ValueError("expected finite nonnegative scalar or vector seconds")
        return np.minimum(np.atleast_1d(times), self.duration)

    def _pose(self, x, local):
        p, r = x[:, :3], Rotation.from_rotvec(x[:, 3:])
        if not local:
            p, r = self.start[:3] + self.r0.apply(p), self.r0 * r
        return np.c_[p, r.as_quat(scalar_first=True)]

    def sample_local(self, t):
        pose = self._pose(self._evaluate(self._time(t), 0), True)
        return pose[0] if np.ndim(t) == 0 else pose

    def sample(self, t):
        pose = self._pose(self._evaluate(self._time(t), 0), False)
        return pose[0] if np.ndim(t) == 0 else pose

    def kinematics(self, t):
        t = self._time(t)
        x, d, dd = [self._evaluate(t, i) for i in range(3)]
        d[t >= self.duration] = dd[t >= self.duration] = 0
        w, alpha = body_rates(x[:, 3:], d[:, 3:], dd[:, 3:])
        return dict(
            ref=self._pose(x, False),
            v=self.r0.apply(d[:, :3]),
            a=self.r0.apply(dd[:, :3]),
            omega=w,
            alpha=alpha,
            duration=self.duration,
        )
