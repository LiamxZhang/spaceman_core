"""Stage 2 geometry in metres, radians and xyz + wxyz poses."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def rotation(quat):
    return Rotation.from_quat(np.roll(quat, -1, axis=-1))


def wxyz(rot):
    return np.roll(rot.as_quat(), 1, axis=-1)


def disturbances(count, seed):
    """Seven fixed probes followed by independently seeded synthetic handoffs."""
    axes = np.repeat(np.eye(3), 2, axis=0) * np.tile([[0.06], [-0.06]], (3, 1))
    checks = np.zeros((7, 6))
    checks[1:, :3] = axes
    noise = random_deltas(count, seed)
    return np.vstack([checks, noise])


def perturb(nominal, delta):
    r = rotation(nominal[:, 3:])
    return np.c_[
        nominal[:, :3] + r.apply(delta[:, :3]),
        wxyz(r * Rotation.from_rotvec(delta[:, 3:])),
    ]


def compose(poses, offset):
    r = rotation(poses[:, 3:])
    return np.c_[poses[:, :3] + r.apply(offset[:3]), wxyz(r * rotation(offset[3:]))]


def inverse(offset):
    r = rotation(offset[3:]).inv()
    return np.r_[r.apply(-offset[:3]), wxyz(r)]


def waypoints(tcp, grasp, reference, tool, standoff=0.08):
    """Generate [world, 12, 7] poses and [world, 12, 6] local labels."""
    p0, r0 = tcp[:, :3], rotation(tcp[:, 3:])
    link = rotation(reference[:, 3:])
    goal = link * rotation(tool[3:])
    axis = link.apply(tool[:3] / np.linalg.norm(tool[:3]))
    advance = np.asarray(standoff).reshape(-1, 1) * axis
    pre = grasp[:, :3] - advance
    turn = (r0.inv() * goal).as_rotvec()
    poses, labels = [], []
    for i in range(1, 13):
        s = min(i / 8, 1)
        p = p0 + s * (pre - p0) + max(i - 8, 0) * advance / 4
        poses.append(np.c_[p, wxyz(r0 * Rotation.from_rotvec(s * turn))])
        labels.append(np.c_[r0.inv().apply(p - p0), s * turn])
    return np.stack(poses, axis=1), np.stack(labels, axis=1)


def errors(actual, desired):
    dist = np.linalg.norm(actual[:, :3] - desired[:, :3], axis=1)
    angle = (rotation(actual[:, 3:]).inv() * rotation(desired[:, 3:])).magnitude()
    return dist, angle


DT = 0.003
DECIMATION = 4
HOLD = 100
VMAX = 1.2
AMAX = 3.0


def interpolate(nodes):
    """Time-scale two clamped joint splines. Rows are physics ticks, including t=0."""
    chunks, times = [], [0]
    for segment, minimum in ((nodes[:9], 3.0), (nodes[8:], 1.2)):
        # More time near each stop. Use the extrema of each cubic's derivatives.
        phase = np.arccos(np.linspace(1.0, -1.0, len(segment))) / np.pi
        spline = CubicSpline(phase, segment, bc_type="clamped")
        a, b, c = spline.c[:3]
        root = np.divide(-b, 3 * a, out=np.zeros_like(a), where=a != 0)
        x = np.clip(root, 0.0, np.diff(phase)[:, None])
        vmax = max(abs(spline(phase, 1)).max(), abs((3 * a * x + 2 * b) * x + c).max())
        amax = abs(spline(phase, 2)).max()
        duration = max(minimum, vmax / VMAX, np.sqrt(amax / AMAX))
        ticks = int(np.ceil(duration / (DT * DECIMATION))) * DECIMATION
        chunks.append(spline(np.arange(1, ticks + 1) / ticks))
        times.extend(times[-1] + phase[1:] * ticks)
    return np.vstack((nodes[0], *chunks)), np.array(times) * DT


def random_deltas(count, seed, mean_m=0.06, rot_std=0.0017):
    """Sample arbitrary handoff perturbations without the seven fixed probes."""
    if count < 0 or seed < 0:
        raise ValueError("count and seed must be nonnegative")
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(count, 6))
    delta[:, :3] *= mean_m / np.sqrt(8 / np.pi)
    delta[:, 3:] *= rot_std
    return delta


def decode_waypoints(initial, labels, tool):
    """Decode a single prediction per image, aligning the final approach to the predicted tool."""
    local = np.asarray(labels, dtype=np.float64).reshape(len(initial), 12, 6)
    if not np.isfinite(local).all():
        raise ValueError("nonfinite predicted waypoint")
    start = rotation(initial[:, 3:])
    world = np.stack(
        [
            np.c_[
                initial[:, :3] + start.apply(point[:, :3]),
                wxyz(start * Rotation.from_rotvec(point[:, 3:])),
            ]
            for point in local.transpose(1, 0, 2)
        ],
        axis=1,
    )
    # The endpoint and tool calibration determine the approach direction.
    link = rotation(world[:, -1, 3:]) * rotation(tool[3:]).inv()
    axis = link.apply(tool[:3] / np.linalg.norm(tool[:3]))
    standoff = np.clip(
        ((world[:, -1, :3] - world[:, 7, :3]) * axis).sum(-1), 0.005, 0.08
    )
    world[:, 7:11, :3] = (
        world[:, -1:, :3]
        - (standoff[:, None] * axis)[:, None, :]
        * np.arange(4, 0, -1)[None, :, None]
        / 4
    )
    world[:, 7:11, 3:] = world[:, -1:, 3:]
    return world, standoff
