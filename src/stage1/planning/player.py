"""H1 setpoints independent of trajectory representation and simulator."""

import numpy as np

from .expert import DT, Trajectory
from .reference import rotation


def h1_setpoints(trajectory: Trajectory, link_start, ticks):
    """Map zero-based physical tick(s) to the NEXT world PID link xyz/RPY.

    link_start is the world xyz/wxyz pose measured at trajectory.start.
    Pass a vector of ticks for precomputation. No PID updates or phase resets.
    """
    ticks = np.asarray(ticks)
    if ticks.ndim > 1 or ticks.dtype.kind not in "iu" or (ticks < 0).any():
        raise ValueError("expected nonnegative integer tick(s)")
    t = np.minimum((ticks.astype(float) + 1) * DT, trajectory.duration)
    pose = np.asarray(trajectory.sample(t))
    if pose.shape != ticks.shape + (7,) or not np.isfinite(pose).all():
        raise ValueError("invalid root reference")
    inv = rotation(trajectory.start[3:]).inv()
    offset = inv.apply(np.asarray(link_start[:3]) - trajectory.start[:3])
    relative = inv * rotation(link_start[3:])
    r = rotation(pose[..., 3:])
    return np.concatenate(
        [pose[..., :3] + r.apply(offset), (r * relative).as_euler("xyz")], axis=-1
    )
