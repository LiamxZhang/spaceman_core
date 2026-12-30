"""Compact local representation of the frozen analytic-b2-v1 expert.

No goal or axis is needed at inference. The two predicted displacement
vectors can be non-orthogonal. Their sum is always the terminal translation.
"""

import numpy as np

from stage1.planning.expert import LATERAL_TIMES, WEIGHTS, _axial
from stage1.planning.reference import profile, rotation, smooth_stop


def encode_b2(plan):
    inv = rotation(plan.start[3:]).inv()
    delta = plan.goal[:3] - plan.start[:3]
    main = (delta @ plan.axis) * plan.axis
    delay = plan.times[1] if len(plan.times) > 1 and plan.speeds[1] == 0 else 0.0
    return np.r_[
        inv.apply(main),
        inv.apply(delta - main),
        (inv * rotation(plan.goal[3:])).as_rotvec(),
        delay,
        plan.lateral_s,
        plan.rotation_s,
        max(plan.speeds),
        np.log(plan.duration),
    ]


def b2_curve(y, duration):
    """Reconstruct the expert clocks, then scale all clocks to the predicted T."""
    delay, lateral, turn, peak = y[9:13]
    distance = np.linalg.norm(y[:3])
    if (
        min(delay, lateral, turn, peak) < 0
        or (distance > 1e-10 and peak <= 0)
        or (not lateral and np.linalg.norm(y[3:6]) > 1e-10)
        or (not turn and np.linalg.norm(y[6:9]) > 1e-10)
    ):
        raise ValueError("invalid B2 clock")
    times, speeds, brake = _axial(distance, delay, peak)
    nominal = max(times[-1], lateral, turn)
    if not nominal > 0 or not np.isfinite(nominal):
        raise ValueError("empty B2 profile")
    rate = nominal / duration

    def evaluate(t, order):
        clock = np.minimum(t * rate, nominal)
        value = np.zeros((len(t), 6))
        if distance > 1e-10:
            axial = profile(clock, times, speeds)
            if brake:
                mask = clock >= times[-2]
                axial[mask] = smooth_stop(
                    clock[mask] - times[-2], times[-1] - times[-2], speeds[-2]
                )
            value[:, :3] = -axial[:, order, None] * (y[:3] / distance)
        if lateral:
            scale = lateral / LATERAL_TIMES[-1]
            cross = profile(clock, LATERAL_TIMES * scale, WEIGHTS / scale)
            value[:, :3] -= cross[:, order, None] * y[3:6]
        if order == 0:
            value[:, :3] += y[:3] + y[3:6]
        if turn:
            u = np.minimum(clock / turn, 1.0)
            if order == 0:
                fraction = u**3 * (10 - 15 * u + 6 * u**2)
            elif order == 1:
                fraction = 30 * u**2 * (1 - u) ** 2 / turn
            else:
                fraction = 60 * u * (1 - u) * (1 - 2 * u) / turn**2
            value[:, 3:] = fraction[:, None] * y[6:9]
        return value * rate**order

    return evaluate
