"""End-of-replay diagnostics. No changes to the reference, PID or task state."""

import numpy as np

from stage1.planning.expert import DT
from stage1.planning.reference import norm, rotation

# Column order in the archived task readings. All stored values are SI.
SPEEDS = {
    "linear": ("base_linear_speed", "base_stop_speed_threshold"),
    "axial": ("base_axial_speed", "base_stop_axial_speed_threshold"),
    "lateral": ("base_lateral_speed", "base_stop_lateral_speed_threshold"),
    "angular": ("base_angular_speed", "base_stop_angular_speed_threshold"),
}
POSE = {
    "position": ("dock_pos_error", "base_goal_band"),
    "axial": ("dock_axial_position_error", "base_axial_position_band"),
    "lateral": ("dock_lateral_position_error", "base_lateral_position_band"),
    "attitude": ("dock_attitude_error", "base_attitude_band"),
}
FIELDS = tuple(attr for attr, _ in (*SPEEDS.values(), *POSE.values()))


def settings(task):
    return dict(
        periods=int(task.success_hold_steps),
        ticks_per_period=int(task.base_control_decimation),
        total_periods=int(task.max_steps),
        physics_dt_s=DT,
        speed_limits_si={k: float(getattr(task, v)) for k, (_, v) in SPEEDS.items()},
        pose_limits_si={k: float(getattr(task, v)) for k, (_, v) in POSE.items()},
        task_columns=list(FIELDS),
    )


def components(vectors, axis):
    axial = vectors @ axis
    return norm(vectors), np.abs(axial), norm(vectors - axial[:, None] * axis)


def settling(stop, duration_s, root, readings, axis, config):
    """Score the final complete control intervals independently of task success.

    root includes the left boundary pose for drift. The velocity samples, like
    the task's hold counter, are taken at the right ends of the intervals.
    """
    periods = config["periods"]
    stride = config["ticks_per_period"]
    ticks = periods * stride
    if readings.shape != (periods, len(FIELDS)) or root.shape != (ticks + 1, 13):
        raise ValueError("incomplete settling window")
    if not (np.isfinite(root).all() and np.isfinite(readings).all()):
        raise ValueError("nonfinite settling trace")
    axis = np.asarray(axis, dtype=float)
    if not np.isclose(norm(axis), 1.0):
        raise ValueError("invalid task approach axis")
    axis = axis / norm(axis)
    samples = root[stride::stride]
    pose = np.column_stack(
        (
            *components(samples[:, :3] - stop[:3], axis),
            (rotation(stop[3:]).inv() * rotation(samples[:, 3:7])).magnitude(),
        )
    )
    speed = readings[:, :4]
    goal = readings[:, 4:]
    # Compare in the original task dtype, including values exactly at a bound.
    speed_limits = np.array(
        [config["speed_limits_si"][k] for k in SPEEDS], dtype=speed.dtype
    )
    pose_limits = np.array([config["pose_limits_si"][k] for k in POSE])
    quiet = bool((speed <= speed_limits).all())
    at_stop = bool((pose <= pose_limits).all())
    goal_pass = (goal <= pose_limits.astype(goal.dtype)).all(axis=0)
    window_start = (config["total_periods"] - periods) * stride * config["physics_dt_s"]
    full_hold = bool(duration_s <= window_start + 1e-9)
    out = dict(
        speed_pass=quiet,
        reference_hold_complete=full_hold,
        reference_pose_pass=at_stop,
        settled=quiet and at_stop and full_hold,
        goal_pose_pass=bool(goal_pass.all()),
    )

    # Physical angular velocity and the task's quaternion-difference measure
    # have different conventions. Never substitute one for the other.
    physical = np.column_stack(
        (*components(root[1:, 7:10], axis), norm(root[1:, 10:13]))
    )
    out["physics_speed_pass"] = bool((physical <= speed_limits).all())
    for i, key in enumerate(SPEEDS):
        unit = "mrad_s" if key == "angular" else "mm_s"
        out[f"{key}_pass"] = bool((speed[:, i] <= speed_limits[i]).all())
        for prefix, values in (("", speed), ("physics_", physical)):
            out[f"{prefix}final_{key}_{unit}"] = float(values[-1, i]) * 1000
            out[f"{prefix}max_{key}_{unit}"] = float(values[:, i].max()) * 1000

    for i, key in enumerate(POSE):
        unit = "mrad" if key == "attitude" else "mm"
        out[f"goal_{key}_pass"] = bool(goal_pass[i])
        out[f"goal_final_{key}_{unit}"] = float(goal[-1, i]) * 1000
        out[f"goal_max_{key}_{unit}"] = float(goal[:, i].max()) * 1000
        out[f"reference_max_{key}_{unit}"] = float(pose[:, i].max()) * 1000

    displacement = norm(root[1:, :3] - root[0, :3])
    angle = (rotation(root[0, 3:7]).inv() * rotation(root[1:, 3:7])).magnitude()
    out.update(
        drift_mm=float(displacement.max()) * 1000,
        drift_mrad=float(angle.max()) * 1000,
        net_drift_mm=float(displacement[-1]) * 1000,
        net_drift_mrad=float(angle[-1]) * 1000,
    )
    return out
