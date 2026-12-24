"""Separate reference prediction, physical tracking, task and corridor metrics."""

import numpy as np

from stage1.planning.expert import COM, DT, MASS
from stage1.planning.reference import corridor, norm, required_wrench, rotation
from .generate import B2

TICKS = np.arange(1, 9001) * DT


def errors(actual, reference):
    p = 1000 * norm(actual[:, :3] - reference[:, :3])
    a = 1000 * (rotation(actual[:, 3:]).inv() * rotation(reference[:, 3:])).magnitude()
    return dict(
        rmse_mm=float(np.sqrt(np.mean(p**2))),
        max_mm=float(p.max()),
        rmse_mrad=float(np.sqrt(np.mean(a**2))),
        max_mrad=float(a.max()),
        final_mm=float(p[-1]),
        final_mrad=float(a[-1]),
    )


def safety(root, v, omega, goal, axis):
    _, margins = corridor(root, v, omega, goal, axis)
    bad = np.stack([m < -1e-6 for m in margins.values()]).any(0)
    return dict(
        strict_corridor=not bad.any(),
        violation_s=float(bad.sum() * DT),
        **{k + "_min": float(m.min()) for k, m in margins.items()},
    )


def prediction(tr, expert_y, goal, axis):
    expert = B2.decode(expert_y, tr.start)
    ref = tr.kinematics(TICKS)
    demand = required_wrench(ref, MASS, COM)
    if not np.isfinite(demand).all():
        raise ValueError("nonfinite predicted wrench")
    planned = safety(ref["ref"], ref["v"], ref["omega"], goal, axis)
    planned.update(
        force_N=float(abs(demand[:, :3]).max()),
        torque_Nm=float(abs(demand[:, 3:]).max()),
        time_margin_s=27.0 - 1.02 - tr.duration,
    )
    score = errors(ref["ref"], expert.sample(TICKS))
    stop = tr.sample([tr.duration])
    end = errors(stop, goal[None])
    # Resolve along the expert corridor axis, not the task's initial sight line.
    delta = (stop[0, :3] - goal[:3]) * 1000
    axial = float(delta @ axis)
    lateral = float(np.linalg.norm(delta - axial * axis))
    score.update(
        duration_s=tr.duration,
        duration_error_ms=1000 * abs(tr.duration - expert.duration),
        stop_mm=end["final_mm"],
        stop_mrad=end["final_mrad"],
        stop_axial_mm=abs(axial),
        stop_lateral_mm=lateral,
        stop_pose_band=bool(
            end["final_mm"] <= 50
            and abs(axial) <= 40
            and lateral <= 30
            and end["final_mrad"] <= 30
        ),
    )
    return dict(prediction=score, planned=planned)


def execution(tr, trace, goal, axis):
    root, status, contact, wrench, saturation = trace
    success, failure, holds = status.T
    hit = np.flatnonzero(success)
    failed = np.flatnonzero(failure)
    task = dict(
        success=bool(len(hit) and (not len(failed) or hit[0] < failed[0])),
        final_success=bool(success[-1] and not len(failed)),
        failure=bool(len(failed)),
        hold_steps=int(holds[-1]),
        first_success_s=float((hit[0] + 1) * 0.03) if len(hit) else None,
    )
    actual = root[:, :7]
    task.update(errors(actual[-1:], goal[None]))
    measured = safety(actual, root[:, 7:10], root[:, 10:13], goal, axis)
    measured.update(
        contact_ticks=int(contact.sum()),
        saturation_ticks=int(saturation.sum()),
        force_N=float(abs(wrench[:, :3]).max()),
        torque_Nm=float(abs(wrench[:, 3:]).max()),
    )
    return dict(task=task, tracking=errors(actual, tr.sample(TICKS)), measured=measured)


def summarize(rows):
    valid = [r for r in rows if "invalid" not in r]
    result = dict(
        total=len(rows),
        valid=len(valid),
        invalid=len(rows) - len(valid),
        geometry_verified=False,
    )
    for section in (
        "prediction",
        "planned",
        "task",
        "tracking",
        "measured",
        "settling",
    ):
        if not valid or section not in valid[0]:
            continue
        summary = result[section] = {}
        for key in valid[0][section]:
            values = [r[section][key] for r in valid if r[section][key] is not None]
            if not values:
                continue
            if isinstance(values[0], bool):
                summary[key] = dict(count=sum(values), rate_all=sum(values) / len(rows))
            else:
                summary[key] = dict(
                    mean=float(np.mean(values)),
                    p95=float(np.percentile(values, 95)),
                    max=float(np.max(values)),
                    min=float(np.min(values)),
                )
    return result
