"""Independent checks for the Stage 1 PID experiment. No Genesis dependency."""

import json
import numpy as np
import pandas as pd

from .reference import reference, rotation, required_wrench, norm, corridor


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def violations(margins):
    return np.stack([x < -1e-6 for x in margins.values()]).any(0)


def reversals(x, deadband):
    signs = np.sign(x[abs(x) > deadband])
    return np.count_nonzero(np.diff(signs))


def evaluate(data, index, group, case, *, plan=None):
    kind, mode, sample, kp, kd, kr, dr = case
    name = f"{group}_{index:02}_{kind}_{mode}"
    start, goal, axis = [data[key][index] for key in ("start", "goal", "axis")]
    t = data["time"]
    if plan is None:
        if kind == "expert":
            from .expert import Constraints, ExpertPlanner

            result = ExpertPlanner().plan(start, goal, Constraints(axis=axis))
            if not result.feasible:
                raise ValueError(result.reason)
            plan = result.trajectory.kinematics(t)
        else:
            plan = reference(kind, t, start, goal, axis)
    np.testing.assert_allclose(plan["ref"], data["refs"][:, index], atol=1e-6)
    ref = plan["ref"][10::10]
    actual = data["pose"][:, index]
    state = data["status"][:, index]
    time = t[10::10]
    if len(time) != len(actual) or not np.all(np.isfinite(actual)):
        raise ValueError("expected a complete, finite replay")
    q = rotation(actual[:, 3:])
    qr = rotation(ref[:, 3:])
    q_all = rotation(np.vstack((start[3:], actual[:, 3:])))
    v = np.diff(np.vstack((start[:3], actual[:, :3])), axis=0) / 0.03
    omega = (q_all[1:] * q_all[:-1].inv()).as_rotvec() / 0.03
    pos_err = norm(actual[:, :3] - ref[:, :3])
    att_err = np.rad2deg((qr.inv() * q).magnitude())
    measured, margins = corridor(actual, v, omega, goal, axis)
    _, planned = corridor(plan["ref"], plan["v"], plan["omega"], goal, axis)
    estimated = required_wrench(plan, float(data["mass"]), data["com"][index])
    raw = data["raw"][:, index]
    output = data["wrench"][:, index]
    sat = (np.abs(output) >= data["limits"]).reshape(-1, 2, 3).any(2)
    substeps = sat.reshape(-1, 10, 2)
    success, failure = state[:, 0].astype(bool), state[:, 1].astype(bool)
    contact = data["contact"][:, index].reshape(-1, 10).any(1)
    # Project remaining rotation on the initial error axis to detect overshoot.
    e0 = (rotation(goal[3:]).inv() * rotation(start[3:])).as_rotvec()
    direction = e0 / norm(e0) if norm(e0) else np.zeros(3)
    signed = np.rad2deg((rotation(goal[3:]).inv() * q).as_rotvec() @ direction)
    command = np.vstack([data["initial"][index], data["command"][:, index]])
    jump = np.diff(command, axis=0)
    jump[:, 3:] = np.diff(np.unwrap(command[:, 3:].astype(float), axis=0), axis=0)
    hit = np.flatnonzero(success)
    # First success matches an episode stop. Continued hold is scored separately.
    stop = np.flatnonzero(failure | contact)
    episode_success = bool(len(hit) and (not len(stop) or hit[0] < stop[0]))
    bad = violations(margins)
    settled = state[:, 2] > 0
    # Strict envelope including the hold, plus the approach-only diagnostic.
    approach = np.arange(len(time)) < (hit[0] - 33 if len(hit) else len(time))
    result = dict(
        name=name,
        plan=kind,
        mode=mode,
        sample=sample,
        P=kp,
        D=kd,
        Pr=kr,
        Dr=dr,
        duration_s=plan["duration"],
        ref_bad_s=violations(planned).sum() * 0.003,
        theory_force_N=abs(estimated[:, :3]).max(),
        theory_torque_Nm=abs(estimated[:, 3:]).max(),
        pos_rms_cm=rms(pos_err) * 100,
        att_rms_deg=rms(att_err),
        pos_max_cm=pos_err.max() * 100,
        att_max_deg=att_err.max(),
        final_cm=state[-1, 4] * 100,
        final_deg=np.rad2deg(measured["angle"][-1]),
        final_mps=norm(v[-1]),
        final_radps=norm(omega[-1]),
        legacy_final_radps=state[-1, 3],
        overshoot_cm=max(0, -measured["s"].min() * 100),
        overshoot_deg=max(0, -signed.min()),
        reversals=reversals(measured["closing"], 0.002),
        att_crossings=reversals(signed, 0.05),
        tail_axial_pp_cm=np.ptp(measured["s"][-34:]) * 100,
        tail_att_pp_deg=np.ptp(signed[-34:]),
        sat_force_pct=sat[:, 0].mean() * 100,
        sat_torque_pct=sat[:, 1].mean() * 100,
        sat_tick_pct=sat.any(1).mean() * 100,
        sat_window_pct=substeps.any((1, 2)).mean() * 100,
        demand_N=abs(raw[:, :3]).max(),
        demand_Nm=abs(raw[:, 3:]).max(),
        applied_N=abs(output[:, :3]).max(),
        applied_Nm=abs(output[:, 3:]).max(),
        jump_mm=abs(jump[:, :3]).max() * 1000,
        jump_deg=np.rad2deg(abs(jump[:, 3:]).max()),
        force_diff_rms_N=rms(norm(np.diff(output[:, :3], axis=0))),
        torque_diff_rms_Nm=rms(norm(np.diff(output[:, 3:], axis=0))),
        contact_ticks=int(data["contact"][:, index].sum()),
        grasp_drift_mm=1000 * norm(data["final_grasp"][index] - data["grasp"][index]),
        first_contact_s=(
            (np.flatnonzero(data["contact"][:, index])[0] + 1) * 0.003
            if contact.any()
            else None
        ),
        first_failure_s=time[np.flatnonzero(failure)[0]] if failure.any() else None,
        episode_success=episode_success,
        joint_error=data["arm_error"][:, index].max(),
        bad_s=0.03 * bad.sum(),
        approach_bad_s=0.03 * (approach & bad).sum(),
        first_success_s=time[hit[0]] if len(hit) else None,
        hold_steps=int(state[-1, 2]),
        failure=bool(failure.any()),
        success=bool(success[-1] and not failure.any()),
        clean=bool(success[-1] and not (bad.any() or contact.any() or failure.any())),
    )
    for key, margin in margins.items():
        result[key + "_bad_s"] = 0.03 * (margin < -1e-6).sum()
        result[key + "_excess"] = max(0, -margin.min())
        result["ref_" + key + "_bad_s"] = 0.003 * (planned[key] < -1e-6).sum()
    rows = dict(
        t_s=time,
        pos_err_m=pos_err,
        att_err_deg=att_err,
        **measured,
        speed=norm(v),
        angular_speed=norm(omega),
        legacy_angular_speed=state[:, 3],
        ref_speed=norm(plan["v"][10::10]),
        ref_angular_speed=norm(plan["omega"][10::10]),
        sat_force_pct=substeps[:, :, 0].mean(1) * 100,
        sat_torque_pct=substeps[:, :, 1].mean(1) * 100,
        contact=contact,
        violation=bad,
        stable=settled,
        hold=state[:, 2].astype(int),
        success=success,
        failure=failure,
    )
    for key, margin in margins.items():
        rows["margin_" + key] = margin
    for key, x in (
        ("ref_p", ref[:, :3]),
        ("p", actual[:, :3]),
        ("ref_rpy_deg", qr.as_euler("xyz", degrees=True)),
        ("rpy_deg", q.as_euler("xyz", degrees=True)),
        ("v", v),
        ("omega", omega),
    ):
        for dim, col in zip("xyz", x.T):
            rows[key + "_" + dim] = col
    for suffix, values in [("out", output), ("raw", raw)]:
        block = values.reshape(len(time), 10, 6)
        for column, name in enumerate(["Fx", "Fy", "Fz", "Mx", "My", "Mz"]):
            rows[name + "_" + suffix + "_mean"] = block[:, :, column].mean(1)
            rows[name + "_" + suffix + "_absmax"] = np.abs(block[:, :, column]).max(1)
    return result, pd.DataFrame(rows)


def load_cases(path):
    with np.load(path) as archive:
        data = dict(archive)
    for index, case in enumerate(json.loads(str(data["batch"]))):
        result, rows = evaluate(data, index, path.stem, case)
        yield result, rows, data, index
