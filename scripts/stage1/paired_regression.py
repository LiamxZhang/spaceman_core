"""Audit the fixed 32-case H1 comparison without modifying either replay.

Run from the repository root with PYTHONPATH=src after both NPZs are present.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.planning.benchmark import OUT
from stage1.planning.diagnostics import score
from stage1.planning.evaluate import load_cases
from stage1.planning.expert import DT, VERSION, Constraints, ExpertPlanner
from stage1.planning.reference import rotation

INPUTS = (
    "batch",
    "start",
    "goal",
    "grasp",
    "axis",
    "initial",
    "mass",
    "com",
    "offset",
    "limits",
    "duration",
    "time",
    "refs",
    "command",
)
CORRIDOR = ("cone", "axial", "closing", "retreat", "lateral", "attitude", "angular")


def check_inputs(old, new, selection):
    ids = [record["id"] for record in selection]
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ValueError("expected the 32 distinct archived states")
    expected = [["expert", "H1", i, 6000, 3000, 4000, 3500] for i in ids]
    if json.loads(str(old["batch"])) != expected:
        raise ValueError("different IDs, order, controller gains or clock")
    np.testing.assert_allclose(
        old["start"], [x["start"] for x in selection], atol=1e-6, rtol=0
    )
    np.testing.assert_array_equal(old["time"], np.arange(9001) * DT)
    np.testing.assert_array_equal(old["limits"], [250] * 3 + [400] * 3)
    for key in INPUTS:
        np.testing.assert_array_equal(old[key], new[key], err_msg=key)
    return ids


def rescore(path, ids):
    rows = []
    for row, _, data, i in load_cases(path):
        row = score(row, data, i)
        row["analytic"] = (
            row["ref_bad_s"] == 0
            and row["duration_s"] + 1.02 <= 27
            and row["theory_force_N"] <= 250
            and row["theory_torque_Nm"] <= 400
        )
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("sample", verify_integrity=True).loc[ids]
    if (
        not np.isfinite(frame[["pos_rms_cm", "att_rms_deg", "sat_tick_pct"]])
        .all()
        .all()
    ):
        raise ValueError("nonfinite score")
    return frame


def counts(frame):
    return {
        "cases": len(frame),
        **{
            k: int(frame[k].sum())
            for k in (
                "analytic",
                "episode_success",
                "success",
                "failure",
                "engineering",
                "strict_3ms",
                "clean",
                "contact_ticks",
            )
        },
        "contact_cases": int((frame.contact_ticks > 0).sum()),
        "saturation_cases": int((frame.sat_tick_pct > 0).sum()),
        "violating_cases_3ms": {
            k: int((frame[k + "_3ms_s"] > 0).sum()) for k in CORRIDOR
        },
        "min_hold_steps": int(frame.hold_steps.min()),
        "mean_pos_rmse_mm": float(frame.pos_rms_cm.mean() * 10),
        "mean_att_rmse_deg": float(frame.att_rms_deg.mean()),
    }


def test_references(path, paired):
    """Export the replayed analytic references as a test-only local dataset."""
    times, poses, goals, axes = [], [], [], []
    with np.load(path) as d:
        starts, targets, directions = d["start"], d["goal"], d["axis"]
        refs, clock, duration = d["refs"], d["time"], d["duration"]
        for i, (start, goal, axis) in enumerate(zip(starts, targets, directions)):
            result = ExpertPlanner().plan(start, goal, Constraints(axis=axis))
            if not result.feasible:
                raise ValueError(result.reason)
            tr = result.trajectory
            np.testing.assert_array_equal(tr.sample(clock), refs[:, i])
            np.testing.assert_equal(tr.duration, duration[i])
            np.testing.assert_allclose(tr.brake, 0.065, atol=1e-12, rtol=0)
            t = np.r_[np.arange(0, tr.duration, 10 * DT), tr.duration]
            times.append(t)
            poses.append(tr.sample_local(t))
            goals.append(poses[-1][-1])
            axes.append(rotation(start[3:]).inv().apply(axis))
    ids = paired.index.to_numpy().astype(str)
    np.savez_compressed(
        path.with_name("b2_test32.npz"),
        version="stage1-local-v1",
        planner=VERSION,
        sample_id=ids,
        parent_id=ids,
        split=np.full(len(ids), "test"),
        eligible=paired.new_analytic.to_numpy(),
        closed_loop_success=paired.new_success.to_numpy(),
        strict_3ms=paired.new_strict_3ms.to_numpy(),
        geometry_verified=np.zeros(len(ids), dtype=bool),
        goal_F=goals,
        axis_F=axes,
        offsets=np.cumsum([0, *map(len, times)]),
        time_s=np.concatenate(times),
        pose_F=np.concatenate(poses),
    )


def compare(folder, export=False):
    legacy, current = [
        folder / (name + ".npz") for name in ("expert", "expert_aligned")
    ]
    selection = json.loads((folder / "selection.json").read_text())
    with np.load(legacy) as old, np.load(current) as new:
        ids = check_inputs(old, new, selection)
    before, after = (rescore(path, ids) for path in (legacy, current))
    prior = before.success
    if set(before.index[~prior]) != {516, 461, 896, 669}:
        raise ValueError("historical 28/4 split was not reproduced")
    keys = [
        "analytic",
        "success",
        "engineering",
        "contact_ticks",
        "sat_tick_pct",
        "hold_steps",
        "first_success_s",
        "pos_rms_cm",
        "att_rms_deg",
        "applied_N",
        "applied_Nm",
        "strict_3ms",
        "bad_3ms_s",
        *[k + "_3ms_s" for k in CORRIDOR],
    ]
    paired = pd.DataFrame(
        {"selection": [x["selection"] for x in selection]}, index=before.index
    )
    for k in keys:
        paired["old_" + k] = before[k]
        paired["new_" + k] = after[k]
    for k in (
        "pos_rms_cm",
        "att_rms_deg",
        "hold_steps",
        "first_success_s",
        "bad_3ms_s",
    ):
        paired["delta_" + k] = after[k] - before[k]
    paired.to_csv(folder / "paired32.csv")
    summary = {
        "planner": VERSION,
        "identical_inputs": INPUTS,
        "outcomes": {
            name: {"old": counts(before.loc[mask]), "new": counts(after.loc[mask])}
            for name, mask in [
                ("all", before.index),
                ("prior_success", prior),
                ("prior_failure", ~prior),
            ]
        },
        "lost_ids": after.index[prior & ~after.success].tolist(),
        "recovered_ids": after.index[~prior & after.success].tolist(),
        "failing_engineering_ids": after.index[~after.engineering].tolist(),
    }
    (folder / "paired32.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    if export:
        test_references(current, paired)
    print(summary)
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--export-test", action="store_true")
    args = parser.parse_args()
    compare(args.out, args.export_test)
