"""Augment the M2 30 ms score with synchronized 3 ms root diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .benchmark import OUT
from .evaluate import load_cases, violations
from .expert import DT, Constraints, ExpertPlanner
from .player import h1_setpoints
from .reference import corridor


def score(row, data, i):
    if row["plan"] == "expert":
        tr = (
            ExpertPlanner()
            .plan(data["start"][i], data["goal"][i], Constraints(axis=data["axis"][i]))
            .trajectory
        )
        initial = data["initial"][i]
        q = Rotation.from_euler("xyz", initial[3:]).as_quat(scalar_first=True)
        cmd = h1_setpoints(tr, np.r_[initial[:3], q], np.arange(len(data["root"])))
        diff = cmd - data["command"][:, i]
        diff[:, 3:] = (diff[:, 3:] + np.pi) % (2 * np.pi) - np.pi
        row["player_m"] = abs(diff[:, :3]).max()
        row["player_rad"] = abs(diff[:, 3:]).max()
        np.testing.assert_allclose(diff, 0, atol=2e-5)
    root = data["root"][:, i]
    if not np.isfinite(root).all():
        raise ValueError("nonfinite root trace")
    np.testing.assert_allclose(root[9::10, :7], data["pose"][:, i], atol=1e-6)
    t = data["time"][1:]
    saturated = (abs(data["wrench"][:, i]) >= data["limits"]).any(axis=1)
    row["first_sat_s"] = t[saturated][0] if saturated.any() else None
    state, margins = corridor(
        root[:, :7], root[:, 7:10], root[:, 10:], data["goal"][i], data["axis"][i]
    )
    for key, x in margins.items():
        row[key + "_3ms_s"] = DT * (x < -1e-6).sum()
        row[key + "_3ms_excess"] = max(0.0, -x.min())
        bad = x < -1e-6
        row[key + "_first_s"] = t[bad][0] if bad.any() else None
    row["bad_3ms_s"] = DT * violations(margins).sum()
    row["boundary_3ms_s"] = (
        DT * violations({k: margins[k] for k in ("axial", "cone", "attitude")}).sum()
    )
    row["speed_3ms_s"] = (
        DT
        * violations({k: margins[k] for k in ("closing", "lateral", "angular")}).sum()
    )
    row["engineering"] = (
        row["success"]
        and row["hold_steps"] >= 34
        and row["contact_ticks"] == 0
        and row["sat_tick_pct"] == 0
        and row["pos_rms_cm"] <= 1
        and row["att_rms_deg"] <= 0.3
    )
    row["strict_3ms"] = (
        row["success"] and row["contact_ticks"] == 0 and row["bad_3ms_s"] == 0
    )
    # Hold eligibility updates only when the task evaluates stability at 30 ms.
    stable = np.repeat(np.r_[False, data["status"][:, i, 2] > 0], 10)[1 : len(t) + 1]
    hold = (t >= data["duration"][i]) & stable
    far = (state["s"] >= 3.0) & ~hold
    for phase, mask in (("far", far), ("approach", ~far & ~hold), ("hold", hold)):
        reverse = mask & (state["closing"] < -1e-6)
        row[phase + "_retreat_s"] = DT * reverse.sum()
        row[phase + "_outward_mm"] = -1000 * DT * state["closing"][reverse].sum()
        row[phase + "_peak_mmps"] = -1000 * state["closing"][reverse].min(initial=0.0)
    return row


def report(path):
    rows = [score(row, data, i) for row, _, data, i in load_cases(path)]
    frame = pd.DataFrame(rows)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    for name, g in frame.groupby("plan"):
        print(
            name,
            len(g),
            g[
                [
                    "success",
                    "engineering",
                    "clean",
                    "strict_3ms",
                    "contact_ticks",
                    "failure",
                ]
            ]
            .sum()
            .to_dict(),
        )
        print(
            g[
                [
                    "pos_rms_cm",
                    "att_rms_deg",
                    "hold_steps",
                    "sat_tick_pct",
                    "bad_s",
                    "axial_bad_s",
                    "closing_bad_s",
                    "retreat_bad_s",
                    "bad_3ms_s",
                    "axial_3ms_s",
                    "axial_3ms_excess",
                    "closing_3ms_s",
                    "closing_3ms_excess",
                    "lateral_3ms_s",
                    "cone_3ms_s",
                    "attitude_3ms_s",
                    "angular_3ms_s",
                    "far_retreat_s",
                    "far_peak_mmps",
                    "far_outward_mm",
                    "approach_retreat_s",
                    "approach_peak_mmps",
                    "approach_outward_mm",
                    "hold_retreat_s",
                    "hold_peak_mmps",
                    "hold_outward_mm",
                ]
            ]
            .agg(["min", "mean", "max"])
            .T.to_string()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["braking", "expert", "expert_aligned"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    report(args.out / (args.group + ".npz"))
