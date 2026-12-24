"""Targeted H1 reproduction and paired interventions on the archived expert cases."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import Constraints, ExpertPlanner, AnalyticTrajectory, MASS, COM
from .reference import rotation, corridor, required_wrench

ARCHIVE = Path("artifacts/stage1_expert")
OUT = Path("artifacts/stage1_debug")


def pairs():
    import csv

    with (ARCHIVE / "expert.csv").open() as f:
        rows = list(csv.DictReader(f))
    starts = {
        r["id"]: np.asarray(r["start"])
        for r in json.loads((ARCHIVE / "selection.json").read_text())
    }
    good = [int(r["sample"]) for r in rows if r["success"] == "True"]
    nearest = {}
    for r in rows:
        if r["success"] == "False":
            i = int(r["sample"])
            nearest[i] = min(
                good, key=lambda j: np.linalg.norm(starts[i][:3] - starts[j][:3])
            )
    return starts, nearest


def experiment(mode):
    starts, nearest = pairs()
    ids = list(dict.fromkeys([*nearest, *nearest.values()]))
    specs = [(mode, i, None) for i in ids]
    if mode == "yaw":
        specs = [("repeat", i, None) for i in nearest]
        specs += [("swap", i, j) for i, j in nearest.items()]
        specs += [("swap", j, i) for i, j in nearest.items()]
    batch, poses = [], []
    for kind, i, j in specs:
        pose = starts[i].copy()
        if j is not None:
            # Premultiplying by Rz changes only world yaw for root AND rigid link.
            a, b = [rotation(starts[k][3:]).as_euler("xyz")[2] for k in (i, j)]
            pose[3:] = (Rotation.from_euler("z", b - a) * rotation(pose[3:])).as_quat(
                scalar_first=True
            )
            kind += str(j)
        batch.append((kind, "H1", i, 6000, 3000, 4000, 3500))
        poses.append(pose)
    return batch, np.array(poses)


def make_reference(case, t, start, goal, axis):
    kind, _, idx, *_ = case
    c = Constraints(axis=axis)
    original = start
    if kind.startswith("swap"):
        original = pairs()[0][idx]
    result = ExpertPlanner().plan(original, goal, c)
    if not result.feasible:
        raise ValueError(result.reason)
    tr = result.trajectory
    if kind.startswith("swap"):
        tr = AnalyticTrajectory(
            start,
            goal,
            tr.axis,
            0.0,
            (tr.times, tr.speeds, tr.brake),
            tr.lateral_s,
            tr.rotation_s,
        )
    scale = 4 / 3 if kind.endswith("slow") else 1.0
    p = tr.kinematics(t / scale)
    for k in ("v", "omega"):
        p[k] /= scale
    for k in ("a", "alpha"):
        p[k] /= scale**2
    p["duration"] *= scale
    return p


def simulate(mode):
    from .replay import build, run

    batch, starts = experiment(mode)
    budget = 36 if mode.endswith("slow") else 27
    steps = 300 if mode == "yaw" else budget * 100 // 3
    cases = iter(batch)

    def plan(kind, t, s, g, a):
        case = next(cases)
        assert kind == case[0]
        p = make_reference(case, np.arange(round(budget / 0.003) + 1) * 0.003, s, g, a)
        _, margins = corridor(p["ref"], p["v"], p["omega"], g, a)
        assert all(x.min() >= -1e-6 for x in margins.values()), case
        w = required_wrench(p, MASS, COM)
        assert (abs(w) <= [250] * 3 + [400] * 3).all()
        return {
            k: v[: len(t)] if isinstance(v, np.ndarray) else v for k, v in p.items()
        }

    env = build(len(batch))
    try:
        run(
            env,
            mode,
            OUT,
            steps,
            batch=batch,
            starts=starts,
            make_plan=plan,
            budget_s=budget,
            debug=True,
            world_frame_attitude=mode.startswith("aligned"),
        )
        if mode == "aligned_slow":
            # Terminal geometry snapshot only. Never teleport an active replay.
            task = env.task
            vertices = {}
            for role, entity in [
                ("arm", task.satellite_manipulator.robot),
                ("target", task.target_object.robot),
            ]:
                for j, link in enumerate(entity.links):
                    for k, geom in enumerate(link.geoms):
                        vertices[f"{role}_{j}_{k}"] = geom.get_verts()[0].numpy().copy()
            np.savez_compressed(OUT / "geometry.npz", **vertices)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["yaw", "slow", "aligned", "aligned_slow"])
    simulate(parser.parse_args().mode)
