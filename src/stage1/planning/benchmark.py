"""Reproducible, simulator-free stratified study of the analytic expert."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation

from .expert import Constraints, ExpertPlanner, VERSION
from .reference import rotation

# Frozen nominal scene readback. The simulator recomputes and checks these.
GOAL = np.array([-0.5648086, -0.06895772, 0, 1, 0, 0, 0], dtype=np.float32).astype(
    float
)
AXIS = np.array([1.0, 8.742278e-8, 0.0])
AXIS /= np.linalg.norm(AXIS)
SEED = 20261217
OUT = Path("artifacts/stage1_expert")


def make_pose(s, fraction, phi, angle_deg, direction):
    tangent = np.array([-AXIS[1], AXIS[0], 0.0])
    radial = np.cos(phi) * tangent + np.sin(phi) * np.array([0, 0, 1])
    d = fraction * (0.03 + s * np.tan(np.deg2rad(16)))
    pos = GOAL[:3] + s * AXIS + d * radial
    rv = np.deg2rad(angle_deg) * direction / np.linalg.norm(direction)
    q = rotation(GOAL[3:]) * Rotation.from_rotvec(rv)
    return np.r_[pos, q.as_quat(scalar_first=True)]


def distribution():
    rng = np.random.default_rng(SEED)
    for i, j, k, _ in product(range(5), range(5), range(4), range(10)):
        s, f, a = (np.array([i, j, k]) + rng.random(3)) * [0.14, 0.19, 4.5]
        phi = rng.uniform(0, 2 * np.pi)
        start = make_pose(8 + s, f, phi, a, rng.normal(size=3))
        yield dict(
            layer=[i, j, k], s=8 + s, fraction=f, phi=phi, deg=a, start=start.tolist()
        )


def select(records):
    """One internal random, one outer and two stressed states in each octant of the design."""
    rng = np.random.default_rng(SEED + 1)
    selected = []
    for i, j, k in product(range(2), repeat=3):
        pool = [
            r
            for r in records
            if r["feasible"]
            and (r["s"] >= 8.35, r["fraction"] >= 0.475, r["deg"] >= 9) == (i, j, k)
        ]
        if len(pool) < 4:
            raise ValueError(f"insufficient qualified samples in {(i,j,k)}")
        for name, key in [
            ("outer", lambda r: -r["fraction"]),
            ("time", lambda r: r["margins"]["time_s"]),
            ("torque", lambda r: r["margins"]["torque_Nm"]),
            ("random", lambda r: rng.random()),
        ]:
            r = min(pool, key=key)
            pool.remove(r)
            selected.append(dict(id=r["id"], selection=name, start=r["start"]))
    return selected


def stats(rows):
    valid = [r for r in rows if r["feasible"]]

    def summary(x):
        return dict(
            zip(
                ("min", "median", "p95", "max", "mean"),
                [*np.percentile(x, [0, 50, 95, 100]), np.mean(x)],
            )
        )

    return dict(
        total=len(rows),
        passed=len(valid),
        reasons=Counter(r["reason"] for r in rows if not r["feasible"]),
        solve_ms=summary([r["ms"] for r in rows]),
        duration_s=(
            summary([r["parameters"]["duration_s"] for r in valid]) if valid else None
        ),
        margins=(
            {
                key: summary([r["margins"][key] for r in valid])
                for key in valid[0]["margins"]
            }
            if valid
            else {}
        ),
        by_layer={
            name: [
                sum(r["feasible"] for r in rows if r["layer"][dim] == level)
                for level in range(n)
            ]
            for dim, (name, n) in enumerate([("s", 5), ("radius", 5), ("angle", 4)])
        },
    )


def benchmark(out):
    out.mkdir(parents=True, exist_ok=True)
    planner = ExpertPlanner()
    c = Constraints(axis=AXIS)
    records = []
    with (out / "plans.jsonl").open("w") as fp:
        for index, row in enumerate(distribution()):
            before = perf_counter_ns()
            result = planner.plan(row["start"], GOAL, c)
            elapsed = (perf_counter_ns() - before) / 1e6
            row.update(
                id=index,
                goal=GOAL.tolist(),
                axis=AXIS.tolist(),
                ms=elapsed,
                feasible=result.feasible,
                reason=result.reason,
                **result.metadata,
            )
            records.append(row)
            print(json.dumps(row, allow_nan=False), file=fp)
    report = dict(seed=SEED, version=VERSION, **stats(records))
    (out / "analytic.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    (out / "selection.json").write_text(json.dumps(select(records), indent=2))


def examples(out):
    """Separate historical extension grid and two machine-readable examples."""
    out.mkdir(parents=True, exist_ok=True)
    planner = ExpertPlanner()
    rows = []
    goal = np.array([0, 0, 0, 1, 0, 0, 0])
    for s, f, deg in product(
        [2, 3.5, 4, 5, 6, 7, 8, 8.471617, 9, 10, 11],
        [0.0, 0.25, 0.50, 0.75, 0.95],
        [0, 10, 18],
    ):
        q = Rotation.from_euler("z", deg, degrees=True).as_quat(scalar_first=True)
        start = np.r_[s, f * (0.03 + s * np.tan(np.deg2rad(16))), 0.0, q]
        r = planner.plan(start, goal)
        rows.append(
            dict(
                s=s,
                fraction=f,
                deg=deg,
                reason=r.reason,
                feasible=r.feasible,
                attempts=r.metadata["attempts"],
            )
        )
    print(Counter(r["reason"] or "ok" for r in rows))
    (out / "grid.json").write_text(json.dumps(rows, indent=2))
    nominal = np.array(
        [
            7.9068084,
            0.98631686,
            -1.9690773,
            0.98829514,
            0.06954057,
            -0.08692571,
            0.10431086,
        ]
    )
    for name, start in [
        ("nominal", nominal),
        ("short", make_pose(2, 0.95, 0, 10, np.array([0, 0, 1]))),
    ]:
        result = planner.plan(start, GOAL, Constraints(axis=AXIS))
        tr = result.trajectory
        t = np.r_[np.arange(0, tr.duration, 0.03), tr.duration]
        p = tr.kinematics(t)
        np.savetxt(
            out / (name + ".csv"),
            np.c_[
                t, p["ref"], tr.sample_local(t), p["v"], p["a"], p["omega"], p["alpha"]
            ],
            delimiter=",",
            fmt="%.12g",
            header="t,x,y,z,qw,qx,qy,qz,Fx,Fy,Fz,Fqw,Fqx,Fqy,Fqz,"
            "vx,vy,vz,ax,ay,az,wx,wy,wz,alphax,alphay,alphaz",
            comments="",
        )
        (out / (name + ".json")).write_text(
            json.dumps(
                dict(
                    start=start.tolist(),
                    goal=GOAL.tolist(),
                    axis=AXIS.tolist(),
                    timestamp=tr.timestamp,
                    **result.metadata,
                ),
                indent=2,
            )
        )


def replay(out, *, legacy=False):
    from .replay import build, run

    subset = json.loads((out / "selection.json").read_text())
    starts = np.array([r["start"] for r in subset])
    batch = [("expert", "H1", r["id"], 6000, 3000, 4000, 3500) for r in subset]

    def make_plan(kind, t, start, goal, axis):
        np.testing.assert_allclose(goal, GOAL, atol=1e-6)
        np.testing.assert_allclose(axis, AXIS, atol=1e-6)
        result = ExpertPlanner().plan(start, goal, Constraints(axis=axis))
        if not result.feasible:
            raise ValueError(result)
        return result.trajectory.kinematics(t)

    env = build(len(batch))
    try:
        run(
            env,
            "expert" if legacy else "expert_aligned",
            out,
            env.task.max_steps,
            batch=batch,
            starts=starts,
            make_plan=make_plan,
            world_frame_attitude=not legacy,
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {
        "analytic": benchmark,
        "replay": replay,
        "examples": examples,
        "replay_legacy": lambda out: replay(out, legacy=True),
    }
    parser.add_argument("mode", choices=modes)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    modes[args.mode](args.out)
