"""Static separation diagnostics for Genesis collision vertices, fixed arm only."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .debug import OUT
from .reference import rotation


def separation(a, b):
    """Conservative Euclidean clearance. Zero means no separating plane found."""
    # First try the axis-aligned bounding boxes.
    gap = np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0))
    if max(gap) > 0:
        return np.linalg.norm(gap.clip(min=0))
    # Overlapping boxes. Seek n with min(a@n) > max(b@n), then recheck directly.
    A = np.r_[
        np.c_[-a, np.ones(len(a)), np.zeros(len(a))],
        np.c_[b, np.zeros(len(b)), -np.ones(len(b))],
    ]
    sol = linprog(
        [0, 0, 0, -1, 1],
        A_ub=A,
        b_ub=np.zeros(len(A)),
        bounds=[(-1, 1)] * 3 + [(None, None)] * 2,
        method="highs",
    )
    if not sol.success:
        raise ValueError(sol.message)
    n = sol.x[:3]
    if np.linalg.norm(n) < 1.0e-10:
        return 0.0
    n = n / np.linalg.norm(n)
    return max(0.0, (a @ n).min() - (b @ n).max())


def check():
    with np.load(OUT / "aligned_slow.npz") as d:
        root = d["root"][-1, 0, :7]
        goal = d["goal"][0]
        axis = d["axis"][0]
        assert not d["contact"][:, 0].any()
        np.testing.assert_allclose(d["grasp"][0], d["final_grasp"][0], atol=1e-6)
    with np.load(OUT / "geometry.npz") as v:
        body = {
            k: rotation(root[3:]).inv().apply(v[k] - root[:3])
            for k in v
            if k.startswith("arm_")
        }
        target = {k: v[k].astype(float) for k in v if k.startswith("target_")}
    print(len(body), len(target), "collision geometries")
    radius = max(np.linalg.norm(x, axis=1).max() for x in body.values())
    print(
        "max radius (m)",
        radius,
        "tolerance displacement (m)",
        0.05 + 2 * radius * np.sin(0.03 / 2),
    )
    rows = []
    for mm in (0.0, 5.0, 40.0):
        for name, x in body.items():
            vertices = rotation(goal[3:]).apply(x) + goal[:3] - axis * mm / 1000
            for other, y in target.items():
                rows.append(
                    dict(
                        inward_mm=mm,
                        arm=name,
                        target=other,
                        lower_mm=1000 * separation(vertices, y),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "geometry.csv", index=False)
    print(df.loc[df.groupby("inward_mm").lower_mm.idxmin()])


if __name__ == "__main__":
    check()
