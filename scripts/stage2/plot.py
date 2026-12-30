"""Plot measured wrist frames and closed-loop TCP motion from one M2 run."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, out):
    with (root / "cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    initial = np.load(root / "initial.npz")
    trace = np.load(root / "trace.npz")
    plan = np.load(root / "plan.npz")
    rgb = np.load(root / "rgb.npy", mmap_mode="r")
    for batch in (trace, plan, initial):
        np.testing.assert_array_equal(batch["sample_id"], [c["id"] for c in cases])
    measured = trace["tcp"][:, :, :3]
    goal = initial["grasp"][:, :3]
    planned = plan["tcp_world"][:, :, :3]
    valid = plan["valid"]
    if not valid.any():
        raise ValueError("No motion was executed")
    names = [
        "Nominal",
        "X +6 cm",
        "X −6 cm",
        "Y +6 cm",
        "Y −6 cm",
        "Z +6 cm",
        "Z −6 cm",
    ]
    fig = plt.figure(figsize=(13, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 14, height_ratios=[1, 1.9])
    for i, name in enumerate(names):
        ax = fig.add_subplot(grid[0, 2 * i : 2 * i + 2])
        ax.imshow(rgb[i].transpose(1, 2, 0))
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    a = fig.add_subplot(grid[1, :7])
    b = fig.add_subplot(grid[1, 7:])
    blue, green = "#205aad", "#008573"
    for ax in (a, b):
        ax.grid(color="#e2e9ec")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    i = np.flatnonzero(valid)[0]
    rel = (measured[:, i] - goal[i]) * 100
    nodes = (planned[i] - goal[i]) * 100
    a.plot(
        np.linalg.norm(rel[:, :2], axis=1),
        rel[:, 2],
        color=blue,
        lw=2.5,
        label="Measured TCP",
    )
    a.scatter(
        np.linalg.norm(nodes[:, :2], axis=1),
        nodes[:, 2],
        color=green,
        edgecolor="white",
        s=55,
        zorder=3,
        label="12 expert waypoints",
    )
    a.set(
        title=f"TCP path  ·  {cases[i]['id']}",
        xlabel="Horizontal distance to grasp point (cm)",
        ylabel="Relative height (cm)",
    )
    a.legend(frameon=False)
    # Times differ after retiming. Align by the actual planned end in each world.
    for j in np.where(valid)[0]:
        t = trace["t"] - plan["times"][j, -1]
        inside = (t >= -0.6) & (t <= 0.30001)
        b.plot(
            t[inside],
            trace["distance"][inside, j] * 1000,
            color=blue,
            alpha=0.17,
            lw=1.1,
        )
    b.axvspan(0.18, 0.3, color=green, alpha=0.12, label="Final 120 ms")
    b.axhline(25, color="#ba5127", ls="--", label="25 mm threshold")
    b.axvline(0, color="#58707f", lw=1)
    b.set(
        title=f"Final approach  ·  {valid.sum()} executed / {len(cases)} requested",
        xlabel="Time relative to planned end (s)",
        ylabel="TCP distance to grasp point (mm)",
    )
    b.legend(frameon=False)
    fig.savefig(out, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    plot(args.run, args.out or args.run / "motion.png")
