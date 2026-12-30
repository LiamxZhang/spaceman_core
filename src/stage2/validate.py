"""Run M0/M1/M2 sequentially in a single headless Genesis scene."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from stage2.expert import disturbances, DT, VMAX, AMAX
from stage2.execution import execute, score
from stage2.planning import plan
from stage2.scene import build, expose


def marker_check(rgb, uv):
    """Scene-specific colour check independent of the projected view flag."""
    offsets = []
    for (r, g, b), center in zip(rgb, uv):
        mask = (r > 35) & (g < 0.55 * r) & (b < 0.55 * r)
        pixels = np.argwhere(mask)
        if len(pixels):
            centroid = pixels.mean(axis=0)[::-1] + 0.5
            offsets.append(np.linalg.norm(centroid - center * r.shape[::-1]))
        else:
            offsets.append(np.inf)
    return np.array(offsets)


def summarize(row, selection):
    fields = {k: v[selection] for k, v in row.items()}
    stats = {"total": len(fields["id"])}
    for key, values in fields.items():
        if values.dtype.kind == "b":
            stats[key] = int(values.sum())
        elif values.dtype.kind == "f":
            finite = values[np.isfinite(values)]
            if len(finite):
                stats[key] = dict(
                    mean=float(finite.mean()),
                    p95=float(np.percentile(finite, 95)),
                    max=float(finite.max()),
                )
    if "success" in fields:
        executed = fields["tracking_mm"][fields["valid"]]
        if len(executed):
            stats["executed_tracking_p95_mm"] = float(np.percentile(executed, 95))
        for mm in (5, 10):
            stats[f"success_{mm}mm"] = int(
                (fields["success"] & (fields["final_mm"] <= mm)).sum()
            )
    return stats


def report(out, info, row):
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)
        writer.writerows(zip(*row.values()))
    result = dict(**info, fixed=summarize(row, slice(7)))
    if len(row["id"]) > 7:
        result["random"] = summarize(row, slice(7, None))
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name in ("fixed", "random"):
        if name in result:
            stats = result[name]
            print(
                info["stage"],
                name,
                {
                    k: stats[k]
                    for k in (
                        "total",
                        "visible",
                        "ik_ok",
                        "collision",
                        "valid",
                        "contact",
                        "success",
                        "with_view",
                        "tracking_mm",
                    )
                    if k in stats
                },
                flush=True,
            )


@torch.no_grad()
def run(args):
    import genesis as gs

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    delta = disturbances(args.random, args.seed)
    ids = np.array(
        ["nominal", "x+", "x-", "y+", "y-", "z+", "z-"]
        + [f"random_{i:04d}" for i in range(args.random)]
    )
    task = build(len(ids), args.size)
    rgb, truth = expose(task, delta)
    np.save(out / "rgb.npy", rgb)
    np.savez(out / "initial.npz", sample_id=ids, **truth)
    Image.fromarray(np.hstack(rgb[:7].transpose(0, 2, 3, 1))).save(out / "wrist.png")
    marker = marker_check(rgb, truth["uv"])
    row = dict(
        id=ids,
        offset_mm=np.linalg.norm(delta[:, :3], axis=1) * 1000,
        start_mm=np.linalg.norm(truth["tcp"][:, :3] - truth["grasp"][:, :3], axis=1)
        * 1000,
        visible=truth["visible"],
        marker_px=marker,
        marker_ok=marker <= max(2.0, args.size * 0.015),
    )
    info = dict(
        stage="m0",
        adaptive=not args.fixed_standoff,
        seed=args.seed,
        size=args.size,
        genesis=gs.__version__,
        device=str(task.device),
        dt=DT,
        vmax=VMAX,
        amax=AMAX,
        unique_rgb=len({img.tobytes() for img in rgb}),
    )
    report(out, info, row)
    if args.until == "m0":
        return
    paths = plan(task, truth, adaptive=not args.fixed_standoff)
    np.savez_compressed(out / "plan.npz", sample_id=ids, **paths)
    row.update(
        standoff_mm=paths["standoff"] * 1000,
        ik_ok=paths["ik"].all(1),
        fk_mm=1000 * paths["residual"][:, :, 0].max(1),
        fk_deg=np.rad2deg(paths["residual"][:, :, 1].max(1)),
        jump_rad=paths["jump"],
        bounded=paths["bounded"],
        collision=paths["collision"],
        path_error_mm=1000 * paths["deviation"],
        valid=paths["valid"],
        duration_s=paths["times"][:, -1],
    )
    info["stage"] = "m1"
    report(out, info, row)
    if args.until == "m1":
        return
    data = execute(task, truth, paths)
    np.savez_compressed(out / "trace.npz", sample_id=ids, **data)
    row.update(score(paths, data))
    info["stage"] = "m2"
    report(out, info, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--until", choices=("m0", "m1", "m2"), default="m2")
    parser.add_argument("--size", type=int, default=336)
    parser.add_argument(
        "--random", type=int, default=0, help="Extra cases after the 7 fixed probes"
    )
    parser.add_argument(
        "--fixed-standoff",
        action="store_true",
        help="Only try the original 8 cm pregrasp",
    )
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    if args.random < 0 or args.size < 1 or args.seed < 0:
        parser.error("Invalid count, size or seed")
    run(args)
