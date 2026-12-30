"""Paired B2 validation probes for a Stage 1 fusion_range or fusion_geo checkpoint.

Run from the server project root with R and X exported. Read-only. No Genesis.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path.cwd() / "src"))
from stage1.vision.data import Samples
from stage1.vision.geometry import SurfaceGeometry
from stage1.vision.network import load


def perturb(grid, beams, fixed_m):
    """Keep every valid pixel and its bearing except in the explicit outage probe."""
    distance, valid = grid.unbind(1)
    scale = beams["max_m"]
    low = beams["min_m"] / scale
    avg = distance.sum((1, 2), keepdim=True) / valid.sum(
        (1, 2), keepdim=True
    ).clamp_min(1)

    def masked(d):
        return torch.stack([valid * d.clamp(low, 1), valid], dim=1)

    yield "clean", grid
    yield "bias+50cm", masked(distance + 0.5 / scale)
    yield "bias-50cm", masked(distance - 0.5 / scale)
    yield "frame_mean", masked(avg)
    yield "fixed_range", masked(torch.full_like(distance, fixed_m / scale))
    yield "no_returns", torch.zeros_like(grid)


def endpoint(y):
    # Local B2 endpoint, in mm. No privileged state enters the model.
    return (y[:, :3] + y[:, 3:6]) * 1000


@torch.inference_mode()
def run(data, ranges, checkpoint, device):
    model, mode, codec, size = load(checkpoint, device)
    if mode not in ("fusion_range", "fusion_geo") or codec.kind != "b2":
        raise ValueError("Expected a fusion_range or fusion_geo B2 checkpoint")
    cfg = dict(model.ranging, noise={key: 0.0 for key in model.ranging["noise"]})
    if cfg["center_only"]:
        raise ValueError("Expected the full grid model, not the centre-only ablation")
    opts = dict(ranges=ranges, ranging=cfg)
    train = Samples(data, "train", mode, "b2", **opts)
    stride = cfg.get("stride", 1)
    d = train.clean[:, ::stride, ::stride]
    hits = d[d > 0]
    if not len(hits):
        raise ValueError("No training returns")
    fixed_m = float(np.median(hits))
    del train, d, hits
    # Perturb the measured grid BEFORE computing statistics in every condition.
    val = Samples(data, "val", "fusion_range", "b2", **opts)
    surface = SurfaceGeometry(cfg) if mode == "fusion_geo" else None
    if val.size != size:
        raise ValueError("Resolution mismatch")
    scores = {}
    n = 0
    for obs, label in DataLoader(val, batch_size=16, shuffle=False):
        keep = obs["ranging"][:, 1].bool().any(dim=(1, 2))
        if not keep.any():
            continue
        raw = obs.pop("ranging")[keep]
        obs = {k: v[keep].to(device) for k, v in obs.items()}
        label = label[keep].to(device)
        n += len(label)
        axis = torch.nn.functional.normalize(label[:, :3], dim=1)
        base = None
        for name, grid in perturb(raw, cfg["beams"], fixed_m):
            if surface is not None:
                inputs = dict(
                    obs,
                    geometry=torch.from_numpy(surface.batch(grid.numpy())).to(device),
                )
            else:
                inputs = dict(obs, ranging=grid.to(device))
            pos = endpoint(model(inputs))
            if base is None:
                base = pos
            diff = pos - endpoint(label)
            axial = (diff * axis).sum(1)
            lateral = (diff - axial[:, None] * axis).norm(dim=1)
            metrics = torch.stack(
                [diff.norm(dim=1), axial.abs(), lateral, (pos - base).norm(dim=1)],
                dim=1,
            )
            scores.setdefault(name, []).append(metrics.cpu())
    if not n:
        raise ValueError("No validation frames with returns")
    print(
        f"{mode} | Validation with returns: {n}/{len(val)} | fixed range: {fixed_m:.3f} m"
    )
    print("All units mm. Shift = paired endpoint displacement vs clean.")
    print(f"{'condition':<14}    error    axial  lateral    shift  shift_p95")
    for name, parts in scores.items():
        a = torch.cat(parts).numpy()
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite values for {name}")
        print(
            f"{name:<14} "
            + " ".join(f"{v:8.2f}" for v in a.mean(0))
            + f" {np.percentile(a[:, 3], 95):10.2f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--ranges", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run(
        args.data or Path(os.environ["R"]) / "d1000",
        args.ranges or Path(os.environ["X"]) / "ranges",
        args.checkpoint or Path(os.environ["X"]) / "fusion_range/best.pt",
        args.device,
    )
