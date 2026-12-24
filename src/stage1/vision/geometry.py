"""Visible surface statistics from first-return slant ranges on the fixed base camera."""

from pathlib import Path

import numpy as np

from .ranging import Beams, beam_pixels, model_grid

SCHEMA = "surface-base-v1"
FEATURES = (
    "mean_x",
    "mean_y",
    "mean_z",
    "median_x",
    "median_y",
    "median_z",
    "span_x",
    "span_y",
    "span_z",
    "range_mean",
    "range_std",
    "range_min",
    "range_max",
    "range_median",
    "cov_xx",
    "cov_xy",
    "cov_xz",
    "cov_yy",
    "cov_yz",
    "cov_zz",
    "hits",
    "valid",
)


def base_mount():
    """Read the carrier's fixed calibration once at training, save it in the checkpoint."""
    import yaml

    path = (
        Path(__file__).resolve().parents[2]
        / "configs/assets/satellite_manipulators/franka_merge.yaml"
    )
    asset = yaml.safe_load(path.read_text())
    cam = asset["cameras"]["base"]
    if cam["mount_link"] != asset["links"]["base"]:
        raise ValueError("fusion_geo requires a rigid base camera")
    return {k: cam[k] for k in ("position_offset", "lookat_offset", "up_offset")}


def check_mount(mount, base, poses):
    """Check the fixed mount against camera readback without exposing world coordinates."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(np.roll(base[:, 3:], -1, axis=1))
    for offset, key in (
        ("position_offset", "camera_pos"),
        ("lookat_offset", "camera_lookat"),
        ("up_offset", "camera_up"),
    ):
        expected = rotation.apply(mount[offset])
        if key != "camera_up":
            expected += base[:, :3]
        if not np.allclose(poses[key], expected, atol=1e-5, rtol=0):
            raise ValueError(f"fusion_geo mount does not match {key}")


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or (length < 1e-10).any():
        raise ValueError("invalid camera direction")
    return x / length


class SurfaceGeometry:
    """Inverse of capture.checks.project, in the carrier frame. No target inputs."""

    def __init__(self, cfg):
        if cfg["geometry_schema"] != SCHEMA:
            raise ValueError("unsupported surface geometry schema")
        mount = cfg["mount"]
        self.origin = np.asarray(mount["position_offset"], dtype=np.float64)
        forward = unit(np.asarray(mount["lookat_offset"]) - self.origin)
        right = unit(np.cross(forward, mount["up_offset"]))
        down = np.cross(forward, right)
        beams = Beams(**cfg["beams"])
        self.max_m = beams.max_m
        self.side = model_grid(cfg)
        k = np.asarray(cfg["camera"]["K"])
        u, v, _ = beam_pixels(cfg["camera"], beams)
        stride = cfg.get("stride", 1)
        if cfg["center_only"]:
            c = beams.grid // 2
            u, v = u[c : c + 1], v[c : c + 1]
        x = (u[::stride] + 0.5 - k[0, 2]) / k[0, 0]
        y = (v[::stride] + 0.5 - k[1, 2]) / k[1, 1]
        self.rays = unit(forward + x[None, :, None] * right + y[:, None, None] * down)

    def __call__(self, grid):
        """For a measured [2,G,G] grid, return metres, m², hit count and validity."""
        if grid.shape != (2, self.side, self.side):
            raise ValueError("geometry input grid mismatch")
        hit = grid[1].astype(bool)
        if not hit.any():
            return np.zeros(len(FEATURES), dtype=np.float32)
        distance = grid[0][hit].astype(np.float64) * self.max_m
        if not np.isfinite(distance).all() or (distance <= 0).any():
            raise ValueError("invalid range on a valid beam")
        points = self.origin + distance[:, None] * self.rays[hit]
        mean = points.mean(axis=0)
        centered = points - mean
        cov = centered.T @ centered / len(points)
        return np.concatenate(
            (
                mean,
                np.median(points, axis=0),
                np.ptp(points, axis=0),
                [
                    distance.mean(),
                    distance.std(),
                    distance.min(),
                    distance.max(),
                    np.median(distance),
                ],
                cov[np.triu_indices(3)],
                [len(points), 1],
            )
        ).astype(np.float32)

    def batch(self, grids):
        return np.stack([self(grid) for grid in grids])
