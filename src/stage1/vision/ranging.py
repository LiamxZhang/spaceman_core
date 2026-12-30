"""Fixed camera-aligned beams. Only the first rendered surface can return a hit."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

RANGE_MODES = ("fusion_range", "self_range", "fusion_geo")


@dataclass(frozen=True)
class Beams:
    grid: int = 129
    fov_deg: float = 80.0
    min_m: float = 3.0
    max_m: float = 20.0

    def __post_init__(self):
        if not (
            isinstance(self.grid, int)
            and self.grid >= 1
            and 0 < self.fov_deg < 180
            and 0 < self.min_m < self.max_m < np.inf
        ):
            raise ValueError("invalid beam grid, field of view or range limits")


def beam_args(parser):
    parser.add_argument(
        "--range-grid",
        type=int,
        help="beams per side (129 at 336, 33 at 84), 1 for central ray",
    )
    parser.add_argument(
        "--range-fov",
        type=float,
        default=Beams.fov_deg,
        help="full angular span in degrees per axis",
    )
    parser.add_argument("--range-min", type=float, default=Beams.min_m)
    parser.add_argument("--range-max", type=float, default=Beams.max_m)


def beams_from(args, size):
    grid = args.range_grid
    if grid is None:
        # Keep distinct pixels at the centre of the 82 degree base camera.
        # Power-of-two intervals let successive subgrids share the same rays.
        grid = Beams.grid
        while grid > size // 2 + 1 and grid > 3:
            grid = (grid - 1) // 2 + 1
    return Beams(grid, args.range_fov, args.range_min, args.range_max)


def calibration(meta):
    return {k: meta[k] for k in ("K", "clipping_m", "image_shape")}


def beam_pixels(camera, beams):
    _, h, w = camera["image_shape"]
    k = np.asarray(camera["K"], dtype=float)
    near, far = camera["clipping_m"]
    if (
        k.shape != (3, 3)
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not 0 < near < far
        or beams.grid > min(h, w)
    ):
        raise ValueError("invalid depth or beam calibration")
    half = np.deg2rad(beams.fov_deg / 2)
    slopes = (
        np.tan(np.linspace(-half, half, beams.grid)) if beams.grid > 1 else np.zeros(1)
    )

    def pixels(axis, limit):
        f, c = k[axis, axis], k[axis, 2]
        # Pixel centres are at i+0.5. Never blend foreground with background.
        p = np.floor(c + f * slopes).astype(int)
        if p[0] < 0 or p[-1] >= limit or np.any(np.diff(p) <= 0):
            raise ValueError(
                "beam grid outside camera or repeated pixels, reduce grid or adjust FOV"
            )
        return p, (p + 0.5 - c) / f

    u, x = pixels(0, w)
    v, y = pixels(1, h)
    return u, v, np.sqrt(1 + x**2 + y[:, None] ** 2)


def scan(depth, camera, beams, *, diagnostics=None):
    """Madrona optical Z [N,H,W] -> radial metres [N,G,G]. Zero means no return."""
    if depth.ndim != 3 or list(depth.shape[1:]) != list(camera["image_shape"][1:]):
        raise ValueError("unexpected optical depth shape")
    near, far = camera["clipping_m"]
    u, v, scale = beam_pixels(camera, beams)
    z = depth[:, v[:, None], u]
    distance = z * scale
    visible = (z > near) & (z < far * 0.999)
    ok = visible & (distance >= beams.min_m) & (distance <= beams.max_m)
    if diagnostics is not None:
        # Only count first surfaces. Rejected foreground cannot reveal a farther hit.
        diagnostics["near_rejected"] = (visible & (distance < beams.min_m)).sum((1, 2))
        # Distinguish a sampling miss from a frame with no visible in-range pixels.
        # The dense depth never leaves the collector or enters the network.
        k = np.asarray(camera["K"])
        x = (np.arange(u[0], u[-1] + 1) + 0.5 - k[0, 2]) / k[0, 0]
        y = (np.arange(v[0], v[-1] + 1) + 0.5 - k[1, 2]) / k[1, 1]
        crop = depth[:, v[0] : v[-1] + 1, u[0] : u[-1] + 1]
        radial = crop * np.sqrt(1 + x**2 + y[:, None] ** 2)
        diagnostics["visible_pixels"] = (
            (crop > near)
            & (crop < far * 0.999)
            & (radial >= beams.min_m)
            & (radial <= beams.max_m)
        ).sum((1, 2))
    return np.where(ok, distance, 0).astype(np.float32)


@dataclass(frozen=True)
class Noise:
    std_m: float = 0.05
    bias_std_m: float = 0.02
    quantum_m: float = 0.01
    dropout: float = 0.05

    def __post_init__(self):
        if not (
            0 <= self.dropout <= 1
            and all(
                0 <= x < np.inf for x in (self.std_m, self.bias_std_m, self.quantum_m)
            )
        ):
            raise ValueError("invalid range noise parameters")


def noise_args(parser, training=False):
    parser.add_argument(
        "--ranges", type=Path, help="directory with ranges.json (defaults to --data)"
    )
    parser.add_argument(
        "--ideal-range", action="store_true", help="disable all sensor noise"
    )
    parser.add_argument(
        "--range-std", type=float, help="independent beam noise std in metres"
    )
    parser.add_argument(
        "--range-bias", type=float, help="shared frame bias std in metres"
    )
    parser.add_argument(
        "--range-quantum", type=float, help="quantization step in metres"
    )
    parser.add_argument(
        "--range-dropout", type=float, help="independent miss probability"
    )
    if training:
        parser.add_argument(
            "--range-stride",
            type=int,
            default=None,
            help="retain every Nth beam on each axis, including both edges and centre",
        )
        parser.add_argument(
            "--center-only",
            action="store_true",
            help="use only central beam of an odd grid",
        )


def noise_from(args, saved=None):
    noise = asdict(Noise()) if saved is None else saved.copy()
    changes = {
        k: getattr(args, "range_" + name, None)
        for k, name in (
            ("std_m", "std"),
            ("bias_std_m", "bias"),
            ("quantum_m", "quantum"),
            ("dropout", "dropout"),
        )
    }
    if getattr(args, "ideal_range", False):
        if any(x is not None for x in changes.values()):
            raise ValueError("--ideal-range cannot be combined with noise overrides")
        return asdict(Noise(0, 0, 0, 0))
    noise.update({k: x for k, x in changes.items() if x is not None})
    return asdict(Noise(**noise))


def check_options(args, mode):
    if mode not in RANGE_MODES and any(
        getattr(args, k, None) is not None and getattr(args, k) is not False
        for k in (
            "ranges",
            "center_only",
            "range_stride",
            "ideal_range",
            "range_std",
            "range_bias",
            "range_quantum",
            "range_dropout",
        )
    ):
        raise ValueError("range options require fusion_range, self_range or fusion_geo")


def model_grid(config):
    grid = config["beams"]["grid"]
    stride = config.get("stride", 1)
    if config["center_only"]:
        if grid % 2 == 0 or stride != 1:
            raise ValueError("center-only requires an odd range grid and no stride")
        return 1
    if stride < 1 or (stride > 1 and (grid <= 1 or (grid - 1) % (2 * stride))):
        raise ValueError("range stride must retain both edges and centre")
    return (grid - 1) // stride + 1


def measure(clean, sample_id, config, epoch=0):
    """Two channels, normalized range and validity. Stable across ranks/worker counts."""
    beams = Beams(**config["beams"])
    noise = Noise(**config["noise"])
    if clean.shape != (beams.grid, beams.grid):
        raise ValueError("range shape mismatch")
    key = f"{config['seed']}/{epoch}/{sample_id}".encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:16], "little"))
    distance = (
        clean
        + rng.normal(0, noise.bias_std_m)
        + rng.normal(0, noise.std_m, clean.shape)
    )
    if noise.quantum_m:
        distance = np.rint(distance / noise.quantum_m) * noise.quantum_m
    valid = (
        (clean > 0)
        & (rng.random(clean.shape) >= noise.dropout)
        & (distance >= beams.min_m)
        & (distance <= beams.max_m)
    )
    channels = np.stack([np.where(valid, distance / beams.max_m, 0), valid]).astype(
        np.float32
    )
    if model_grid(config) == 1:
        c = beams.grid // 2
        return channels[:, c : c + 1, c : c + 1].copy()
    stride = config.get("stride", 1)
    if stride > 1:
        return channels[:, ::stride, ::stride].copy()
    return channels
