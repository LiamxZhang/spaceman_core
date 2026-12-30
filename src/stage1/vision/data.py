"""Read the numeric index once, memory-map only requested RGB shards."""

from functools import lru_cache
from hashlib import sha256
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .generate import SCHEMA, SPLINE, B2, VERSION
from .geometry import FEATURES, SurfaceGeometry, check_mount
from .range_store import read_ranges
from .ranging import RANGE_MODES, measure

RGB_MODES = ("rgb", "fusion", "fusion_range", "fusion_geo")
SELF_MODES = ("fusion", *RANGE_MODES)
MODES = ("state", "rgb", *SELF_MODES)
CODECS = {"b2": B2, "brake_spline": SPLINE}


def observation(
    mode,
    *,
    rgb=None,
    self_state=None,
    privileged_state=None,
    ranging=None,
    geometry=None,
):
    """Shared input allowlist for archived and newly exposed scenes."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "state":
        return {
            "privileged_state": torch.as_tensor(privileged_state, dtype=torch.float32)
        }
    obs = {}
    if mode in RGB_MODES:
        obs["rgb"] = torch.as_tensor(rgb, dtype=torch.uint8)
    if mode in SELF_MODES:
        obs["self_state"] = torch.as_tensor(self_state, dtype=torch.float32)
    if mode == "fusion_geo":
        if (
            geometry is None
            or geometry.ndim not in (1, 2)
            or geometry.shape[-1] != len(FEATURES)
        ):
            raise ValueError("expected 22 surface features")
        obs["geometry"] = torch.as_tensor(geometry, dtype=torch.float32)
    elif mode in RANGE_MODES:
        if ranging is None or ranging.ndim not in (3, 4) or ranging.shape[-3] != 2:
            raise ValueError("expected range and validity channels")
        obs["ranging"] = torch.as_tensor(ranging, dtype=torch.float32)
    return obs


@lru_cache(maxsize=16)
def images(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


class Samples(Dataset):
    def __init__(
        self, root, split, mode, kind, *, ranges=None, ranging=None, live=False
    ):
        self.root, self.mode, self.kind = root, mode, kind
        self.ranging = None
        self.surface = None
        self.split = split
        self.live = live
        header = json.loads((root / "dataset.json").read_text())
        if (
            header["version"] != SCHEMA
            or header["expert"] != VERSION
            or header["spline_count"] != SPLINE.count
            or mode not in MODES
        ):
            raise ValueError("unsupported dataset or mode")
        self.size = header["size"]
        fields = ["sample_id", kind]
        if mode in RGB_MODES:
            fields += ["shard", "slot", "sha256"]
        if mode in SELF_MODES:
            fields += ["self_state"]
        if mode == "state":
            fields += ["privileged_state"]
        with np.load(root / "index.npz", allow_pickle=False) as index:
            self.rows = np.flatnonzero(index["split"] == split)
            if not len(self.rows) or len(self.rows) != header["splits"][split]:
                raise ValueError(f"empty or inconsistent {split} partition")
            self.data = {k: index[k][self.rows] for k in fields}
            if mode in RANGE_MODES and not live:
                clean, sensor = read_ranges(
                    root, ranges or root, index["sample_id"], self.size
                )
                if ranging is None or any(
                    ranging.get(k, v) != v for k, v in sensor.items()
                ):
                    raise ValueError(
                        "missing range settings or checkpoint sensor mismatch"
                    )
                self.ranging = {**ranging, **sensor}
                if ranging["center_only"] and sensor["beams"]["grid"] % 2 == 0:
                    raise ValueError("center-only requires an odd range grid")
                self.clean = clean[self.rows]
                # Epoch changes propagate to persistent DataLoader subprocesses.
                self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        if mode == "fusion_geo" and not live:
            self.surface = SurfaceGeometry(self.ranging)
            # The archived range header has intrinsics only. Confirm the mount
            # against the first base camera pose of this split.
            shard = root / self.data["shard"][0]
            slot = self.data["slot"][0]
            with np.load(shard / "truth.npz", allow_pickle=False) as z:
                poses = {
                    k: z[k][[slot]]
                    for k in ("camera_pos", "camera_lookat", "camera_up")
                }
            check_mount(self.ranging["mount"], self.data["self_state"][:1], poses)
        self.labels = torch.as_tensor(self.data.pop(kind), dtype=torch.float32)
        if (
            self.labels.shape != (len(self), CODECS[kind].dim)
            or not torch.isfinite(self.labels).all()
        ):
            raise ValueError("invalid trajectory labels")

    def __len__(self):
        return len(self.rows)

    def measurement(self, i):
        return measure(
            self.clean[i], self.data["sample_id"][i], self.ranging, self.epoch.item()
        )

    def training_geometry(self):
        """One deterministic noisy exposure per training row, without loading images."""
        if self.split != "train" or self.surface is None:
            raise ValueError("fit geometry statistics only on training data")
        return torch.from_numpy(
            np.stack([self.surface(self.measurement(i)) for i in range(len(self))])
        )

    def __getitem__(self, i):
        if self.live:
            raise RuntimeError("live evaluation requires a fresh exposure")
        d = self.data
        fields = {k: d[k][i] for k in ("privileged_state", "self_state") if k in d}
        if self.mode in RGB_MODES:
            rgb = images(self.root / d["shard"][i] / "rgb.npy")[d["slot"][i]].copy()
            if (
                rgb.shape != (3, self.size, self.size)
                or rgb.dtype != np.uint8
                or sha256(rgb.tobytes()).hexdigest() != d["sha256"][i]
            ):
                raise ValueError(f"RGB mismatch for {d['sample_id'][i]}")
            fields["rgb"] = rgb
        if self.surface is not None:
            fields["geometry"] = self.surface(self.measurement(i))
        elif self.ranging:
            fields["ranging"] = self.measurement(i)
        return observation(self.mode, **fields), self.labels[i]
