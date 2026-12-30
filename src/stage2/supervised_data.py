"""Disk-backed RGB and 12-point TCP labels for Stage 2 supervision."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SCHEMA = "stage2-tcp-supervised-v1"
POINTS = 12
LABEL_DIM = POINTS * 6


@lru_cache(maxsize=16)
def _images(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def read_header(root):
    header = json.loads((Path(root) / "dataset.json").read_text())
    if (
        header.get("version") != SCHEMA
        or header.get("points") != POINTS
        or header.get("label_dim") != LABEL_DIM
        or header.get("label_frame") != "initial_tcp"
    ):
        raise ValueError("unsupported Stage 2 supervised dataset")
    return header


class Samples(Dataset):
    def __init__(self, root, split, *, require_verified=False):
        self.root = Path(root)
        self.header = read_header(self.root)
        if split not in ("train", "val", "test"):
            raise ValueError(split)
        if require_verified and not self.header["verify_execution"]:
            raise ValueError(
                "dataset lacks M2 verification, regenerate with --verify-execution"
            )
        with np.load(self.root / "index.npz", allow_pickle=False) as z:
            all_split = z["split"].astype("U")
            mask = all_split == split
            if mask.sum() != self.header["splits"][split]:
                raise ValueError("split count mismatch")
            if split != "test":
                usable = (
                    z["verified"] if self.header["verify_execution"] else z["valid"]
                )
                if not usable[mask].all():
                    raise ValueError("rejected expert in development split")
            if require_verified:
                mask &= z["verified"]
            self.rows = np.flatnonzero(mask)
            if not len(self.rows):
                raise ValueError(f"empty {split} partition")
            self.data = {key: z[key][self.rows] for key in z.files}
        self.size = int(self.header["size"])
        labels = torch.from_numpy(self.data["labels"].astype(np.float32))
        if (
            labels.shape != (len(self.rows), LABEL_DIM)
            or not torch.isfinite(labels).all()
        ):
            raise ValueError("invalid TCP labels")
        self.labels = labels
        if split == "train":
            self.mean = self.labels.mean(0)
            self.scale = self.labels.std(0, unbiased=False).clamp_min(1e-5)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        shard = self.root / str(self.data["shard"][i])
        rgb = _images(str(shard / "rgb.npy"))[int(self.data["slot"][i])].copy()
        expected = (3, self.size, self.size)
        if rgb.shape != expected or rgb.dtype != np.uint8:
            raise ValueError(f"invalid RGB for {self.data['sample_id'][i]}")
        if sha256(rgb.tobytes()).hexdigest() != str(self.data["sha256"][i]):
            raise ValueError(f"RGB hash mismatch for {self.data['sample_id'][i]}")
        return torch.from_numpy(rgb), self.labels[i]
