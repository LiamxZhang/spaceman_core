"""Small offline shards, with privileged state explicitly separated from labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from .trajectory import local_pose, pose_log, rotation


def synthetic(count, seed):
    """Independent quintic clocks, no claims of expert feasibility."""
    rng = np.random.default_rng(seed)

    def smooth(u):
        u = np.clip(u, 0, 1)
        return u**3 * (10 - 15 * u + 6 * u**2)

    for i in range(count):
        axis = Rotation.from_rotvec(rng.uniform(-0.15, 0.15, 3)).apply([1, 0, 0])
        offset = rng.uniform(-1.4, 1.4, 3)
        lateral = offset - axis * (axis @ offset)
        s = rng.uniform(8.0, 8.7)
        phi = rng.uniform(-0.17, 0.17, 3)
        goal = np.r_[
            lateral - s * axis, Rotation.from_rotvec(phi).as_quat(scalar_first=True)
        ]
        duration = 24 + 2 * (s - 8.0)
        t = np.r_[np.arange(0, duration, 0.03), duration]
        p = smooth(t[:, None] / 20) * lateral - smooth(t[:, None] / duration) * s * axis
        r = Rotation.from_rotvec(smooth(t[:, None] / 15) * phi)
        yield f"synthetic-{seed}-{i}", goal, axis, t, np.c_[
            p, r.as_quat(scalar_first=True)
        ]


def archived_b(folder):
    # Historical import only. The Dataset and training process never import planning.
    from .compare import archive, labels

    for r in archive(folder):
        if r["kind"] == "B":
            goal = local_pose(r["start"], r["goal"])
            axis = rotation(r["start"][3:]).inv().apply(r["axis"])
            yield f"m2-b-{r['case']}", goal, axis, *labels(r)


def write_debug(path, records):
    ids, goals, axes, times, poses = zip(*records)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        version="stage1-local-v1",
        sample_id=ids,
        parent_id=ids,
        split=["train"] * len(ids),
        eligible=np.ones(len(ids), dtype=bool),
        goal_F=goals,
        axis_F=axes,
        offsets=np.cumsum([0, *map(len, times)]),
        time_s=np.concatenate(times),
        pose_F=np.concatenate(poses),
    )


class TrajectoryDataset(Dataset):
    """Pre-fit targets once. All training records are complete rest-to-rest segments."""

    def __init__(self, path, codec, split="train"):
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != "stage1-local-v1":
                raise ValueError("unknown schema")
            ids, parent, groups, ok = (
                z[k] for k in ("sample_id", "parent_id", "split", "eligible")
            )
            n = len(ids)
            if (
                any(a.shape != (n,) for a in (ids, parent, groups, ok))
                or len(set(ids)) != n
                or ok.dtype.kind != "b"
                or not set(groups) <= {"train", "val", "test"}
            ):
                raise ValueError("invalid index")
            if len(set(zip(parent, groups))) != len(set(parent)):
                raise ValueError("parent crosses splits")
            offset, time, pose = z["offsets"], z["time_s"], z["pose_F"]
            if (
                offset.shape != (n + 1,)
                or offset.dtype.kind not in "iu"
                or offset[0] != 0
                or offset[-1] != len(time)
                or np.any(offset[1:] < offset[:-1])
                or pose.shape != (len(time), 7)
            ):
                raise ValueError("invalid packed references")
            select = np.flatnonzero(ok & (groups == split))
            goal, axis = z["goal_F"][select], z["axis_F"][select]
            if (
                axis.shape != (len(select), 3)
                or goal.shape != (len(select), 7)
                or not np.isfinite(np.c_[goal, axis]).all()
                or not np.allclose(np.linalg.norm(axis, axis=1), 1, atol=1e-4)
                or not np.allclose(np.linalg.norm(goal[:, 3:], axis=1), 1, atol=1e-4)
            ):
                raise ValueError("invalid relative state")
            self.ids = ids[select]
            self.references = [
                (time[offset[i] : offset[i + 1]], pose[offset[i] : offset[i + 1]])
                for i in select
            ]
            self.state = torch.tensor(
                np.c_[pose_log(goal), axis] if len(select) else np.empty((0, 9)),
                dtype=torch.float32,
            )
            self.params = torch.tensor(
                np.asarray([codec.fit(*pair) for pair in self.references]),
                dtype=torch.float32,
            ).reshape(-1, codec.dim)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"obs": {"privileged_state": self.state[i]}, "label": self.params[i]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build an all-train debug shard")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--archive",
        type=Path,
        help="M2 folder, use five B records instead of synthetic",
    )
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    write_debug(
        args.out,
        archived_b(args.archive) if args.archive else synthetic(args.count, args.seed),
    )
