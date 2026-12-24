"""Capture static RGB and label the actual measured pose with frozen B2."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage1.capture.server import partitions
from stage1.offline.b2 import encode_b2
from stage1.offline.trajectory import Codec, local_pose, pose_log, rotation
from stage1.planning import Constraints, ExpertPlanner
from stage1.planning.expert import VERSION
from .runtime import worker, write_json
from .range_store import merge_ranges, save_scan
from .ranging import beam_args, beams_from

SCHEMA = "stage1-vision-v1"
SPLINE = Codec("brake_spline", 32)
B2 = Codec("b2")


@dataclass(frozen=True)
class Sampling:
    seed: int = 20261218
    axial: tuple = (8.0, 8.7)
    fraction: tuple = (0.0, 0.95)
    angle: tuple = (0.0, 18.0)
    shift: float = 1.5

    def __post_init__(self):
        if not np.isfinite(
            [*self.axial, *self.fraction, *self.angle, self.shift]
        ).all() or not (
            0 < self.axial[0] <= self.axial[1]
            and 0 <= self.fraction[0] <= self.fraction[1] <= 1
            and 0 <= self.angle[0] <= self.angle[1] < 180
            and self.shift >= 0
            and self.seed >= 0
        ):
            raise ValueError("invalid relative pose sampling bounds")

    def sample(self, i, attempt, goal, axis, target):
        rng = np.random.default_rng([self.seed, i, attempt])
        s = rng.uniform(*self.axial)
        radius = rng.uniform(*self.fraction) * (0.03 + s * np.tan(np.deg2rad(16)))
        phi = rng.uniform(0, 2 * np.pi)
        radial = np.cos(phi) * np.array([-axis[1], axis[0], 0.0]) + [
            0.0,
            0.0,
            np.sin(phi),
        ]
        rv = rng.normal(size=3)
        rv *= np.deg2rad(rng.uniform(*self.angle)) / np.linalg.norm(rv)
        q = rotation(goal[3:]) * Rotation.from_rotvec(rv)
        shift = np.r_[rng.uniform(-self.shift, self.shift, 2), 0.0]
        base = np.r_[
            goal[:3] + shift + s * axis + radius * radial, q.as_quat(scalar_first=True)
        ]
        return base, np.r_[target[:3] + shift, target[3:]]


def dock_axis(grasp):
    axis = rotation(grasp[3:]).apply([-1.0, 0.0, 0.0])
    axis[2] = 0
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("undefined horizontal dock axis")
    return axis / np.linalg.norm(axis)


def privileged(base, goal, axis):
    return np.r_[pose_log(local_pose(base, goal)), rotation(base[3:]).inv().apply(axis)]


def label(plan):
    t = np.r_[np.arange(0, plan.duration - 1e-9, 0.03), plan.duration]
    local = plan.sample_local(t)
    compact = encode_b2(plan)
    decoded = B2.decode(compact, plan.start)
    np.testing.assert_allclose(decoded.sample_local(t), local, atol=1e-8, rtol=0)
    return compact, SPLINE.fit(t, local)


def split_rows(count, seed, val, test):
    if count < 3 or not (val > 0 and test > 0 and val + test < 1):
        raise ValueError(
            "need at least 3 samples and positive validation and test fractions"
        )
    v, t = max(1, round(count * val)), max(1, round(count * test))
    if v + t >= count:
        raise ValueError("empty training split")
    groups = np.full(count, "train")
    order = np.random.default_rng(seed).permutation(count)
    groups[order[:v]], groups[order[v : v + t]] = "val", "test"
    return groups


def collect(c, folder, sampling, groups, rank, world, max_attempts, beams=None):
    initial = c._readback()
    goal, target = initial["goal_world"][0], initial["target_world"][0]
    axis = dock_axis(initial["grasp_world"][0])
    planner = ExpertPlanner()
    with (folder / "rejected.jsonl").open("w") as rejected:
        for number, (rows, slots) in enumerate(
            partitions(len(groups), rank, world, c.n)
        ):
            ids = [f"s{sampling.seed}-{i:09d}" for i in rows]
            names = ids + [f"pad-{j}" for j in range(len(slots) - len(rows))]
            # Keep the final camera batch intact. Retry only rejected initial states.
            attempts = dict.fromkeys(rows, 0)
            while True:
                pairs = [
                    sampling.sample(i, attempts[i], goal, axis, target) for i in slots
                ]
                base, targets = map(np.stack, zip(*pairs))
                options = {"with_depth": True} if beams else {}
                batch = c.capture(names, base, targets, **options).prefix(len(rows))
                if tuple(ids) != batch.sample_id:
                    raise RuntimeError("camera returned different sample IDs")
                truth = batch.truth
                records = []
                for j, i in enumerate(rows):
                    start = truth["base_world"][j]
                    end = truth["goal_world"][j]
                    n = dock_axis(truth["grasp_world"][j])
                    result = planner.plan(start, end, Constraints(axis=tuple(n)))
                    if not result.feasible:
                        rejected.write(
                            json.dumps(
                                dict(
                                    sample_id=ids[j],
                                    attempt=attempts[i],
                                    reason=result.reason,
                                    base=start.tolist(),
                                    target=truth["target_world"][j].tolist(),
                                )
                            )
                            + "\n"
                        )
                        attempts[i] += 1
                        if attempts[i] >= max_attempts:
                            raise RuntimeError(
                                f"{ids[j]} exhausted attempts: {result.reason}"
                            )
                        continue
                    compact, spline = label(result.trajectory)
                    row = batch.metadata["rows"][j]
                    if (
                        row["sample_id"] != ids[j]
                        or row["sha256"] != sha256(batch.rgb[j].tobytes()).hexdigest()
                    ):
                        raise RuntimeError("image/manifest mismatch")
                    row.update(attempt=attempts[i], expert=result.metadata)
                    records.append(
                        dict(
                            sample_id=ids[j],
                            source=i,
                            split=groups[i],
                            shard=f"{folder.name}/batch_{number:06d}",
                            slot=j,
                            sha256=row["sha256"],
                            self_state=start,
                            target_world=truth["target_world"][j],
                            goal_world=end,
                            axis_world=n,
                            privileged_state=privileged(start, end, n),
                            b2=compact,
                            brake_spline=spline,
                        )
                    )
                if len(records) == len(rows):
                    break
            directory = folder / f"batch_{number:06d}"
            if beams:
                save_scan(batch, folder, number, rows, beams)
            batch.save(directory)
            np.savez(
                directory / "labels.npz",
                **{k: np.stack([r[k] for r in records]) for k in records[0]},
            )
            if number % 10 == 0:
                print(
                    f"rank {rank} saved batch {number} through sample {rows[-1]}",
                    flush=True,
                )


def finalize(out, sampling, groups, size, beams=None):
    parts = []
    for path in sorted(out.glob("rank_*/batch_*/labels.npz")):
        with np.load(path, allow_pickle=False) as z:
            part = dict(z)
        with np.load(path.parent / "truth.npz", allow_pickle=False) as truth:
            for key, field in (
                ("sample_id", "sample_id"),
                ("self_state", "base_world"),
                ("goal_world", "goal_world"),
                ("target_world", "target_world"),
            ):
                np.testing.assert_array_equal(part[key], truth[field])
        parts.append(part)
    order = np.argsort(np.concatenate([p["source"] for p in parts]))
    index = {k: np.concatenate([p[k] for p in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(index["source"], np.arange(len(groups)))
    np.testing.assert_array_equal(index["split"], groups)
    if len(np.unique(index["sample_id"])) != len(groups) or len(
        np.unique(index["privileged_state"].round(5), axis=0)
    ) != len(groups):
        raise ValueError("duplicate ID or relative initial pose")
    np.savez(out / "index.npz", **index)
    header = dict(
        version=SCHEMA,
        expert=VERSION,
        sampling=asdict(sampling),
        size=size,
        count=len(groups),
        splits={k: int((groups == k).sum()) for k in ("train", "val", "test")},
        geometry_verified=False,
        spline_count=SPLINE.count,
    )
    if beams:
        merge_ranges(out, out, beams)
    write_json(out / "dataset.json", header)
    print(header, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--size", type=int, default=336)
    p.add_argument("--envs-per-gpu", type=int, default=8)
    p.add_argument("--max-attempts", type=int, default=10)
    p.add_argument("--seed", type=int, default=Sampling.seed)
    for name in ("axial", "fraction", "angle"):
        p.add_argument(
            "--" + name,
            type=float,
            nargs=2,
            default=getattr(Sampling, name),
            metavar=("MIN", "MAX"),
        )
    p.add_argument("--shift", type=float, default=Sampling.shift)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--with-range", action="store_true")
    beam_args(p)
    args = p.parse_args()
    beams = beams_from(args, args.size) if args.with_range else None
    if args.envs_per_gpu < 1 or args.size < 36 or args.max_attempts < 1:
        p.error("need positive envs and attempts, size >= 36")
    sampling = Sampling(args.seed, args.axial, args.fraction, args.angle, args.shift)
    groups = split_rows(args.count, args.seed, args.val, args.test)
    with worker(args.out) as w:
        c = w.collector(args.envs_per_gpu, args.size)
        collect(
            c, w.folder, sampling, groups, w.rank, w.world, args.max_attempts, beams
        )
        w.sync()
        if w.rank == 0:
            finalize(args.out, sampling, groups, args.size, beams)


if __name__ == "__main__":
    main()
