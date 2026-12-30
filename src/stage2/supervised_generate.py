"""Generate single-exposure TCP waypoints without running the controller by default."""

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from stage1.vision.runtime import worker, write_json
from stage2.expert import random_deltas


def split_rows(count, seed, val, test):
    if count < 3 or not (val > 0 and test > 0 and val + test < 1):
        raise ValueError(
            "need at least three samples and positive validation/test fractions"
        )
    v, t = max(1, round(count * val)), max(1, round(count * test))
    if v + t >= count:
        raise ValueError("empty training split")
    groups = np.full(count, "train")
    order = np.random.default_rng(seed).permutation(count)
    groups[order[:v]], groups[order[v : v + t]] = "val", "test"
    return groups


def collect(w, args, groups):
    import torch
    from stage2.supervised_data import LABEL_DIM
    from stage2.scene import HandoffScene

    if args.verify_execution:
        from stage2.planning import plan
        from stage2.execution import execute, score
    else:
        from stage2.planning import plan_waypoints as plan

    n = min(args.envs_per_gpu, (args.count + w.world - 1) // w.world)
    if w.rank == 0:
        mode = (
            "full controller rollout"
            if args.verify_execution
            else "static waypoints only"
        )
        print(f"Stage 2 generation: {mode}, {w.world} x {n} environments", flush=True)
    scene = HandoffScene(w, n, args.size, args.renderer)
    queue = deque((i, 0) for i in range(w.rank, args.count, w.world))
    serial = 0
    with torch.no_grad(), (w.folder / "rejected.jsonl").open("w") as rejected:
        while queue:
            batch = [queue.popleft() for _ in range(min(n, len(queue)))]
            slots = batch + [batch[-1]] * (n - len(batch))
            delta = np.stack(
                [
                    random_deltas(
                        1,
                        np.random.SeedSequence([args.seed, i, a])
                        .generate_state(1, dtype=np.uint64)[0]
                        .item(),
                        args.mean_cm / 100,
                        args.rot_std_mrad / 1000,
                    )[0]
                    for i, a in slots
                ]
            )
            before = scene.task.gsim.scene.t
            rgb, truth = scene.capture(delta)
            paths = plan(scene.task, truth, adaptive=not args.fixed_standoff)
            if scene.task.gsim.scene.t != before:
                raise RuntimeError("simulation advanced during static label generation")
            metrics = {}
            if args.verify_execution:
                metrics = score(paths, execute(scene.task, truth, paths))
            verified = metrics.get("success", np.zeros(n, bool))
            ok = verified if args.verify_execution else paths["valid"]
            kept = []
            for j, (i, a) in enumerate(batch):
                if not ok[j]:
                    rejected.write(
                        json.dumps(
                            dict(
                                source=i,
                                attempt=a,
                                split=str(groups[i]),
                                delta=delta[j].tolist(),
                                ik=bool(paths["ik"][j].all()),
                                jump_rad=float(paths["jump"][j]),
                                bounded=bool(paths["bounded"][j]),
                                collision=bool(paths["collision"][j]),
                                valid=bool(paths["valid"][j]),
                                contact=(
                                    bool(metrics["contact"][j]) if metrics else None
                                ),
                            )
                        )
                        + "\n"
                    )
                    # Keep the original test distribution, including unreachable poses.
                    if groups[i] != "test":
                        if a + 1 >= args.max_attempts:
                            raise RuntimeError(f"sample {i} exhausted attempts")
                        queue.append((i, a + 1))
                        continue
                kept.append(j)
            if not kept:
                continue
            folder = w.folder / f"batch_{serial:06d}"
            folder.mkdir()
            rows = np.array([batch[j][0] for j in kept])
            ids = np.array([f"s2-{args.seed}-{i:09d}" for i in rows])
            images = rgb[kept]
            np.save(folder / "rgb.npy", images, allow_pickle=False)
            np.savez(
                folder / "labels.npz",
                source=rows,
                sample_id=ids,
                split=groups[rows],
                attempt=np.array([batch[j][1] for j in kept]),
                shard=np.full(len(rows), str(folder.relative_to(w.out))),
                slot=np.arange(len(rows)),
                sha256=[sha256(x.tobytes()).hexdigest() for x in images],
                labels=paths["labels"][kept]
                .reshape(len(rows), LABEL_DIM)
                .astype(np.float32),
                initial_tcp=truth["tcp"][kept],
                delta=delta[kept],
                grasp=truth["grasp"][kept],
                standoff_mm=paths["standoff"][kept] * 1000,
                verified=verified[kept],
                valid=paths["valid"][kept],
            )
            np.savez_compressed(
                folder / "truth.npz",
                sample_id=ids,
                **{k: (v if k == "tool" else v[kept]) for k, v in truth.items()},
                **{
                    k: paths[k][kept]
                    for k in (
                        "tcp_world",
                        "joints",
                        "jump",
                        "bounded",
                        "residual",
                        "collision",
                        "ik",
                    )
                },
                **({"times": paths["times"][kept]} if args.verify_execution else {}),
                **{f"m2_{k}": v[kept] for k, v in metrics.items()},
            )
            if serial % 10 == 0:
                print(
                    f"rank {w.rank} batch {serial} remaining {len(queue)}", flush=True
                )
            serial += 1


def finalize(args, groups):
    from stage2.supervised_data import SCHEMA, POINTS, LABEL_DIM

    parts = []
    for path in sorted(args.out.glob("rank_*/batch_*/labels.npz")):
        with np.load(path, allow_pickle=False) as data:
            part = dict(data)
        if not (path.parent / "rgb.npy").is_file():
            raise FileNotFoundError(path.parent / "rgb.npy")
        with np.load(path.parent / "truth.npz", allow_pickle=False) as truth:
            np.testing.assert_array_equal(part["sample_id"], truth["sample_id"])
            np.testing.assert_array_equal(part["initial_tcp"], truth["tcp"])
            if args.verify_execution:
                np.testing.assert_array_equal(part["verified"], truth["m2_success"])
        parts.append(part)
    order = np.argsort(np.concatenate([x["source"] for x in parts]))
    index = {k: np.concatenate([x[k] for x in parts])[order] for k in parts[0]}
    np.testing.assert_array_equal(index["source"], np.arange(args.count))
    np.testing.assert_array_equal(index["split"], groups)
    if len(np.unique(index["delta"], axis=0)) != args.count:
        raise ValueError("duplicate handoffs")
    ok = index["verified"] if args.verify_execution else index["valid"]
    if not ok[groups != "test"].all() or index["attempt"][groups == "test"].any():
        raise ValueError("invalid filtering or replacement of test cases")
    np.savez(args.out / "index.npz", **index)
    header = dict(
        version=SCHEMA,
        points=POINTS,
        label_dim=LABEL_DIM,
        size=args.size,
        count=args.count,
        seed=args.seed,
        renderer=args.renderer,
        mean_cm=args.mean_cm,
        rot_std_mrad=args.rot_std_mrad,
        verify_execution=args.verify_execution,
        expert_check="execution" if args.verify_execution else "static_waypoints",
        adaptive_standoff=not args.fixed_standoff,
        splits={name: int((groups == name).sum()) for name in ("train", "val", "test")},
        replacements=int(index["attempt"].sum()),
        test_expert_pass=int(ok[groups == "test"].sum()),
        verified=int(index["verified"].sum()),
        label_frame="initial_tcp",
        units=["m", "rad"],
    )
    write_json(args.out / "dataset.json", header)
    print(header, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--size", type=int, default=336)
    p.add_argument("--envs-per-gpu", "--envs-per-batch", type=int, default=16)
    p.add_argument("--renderer", choices=("madrona", "rasterizer"), default="madrona")
    p.add_argument("--mean-cm", type=float, default=6.0)
    p.add_argument("--rot-std-mrad", type=float, default=1.7)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--max-attempts", type=int, default=10)
    p.add_argument(
        "--verify-execution",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="opt in to dense interpolation and physics rollout for every sample",
    )
    p.add_argument("--fixed-standoff", action="store_true")
    args = p.parse_args()
    if (
        args.seed < 0
        or args.size < 36
        or min(args.envs_per_gpu, args.max_attempts) < 1
        or not (0 < args.mean_cm < np.inf and 0 <= args.rot_std_mrad < np.inf)
    ):
        p.error("invalid sampling or batch settings")
    groups = split_rows(args.count, args.seed, args.val, args.test)
    with worker(args.out) as w:
        collect(w, args, groups)
        w.sync()
        if w.rank == 0:
            finalize(args, groups)


if __name__ == "__main__":
    main()
