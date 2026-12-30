"""Score predicted local poses from disk or execute them after a fresh wrist exposure."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage1.capture.server import partitions
from stage1.vision.runtime import worker, write_json


def errors(pred, target):
    delta = pred[..., :3] - target[..., :3]
    distance = np.linalg.norm(delta, axis=-1) * 1000
    a, b = (Rotation.from_rotvec(z[..., 3:].reshape(-1, 3)) for z in (pred, target))
    degrees = np.rad2deg((a.inv() * b).magnitude()).reshape(len(pred), 12)
    end = distance[:, -1]
    return dict(
        path_rmse_mm=np.sqrt(np.mean(distance**2, axis=1)),
        endpoint_mm=end,
        endpoint_deg=degrees[:, -1],
        path_mean_deg=degrees.mean(1),
        within_5mm=end <= 5,
        within_10mm=end <= 10,
        within_25mm=end <= 25,
        endpoint_pose_pass=(end <= 25) & (degrees[:, -1] <= 15),
    )


def summarize(rows):
    summary = {"count": len(rows)}
    for k, v in rows[0].items():
        if isinstance(v, bool):
            hits = sum(r[k] for r in rows)
            summary[k] = dict(count=hits, rate=hits / len(rows))
        elif isinstance(v, float):
            values = np.array([r[k] for r in rows])
            summary[k] = dict(
                mean=float(values.mean()),
                median=float(np.median(values)),
                p95=float(np.percentile(values, 95)),
                max=float(values.max()),
            )
    return summary


def evaluate(w, args):
    import torch
    from torch.utils.data import DataLoader
    from stage2.supervised_data import Samples
    from stage2.supervised_model import load

    dataset = Samples(args.data, args.split)
    net, _ = load(args.checkpoint, w.device)
    if net.size != dataset.size:
        raise ValueError("checkpoint resolution mismatch")
    count = min(args.limit or len(dataset), len(dataset))
    data = dataset.data
    if args.closed_loop:
        from stage2.scene import HandoffScene
        from stage2.planning import plan_prediction
        from stage2.execution import execute, score

        size = min(args.envs_per_gpu, (count + w.world - 1) // w.world)
        scene = HandoffScene(w, size, dataset.size, dataset.header["renderer"])
    else:
        size = args.batch
        loader = iter(
            DataLoader(
                dataset,
                batch_size=size,
                num_workers=args.workers,
                sampler=range(w.rank, count, w.world),
            )
        )
    with torch.no_grad(), (w.folder / "results.jsonl").open("w") as log:
        for number, (indices, slots) in enumerate(
            partitions(count, w.rank, w.world, size)
        ):
            n = len(indices)
            if args.closed_loop:
                rgb, truth = scene.capture(data["delta"][slots])
                np.testing.assert_allclose(
                    truth["tcp"], data["initial_tcp"][slots], atol=1e-5, rtol=0
                )
                np.testing.assert_allclose(
                    truth["grasp"], data["grasp"][slots], atol=1e-5, rtol=0
                )
                images = torch.from_numpy(rgb)
            else:
                images, _ = next(loader)
            pred = net.decode(net(images.to(w.device))).cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("checkpoint generated nonfinite TCP labels")
            target = dataset.labels[indices].numpy().reshape(n, 12, 6)
            fields = errors(pred[:n], target)
            fields["expert_valid"] = data["valid"][indices]
            if dataset.header["verify_execution"]:
                fields["expert_verified"] = data["verified"][indices]
            arrays = dict(
                sample_id=data["sample_id"][indices],
                prediction=pred[:n],
                target=target,
                initial_tcp=data["initial_tcp"][indices],
            )
            if args.closed_loop:
                paths = plan_prediction(scene.task, truth["tcp"], truth["tool"], pred)
                trace = execute(scene.task, truth, paths)
                fields.update(
                    score(paths, trace),
                    valid=paths["valid"],
                    collision=paths["collision"],
                    ik_ok=paths["ik"].all(1),
                    same_rgb=np.array(
                        [
                            sha256(x.tobytes()).hexdigest() == data["sha256"][i]
                            for x, i in zip(rgb, indices)
                        ]
                    ),
                )
                arrays.update(
                    tcp_world=paths["tcp_world"][:n],
                    joints=paths["joints"][:n],
                    times=paths["times"][:n],
                    valid=paths["valid"][:n],
                    actual_tcp=trace["tcp"][:, :n],
                    t=trace["t"],
                )
            np.savez_compressed(w.folder / f"predictions_{number:06d}.npz", **arrays)
            for j, key in enumerate(arrays["sample_id"]):
                row = {k: values[j].item() for k, values in fields.items()}
                row["sample_id"] = str(key)
                log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
    w.sync()
    if w.rank == 0:
        rows = [
            json.loads(line)
            for f in sorted(w.out.glob("rank_*/results.jsonl"))
            for line in f.read_text().splitlines()
        ]
        if sorted(x["sample_id"] for x in rows) != sorted(data["sample_id"][:count]):
            raise RuntimeError("missing or duplicated evaluation sample")
        summary = summarize(rows)
        summary.update(
            data=str(args.data),
            checkpoint=str(args.checkpoint),
            split=args.split,
            closed_loop=args.closed_loop,
            expert_check=dataset.header.get(
                "expert_check",
                "execution" if dataset.header["verify_execution"] else "dense_plan",
            ),
        )
        write_json(w.out / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--closed-loop", action="store_true")
    p.add_argument("--envs-per-gpu", type=int, default=16)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if (
        min(args.batch, args.envs_per_gpu) < 1
        or args.workers < 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("invalid batch, limit or worker count")
    if args.closed_loop and args.device != "cuda":
        p.error("use a GPU worker for Genesis replay")
    with worker(args.out, args.device) as w:
        evaluate(w, args)


if __name__ == "__main__":
    main()
