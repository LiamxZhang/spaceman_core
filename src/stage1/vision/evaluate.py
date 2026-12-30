"""Predict held-out trajectories from disk or freshly rendered Genesis scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage1.capture.server import partitions
from .runtime import worker, write_json
from .metrics import prediction, execution, summarize
from .ranging import check_options, noise_args, noise_from, model_grid


def evaluate(w, args):
    import torch
    from torch.utils.data import DataLoader
    from .data import Samples
    from .network import load

    model, mode, codec, size = load(args.checkpoint, w.device)
    check_options(args, mode)
    ranging = model.ranging
    if ranging:
        ranging = dict(ranging, noise=noise_from(args, ranging["noise"]))
    ranges = getattr(args, "ranges", None)
    if args.closed_loop and ranges:
        raise ValueError("closed loop takes fresh measurements, omit --ranges")
    dataset = Samples(
        args.data,
        "test",
        mode,
        codec.kind,
        ranges=ranges,
        ranging=ranging,
        live=args.closed_loop,
    )
    if size != dataset.size:
        raise ValueError("checkpoint resolution differs from dataset")
    count = min(len(dataset), args.limit or len(dataset))
    with np.load(args.data / "index.npz", allow_pickle=False) as index:
        data = {
            k: index[k][dataset.rows[:count]]
            for k in (
                "sample_id",
                "self_state",
                "goal_world",
                "axis_world",
                "target_world",
                "sha256",
                "b2",
            )
        }
    if args.closed_loop:
        from .closed_loop import expose, replay
        from .settling import settings, settling

        collector = w.collector(args.envs_per_gpu, size)
        config = settings(collector.task)
        window = config["periods"] * config["ticks_per_period"]
        batch_size = collector.n
    else:
        batch_size = args.batch
        loader = iter(
            DataLoader(
                dataset, batch_size=batch_size, sampler=range(w.rank, count, w.world)
            )
        )
    records = []
    with (w.folder / "results.jsonl").open("w") as log:
        for number, (rows, slots) in enumerate(
            partitions(count, w.rank, w.world, batch_size)
        ):
            ids = data["sample_id"][rows].tolist()
            if args.closed_loop:
                names = ids + [f"pad-{j}" for j in range(len(slots) - len(rows))]
                obs, base, goal, axis, hashes = expose(
                    collector, names, data, slots, mode, ranging
                )
            else:
                obs, _ = next(loader)
                base, goal, axis = [
                    data[k][rows] for k in ("self_state", "goal_world", "axis_world")
                ]
            with torch.no_grad():
                params = (
                    model({k: v.to(w.device) for k, v in obs.items()})[: len(rows)]
                    .cpu()
                    .numpy()
                )
            batch, trajectories = [], []
            for j, i in enumerate(rows):
                record = dict(sample_id=ids[j])
                if mode == "fusion_geo":
                    record["range_hits"] = int(obs["geometry"][j, -2].item())
                    record["range_beams"] = model_grid(ranging) ** 2
                elif ranging:
                    mask = obs["ranging"][j, 1]
                    record["range_hits"] = int(mask.sum().item())
                    record["range_beams"] = mask.numel()
                if args.closed_loop:
                    record.update(
                        rgb_sha256=hashes[j],
                        same_rgb=bool(hashes[j] == data["sha256"][i]),
                    )
                try:
                    with np.errstate(over="raise", divide="raise", invalid="raise"):
                        tr = codec.decode(params[j], base[j])
                        record.update(prediction(tr, data["b2"][i], goal[j], axis[j]))
                    record["params"] = params[j].tolist()
                except (ValueError, FloatingPointError, OverflowError) as e:
                    record["invalid"] = str(e)
                    tr = None
                trajectories.append(tr)
                batch.append(record)
            if args.closed_loop and any(tr is not None for tr in trajectories):
                *trace, readings = replay(collector.task, trajectories)
                directions = collector.task.base_to_target_dir_nominal.cpu().numpy()
                tail = trace[0][-window - 1 :]
                valid = [j for j, tr in enumerate(trajectories) if tr is not None]
                stops = np.stack(
                    [
                        tr.sample([tr.duration])[0]
                        for tr in trajectories
                        if tr is not None
                    ]
                )
                np.savez_compressed(
                    w.folder / f"settling_{number:06d}.npz",
                    sample_id=np.asarray(ids)[valid],
                    root=tail[:, valid],
                    task=readings[:, valid],
                    axis=directions[valid],
                    stop=stops,
                    duration_s=np.array([trajectories[j].duration for j in valid]),
                )
                for j, stop in zip(valid, stops):
                    tr = trajectories[j]
                    batch[j].update(
                        execution(tr, [x[:, j] for x in trace], goal[j], axis[j])
                    )
                    score = settling(
                        stop,
                        tr.duration,
                        tail[:, j],
                        readings[:, j],
                        directions[j],
                        config,
                    )
                    score["settled_not_arrived"] = (
                        score["settled"] and not batch[j]["task"]["final_success"]
                    )
                    score["position_only_miss"] = (
                        score["speed_pass"]
                        and score["goal_attitude_pass"]
                        and not score["goal_pose_pass"]
                        and not batch[j]["task"]["failure"]
                    )
                    batch[j]["settling"] = score
            for record in batch:
                log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(
                f"rank {w.rank} finished batch {number} ({len(batch)} samples)",
                flush=True,
            )
    w.sync()
    if w.rank == 0:
        for path in sorted(w.out.glob("rank_*/results.jsonl")):
            with path.open() as f:
                records.extend(json.loads(s) for s in f)
        if sorted(r["sample_id"] for r in records) != sorted(data["sample_id"]):
            raise RuntimeError("incomplete or duplicate test results")
        report = summarize(records)
        if args.closed_loop:
            report["settling_config"] = config
        if ranging:
            hits = [r["range_hits"] for r in records]
            report.update(
                ranging=ranging,
                range_coverage=dict(
                    source="live" if args.closed_loop else str(ranges or args.data),
                    empty_frames=hits.count(0),
                    mean_hits=sum(hits) / len(hits),
                    beam_hit_rate=sum(hits) / sum(r["range_beams"] for r in records),
                ),
            )
        report.update(
            mode=mode,
            kind=codec.kind,
            size=size,
            closed_loop=args.closed_loop,
            checkpoint=str(args.checkpoint),
            data=str(args.data),
        )
        write_json(w.out / "summary.json", report)
        print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--envs-per-gpu", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--closed-loop", action="store_true")
    noise_args(p)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if min(args.batch, args.envs_per_gpu) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        p.error("require positive batch, envs and limit")
    if args.closed_loop and args.device != "cuda":
        p.error("closed loop requires GPU BatchRenderer")
    with worker(args.out, args.device) as w:
        evaluate(w, args)


if __name__ == "__main__":
    main()
