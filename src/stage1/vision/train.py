"""Supervised trajectory learning from disk. No simulator or online rollouts."""

import argparse
import json
import math
from pathlib import Path

from .runtime import worker, write_json
from .ranging import RANGE_MODES, noise_args, noise_from, check_options


def train(w, a):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from stage1.offline.model import TrajectoryLoss
    from .data import Samples, CODECS
    from .network import build

    torch.manual_seed(a.seed)
    check_options(a, a.mode)
    ranges = getattr(a, "ranges", None)
    ranging = None
    if a.mode in RANGE_MODES:
        stride = getattr(a, "range_stride", None)
        ranging = dict(
            noise=noise_from(a),
            seed=a.seed,
            center_only=a.center_only,
            stride=1 if stride is None else stride,
        )
        if a.mode == "fusion_geo":
            from .geometry import SCHEMA, base_mount

            ranging.update(geometry_schema=SCHEMA, mount=base_mount())
        else:
            ranging["pool_limit"] = 17
    train_set = Samples(a.data, "train", a.mode, a.kind, ranges=ranges, ranging=ranging)
    val = Samples(
        a.data, "val", a.mode, a.kind, ranges=ranges, ranging=train_set.ranging
    )
    sampler = DistributedSampler(
        train_set, num_replicas=w.world, rank=w.rank, seed=a.seed
    )
    kwargs = dict(
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=w.device.type == "cuda",
        persistent_workers=a.workers > 0,
    )
    loader = DataLoader(train_set, sampler=sampler, **kwargs)
    # Exact disjoint validation rows. Avoid DDP forward collectives for unequal lengths.
    validation = DataLoader(val, sampler=range(w.rank, len(val), w.world), **kwargs)
    states = None
    if a.mode != "rgb":
        states = torch.as_tensor(
            train_set.data["privileged_state" if a.mode == "state" else "self_state"],
            dtype=torch.float32,
        )
    net = build(a.mode, train_set.size, train_set.labels, states, train_set.ranging)
    if a.mode == "fusion_geo" and w.rank == 0:
        # DDP broadcasts these buffers from rank zero at construction.
        net.encoder.geo.fit(train_set.training_geometry())
    net.to(w.device)
    model = net
    if w.world > 1:
        model = DistributedDataParallel(
            net, device_ids=[0] if w.device.type == "cuda" else None
        )
    loss = TrajectoryLoss(CODECS[a.kind], net.scale).to(w.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.epochs)
    config = dict(
        mode=a.mode,
        kind=a.kind,
        size=train_set.size,
        seed=a.seed,
        lr=a.lr,
        batch_per_rank=a.batch,
        world_size=w.world,
        epochs=a.epochs,
        train_n=len(train_set),
        val_n=len(val),
        data=str(a.data),
        ranges=str(ranges or a.data) if ranging else None,
        ranging=train_set.ranging,
    )
    if w.rank == 0:
        write_json(w.out / "config.json", config)

    def epoch(data, update):
        model.train(update)
        stats = torch.zeros(2, device=w.device, dtype=torch.float64)
        with torch.set_grad_enabled(update):
            for obs, label in data:
                obs = {k: x.to(w.device, non_blocking=True) for k, x in obs.items()}
                label = label.to(w.device, non_blocking=True)
                if update:
                    optimizer.zero_grad(set_to_none=True)
                pred = (model if update else net)(obs)
                value = loss(pred, label)
                if update:
                    value.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 10.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                stats[0] += value.detach() * len(label)
                stats[1] += len(label)
        if w.world > 1:
            dist.all_reduce(stats)
        score = (stats[0] / stats[1]).item()
        if not math.isfinite(score):
            raise ValueError("nonfinite loss")
        return score

    best = math.inf
    for step in range(1, a.epochs + 1):
        sampler.set_epoch(step)
        if ranging:
            train_set.epoch.fill_(step)
        row = dict(
            epoch=step,
            lr=optimizer.param_groups[0]["lr"],
            train_loss=epoch(loader, True),
            val_loss=epoch(validation, False),
        )
        scheduler.step()
        if w.rank == 0:
            print(row, flush=True)
            with (w.out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            snapshot = dict(**config, weights=net.state_dict(), metrics=row)
            for name, save in (
                ("best", row["val_loss"] < best),
                ("last", step == a.epochs),
            ):
                if save:
                    temp = w.out / f"{name}.tmp"
                    torch.save(snapshot, temp)
                    temp.replace(w.out / f"{name}.pt")
            best = min(best, row["val_loss"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mode", choices=("state", "rgb", "fusion", *RANGE_MODES), required=True
    )
    noise_args(p, training=True)
    p.add_argument("--kind", choices=("b2", "brake_spline"), default="b2")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32, help="per GPU")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    if min(a.epochs, a.batch) <= 0 or a.workers < 0 or not 0 < a.lr < math.inf:
        p.error("invalid hyperparameters")
    with worker(a.out, a.device) as w:
        train(w, a)


if __name__ == "__main__":
    main()
