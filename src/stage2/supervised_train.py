"""Train the Stage 2 RGB-to-TCP trajectory model from disk."""

import argparse
import json
import math
from pathlib import Path

from stage1.vision.runtime import worker, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--require-verified", action="store_true")
    args = p.parse_args()
    if (
        args.epochs < 1
        or args.batch < 1
        or args.workers < 0
        or not 0 < args.lr < math.inf
    ):
        p.error("invalid training options")
    with worker(args.out, args.device) as w:
        train(w, args)


def train(w, args):
    import torch
    from torch.utils.data import DataLoader, DistributedSampler
    from stage2.supervised_data import Samples, SCHEMA
    from stage2.supervised_model import TCPTrajectoryNet, trajectory_loss

    rank, world, device = w.rank, w.world, w.device
    torch.manual_seed(args.seed)
    train = Samples(args.data, "train", require_verified=args.require_verified)
    val = Samples(args.data, "val", require_verified=args.require_verified)
    if train.size != val.size:
        raise ValueError("dataset split resolutions differ")
    sampler = (
        DistributedSampler(train, shuffle=True, seed=args.seed) if world > 1 else None
    )
    train_loader = DataLoader(
        train,
        batch_size=args.batch,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val,
        sampler=range(rank, len(val), world),
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    net = TCPTrajectoryNet(train.size, train.mean, train.scale).to(device)
    model = (
        torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[0] if device.type == "cuda" else None
        )
        if world > 1
        else net
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    out = args.out
    config = dict(
        schema=SCHEMA,
        mode="wrist_rgb",
        label_frame="initial_tcp",
        dataset=train.header,
        size=train.size,
        seed=args.seed,
        epochs=args.epochs,
        batch_per_rank=args.batch,
        workers=args.workers,
        lr=args.lr,
        world_size=world,
        train_n=len(train),
        val_n=len(val),
        data=str(args.data),
        require_verified=args.require_verified,
    )
    if rank == 0:
        write_json(out / "config.json", config)
    best = float("inf")

    def epoch(loader, update):
        model.train(update)
        total = torch.zeros(3, device=device, dtype=torch.float64)
        for rgb, labels in loader:
            rgb, labels = (
                rgb.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            if update:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(update):
                pred = (model if update else net)(rgb)
                loss = trajectory_loss(pred, labels, net.label_scale)
            if update:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 10.0, error_if_nonfinite=True
                )
                optimizer.step()
            total[0] += loss.detach() * len(labels)
            total[1] += (
                torch.linalg.vector_norm(
                    pred.detach()[:, -6:-3] - labels[:, -6:-3], dim=-1
                ).sum()
                * 1000
            )
            total[2] += len(labels)
        if world > 1:
            torch.distributed.all_reduce(total)
        if not torch.isfinite(total).all() or total[2] <= 0:
            raise ValueError("nonfinite loss or empty partition")
        return (total[:2] / total[2]).tolist()

    for ep in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        train_loss, train_mm = epoch(train_loader, True)
        val_loss, val_mm = epoch(val_loader, False)
        row = dict(
            epoch=ep,
            lr=optimizer.param_groups[0]["lr"],
            train_loss=train_loss,
            val_loss=val_loss,
            train_endpoint_mm=train_mm,
            val_endpoint_mm=val_mm,
        )
        scheduler.step()
        if rank == 0:
            print(row, flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            for name, save in (
                ("best", row["val_loss"] < best),
                ("last", ep == args.epochs),
            ):
                if save:
                    snapshot = dict(
                        config,
                        weights=net.state_dict(),
                        label_mean=net.label_mean,
                        label_scale=net.label_scale,
                        feature_dim=128,
                        hidden_dim=256,
                        metrics=row,
                    )
                    tmp = out / f"{name}.tmp"
                    torch.save(snapshot, tmp)
                    tmp.replace(out / f"{name}.pt")
            best = min(best, row["val_loss"])


if __name__ == "__main__":
    main()
