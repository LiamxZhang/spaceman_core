"""Train the privileged-state upper bound. All input is an offline NPZ shard."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import TrajectoryDataset
from .model import Predictor, StateEncoder, TrajectoryLoss
from .trajectory import Codec, rotation


def state_model(state, params):
    return Predictor(StateEncoder(state), 128, params)


def load_checkpoint(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    codec = Codec(**obj["codec"])
    model = state_model(torch.zeros(1, 9), torch.zeros(1, codec.dim))
    model.load_state_dict(obj["weights"])
    return model.eval(), codec


@torch.no_grad()
def evaluate(model, dataset, codec, loss):
    """Same physical label times including exact T. Also check independent final hold."""
    model.eval()
    pred = model({"privileged_state": dataset.state})
    stats = dict(n=len(dataset), loss=loss(pred, dataset.params).item(), invalid=0)
    errors = []
    for y, (t, local) in zip(pred.numpy(), dataset.references):
        try:
            tr = codec.decode(y, [0, 0, 0, 1, 0, 0, 0])
        except ValueError:
            stats["invalid"] += 1
            continue
        poses = tr.sample_local(np.r_[t, tr.duration])
        truth = np.vstack([local, local[-1]])
        p = np.linalg.norm(poses[:, :3] - truth[:, :3], axis=1)
        a = (rotation(poses[:, 3:]).inv() * rotation(truth[:, 3:])).magnitude()
        errors.append(
            [
                np.sqrt(np.mean(p[:-1] ** 2)),
                p[:-1].max(),
                a[:-1].max(),
                p[-1],
                a[-1],
                abs(tr.duration - t[-1]),
            ]
        )
    if errors:
        keys = ("rmse_mm", "max_mm", "max_mrad", "end_mm", "end_mrad", "duration_ms")
        stats.update(zip(keys, (1000 * np.max(errors, axis=0)).tolist()))
    return stats


def train(path, out, codec, epochs=800, batch=64, lr=0.003, seed=20261217):
    torch.manual_seed(seed)
    train_set = TrajectoryDataset(path, codec)
    val_set = TrajectoryDataset(path, codec, "val")
    if not len(train_set) or epochs < 1:
        raise ValueError("need eligible train examples and positive epochs")
    loader = DataLoader(train_set, batch_size=batch, shuffle=True)
    model = state_model(train_set.state, train_set.params)
    loss = TrajectoryLoss(codec, model.scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    summary = dict(
        codec=vars(codec),
        seed=seed,
        epochs=epochs,
        batch=batch,
        lr=lr,
        initial=evaluate(model, train_set, codec, loss),
    )
    model.train()
    for _ in range(epochs):
        for item in loader:
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(item["obs"]), item["label"])
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            optimizer.step()
        scheduler.step()
    summary["train"] = evaluate(model, train_set, codec, loss)
    if len(val_set):
        summary["val"] = evaluate(model, val_set, codec, loss)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"codec": vars(codec), "weights": model.state_dict()}, out / "state.pt")
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--kind",
        choices=["waypoints", "spline", "brake_spline", "analytic"],
        default="brake_spline",
    )
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    train(
        args.path,
        args.out,
        Codec(args.kind, args.count),
        args.epochs,
        args.batch,
        args.lr,
        args.seed,
    )
