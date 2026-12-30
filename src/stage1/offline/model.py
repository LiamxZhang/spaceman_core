"""Privileged state baseline, reusable trajectory head and differentiable losses."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class StateEncoder(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer("mean", state.mean(0))
        self.register_buffer("scale", state.std(0, unbiased=False).clamp_min(1e-5))
        self.layers = nn.Sequential(
            nn.Linear(state.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU()
        )

    def forward(self, obs):
        return self.layers((obs["privileged_state"] - self.mean) / self.scale)


class Predictor(nn.Module):
    """Any obs encoder can provide a [batch, features] tensor to this head."""

    def __init__(self, encoder, features, params):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(features, 128), nn.SiLU(), nn.Linear(128, params.shape[1])
        )
        self.register_buffer("center", params.mean(0))
        self.register_buffer("scale", params.std(0, unbiased=False).clamp_min(1e-5))

    def forward(self, obs):
        return self.center + self.scale * self.head(self.encoder(obs))


def quaternion(phi):
    half = torch.linalg.vector_norm(phi, dim=-1, keepdim=True) * 0.5
    return torch.cat([half.cos(), 0.5 * torch.sinc(half / torch.pi) * phi], -1)


def pose_error(pred, target):
    pos = F.smooth_l1_loss(
        pred[..., :3] / 0.1, target[..., :3] / 0.1, reduction="none"
    ).mean(-1)
    a, b = quaternion(pred[..., 3:]), quaternion(target[..., 3:])
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    angle = 4 * torch.atan2(
        torch.linalg.vector_norm(a - b, dim=-1), torch.linalg.vector_norm(a + b, dim=-1)
    )
    return pos + (angle / 0.1).square()


class TrajectoryLoss(nn.Module):
    """Supervise fitted parameters, duration and decoded pose(s) in F."""

    def __init__(self, codec, scale):
        super().__init__()
        self.register_buffer("scale", scale.clone())
        self.analytic = codec.kind in ("analytic", "b2")
        if not self.analytic:
            self.register_buffer(
                "basis",
                torch.tensor(codec.basis(np.linspace(0, 1, 65)), dtype=scale.dtype),
            )

    def poses(self, y):
        if self.analytic:
            # Terminal pose is exact for all valid delay and brake parameters.
            return torch.cat((y[:, :3] + y[:, 3:6], y[:, 6:9]), 1)[:, None, :]
        return self.basis @ y[:, :-1].reshape(len(y), -1, 6)

    def forward(self, pred, target):
        residual = (pred - target) / self.scale
        error = pose_error(self.poses(pred), self.poses(target))
        return (
            residual[:, :-1].square().mean()
            + residual[:, -1].square().mean()
            + error.mean()
            + error[:, -1].mean()
        )
