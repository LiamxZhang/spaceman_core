"""RGB-only Stage 2 trajectory predictor."""

import torch
from torch import nn
from torch.nn import functional as F
from stage1.offline.model import quaternion
from stage2.supervised_data import SCHEMA, POINTS, LABEL_DIM

from RL.policies.image_encoders import SimpleCNNEncoder


class TCPTrajectoryNet(nn.Module):
    def __init__(self, size, mean, scale, feature_dim=128, hidden_dim=256):
        super().__init__()
        self.size = int(size)
        self.encoder = SimpleCNNEncoder(
            (3, self.size, self.size), feature_dim=feature_dim
        )
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, LABEL_DIM),
        )
        self.register_buffer("label_mean", mean.detach().clone().float())
        self.register_buffer(
            "label_scale", scale.detach().clone().float().clamp_min(1e-5)
        )

    def forward(self, rgb):
        if rgb.dtype != torch.float32:
            rgb = rgb.float()
        x = self.encoder(rgb / 255.0)
        return self.label_mean + self.label_scale * self.head(x)

    def decode(self, prediction):
        return prediction.reshape(-1, POINTS, 6)


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved.get("label_frame") != "initial_tcp":
        raise ValueError("incompatible Stage 2 checkpoint")
    model = TCPTrajectoryNet(
        saved["size"],
        saved["label_mean"],
        saved["label_scale"],
        saved.get("feature_dim", 128),
        saved.get("hidden_dim", 256),
    )
    model.load_state_dict(saved["weights"])
    return model.to(device).eval(), saved


def trajectory_loss(pred, target, scale):
    """Pose error with a heavier endpoint, local increments and per-channel regression."""
    normalized = F.smooth_l1_loss((pred - target) / scale, torch.zeros_like(target))
    pred, target = (v.reshape(-1, POINTS, 6) for v in (pred, target))
    p, t = pred[..., :3] / 0.01, target[..., :3] / 0.01
    position = F.smooth_l1_loss(p, t, reduction="none").mean(-1)
    a, b = quaternion(pred[..., 3:]), quaternion(target[..., 3:])
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    angle = 4 * torch.atan2(
        torch.linalg.vector_norm(a - b, dim=-1), torch.linalg.vector_norm(a + b, dim=-1)
    )
    pose = position + (angle / (torch.pi / 36)).square()
    # The shared start is the origin of the exposure TCP frame.
    delta = F.pad(p - t, (0, 0, 1, 0)).diff(dim=1)
    smooth = F.smooth_l1_loss(delta, torch.zeros_like(delta))
    return normalized + pose.mean() + 2 * pose[:, -1].mean() + 0.2 * smooth
