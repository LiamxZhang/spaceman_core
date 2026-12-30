"""Predict local trajectory parameters from an explicit observation schema."""

import torch
from torch import nn

from stage1.offline.model import Predictor, StateEncoder
from .data import CODECS, RGB_MODES, SELF_MODES
from .geometry import FEATURES
from .ranging import RANGE_MODES, model_grid


class GeometryEncoder(nn.Module):
    """Standardize continuous features over training returns. Keep validity binary."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(len(FEATURES) - 1))
        self.register_buffer("std", torch.ones(len(FEATURES) - 1))
        self.layers = nn.Sequential(
            nn.Linear(len(FEATURES), 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )

    @torch.no_grad()
    def fit(self, features):
        valid = features[features[:, -1] > 0, :-1]
        if not len(valid) or not torch.isfinite(valid).all():
            raise ValueError("fusion_geo needs finite training returns")
        self.mean.copy_(valid.mean(0))
        std = valid.std(0, unbiased=False)
        self.std.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))

    def normalize(self, features):
        valid = features[:, -1:]
        z = (features[:, :-1] - self.mean) / self.std
        return torch.cat((z * valid, valid), dim=1)

    def forward(self, features):
        return self.layers(self.normalize(features))


class VisualEncoder(nn.Module):
    def __init__(self, mode, size, own, ranging):
        super().__init__()
        self.keys = set()
        self.features = 0
        if mode in RGB_MODES:
            from RL.policies.image_encoders import SimpleCNNEncoder

            self.image = SimpleCNNEncoder((3, size, size), feature_dim=128)
            self.keys.add("rgb")
            self.features += 128
        if mode in SELF_MODES:
            self.keys.add("self_state")
            self.register_buffer("mean", own.mean(0))
            self.register_buffer("std", own.std(0, unbiased=False).clamp_min(1e-5))
            self.vector = nn.Sequential(
                nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU()
            )
            self.features += 64
        if mode == "fusion_geo":
            self.keys.add("geometry")
            self.geo = GeometryEncoder()
            self.features += 32
        elif mode in RANGE_MODES:
            self.keys.add("ranging")
            g = model_grid(ranging)
            # Keep the old layout for existing checkpoints. Bound the projection
            # size on new large grids while preserving sparse local activations.
            side = min(g, ranging.get("pool_limit", g))
            pool = [nn.AdaptiveMaxPool2d(side)] if g > side else []
            # Preserve bearing information by retaining spatial order before projection.
            self.sensor = (
                nn.Sequential(
                    nn.Conv2d(2, 16, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(16, 16, 3, padding=1),
                    nn.SiLU(),
                    *pool,
                    nn.Flatten(),
                    nn.Linear(16 * side * side, 32),
                    nn.SiLU(),
                )
                if g > 1
                else nn.Sequential(nn.Flatten(), nn.Linear(2, 32), nn.SiLU())
            )
            self.features += 32

    def forward(self, obs):
        if obs.keys() != self.keys:
            raise ValueError("observation fields disagree with visual model")
        features = []
        if "rgb" in self.keys:
            features.append(self.image(obs["rgb"].float() / 255.0))
        if "self_state" in self.keys:
            features.append(self.vector((obs["self_state"] - self.mean) / self.std))
        if "ranging" in self.keys:
            features.append(self.sensor(obs["ranging"]))
        if "geometry" in self.keys:
            features.append(self.geo(obs["geometry"]))
        return torch.cat(features, dim=-1)


def build(mode, size, labels, states=None, ranging=None):
    if (mode in RANGE_MODES) != (ranging is not None):
        raise ValueError("model mode and range configuration disagree")
    if mode == "state":
        return Predictor(StateEncoder(states), 128, labels)
    if mode not in RGB_MODES + RANGE_MODES:
        raise ValueError(mode)
    encoder = VisualEncoder(mode, size, states, ranging)
    return Predictor(encoder, encoder.features, labels)


def load(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    mode, size = saved["mode"], saved["size"]
    codec = CODECS[saved["kind"]]
    states = torch.zeros(1, 9 if mode == "state" else 7)
    ranging = saved.get("ranging")
    model = build(mode, size, torch.zeros(1, codec.dim), states, ranging)
    model.load_state_dict(saved["weights"])
    model.ranging = ranging
    return model.to(device).eval(), mode, codec, size
