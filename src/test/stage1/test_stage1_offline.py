"""Self-contained tests. No simulator, expert or historical artifacts required."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from stage1.offline.data import TrajectoryDataset, synthetic, write_debug
from stage1.offline.model import TrajectoryLoss
from stage1.offline.train import load_checkpoint, state_model, train
from stage1.offline.trajectory import Codec, local_pose, pose_log, rotation

START = np.r_[
    [9.0, 2.0, -4.0], Rotation.from_rotvec([-0.3, 0.2, 0.6]).as_quat(scalar_first=True)
]
KINDS = ["waypoints", "spline", "brake_spline", "analytic"]


@pytest.mark.parametrize("kind", KINDS)
def test_player_contract_and_stop(kind):
    codec = Codec(kind)
    if kind == "analytic":
        params = np.r_[
            [-8.0, 0, 0], [0, 1.0, -0.7], [0.1, 0.2, 0.3], 1.9, 0.8, np.log(25.0)
        ]
    else:
        _, _, _, t, pose = next(synthetic(1, 1))
        pose[::2, 3:] *= -1
        params = codec.fit(t, pose)
    tr = codec.decode(params, START, timestamp=3.1)
    assert params.shape == (codec.dim,) and tr.timestamp == 3.1
    ticks = np.arange(9001) * 0.003
    ref = tr.sample(ticks)
    np.testing.assert_allclose(tr.sample(0), START, atol=1e-12)
    np.testing.assert_allclose(tr.sample(0.003), ref[1])
    np.testing.assert_allclose(tr.sample(tr.duration), ref[-1])
    np.testing.assert_allclose(
        local_pose(START, ref), tr.sample_local(ticks), atol=1e-12
    )
    assert (np.sum(ref[1:, 3:] * ref[:-1, 3:], axis=1) > 0).all()
    end = tr.kinematics([0, tr.duration, 27])
    for key in ("v", "omega"):
        np.testing.assert_allclose(end[key], 0, atol=1e-12)
    if kind in ("spline", "brake_spline"):
        np.testing.assert_allclose(tr.kinematics(tr.duration - 1e-8)["a"], 0, atol=1e-6)
    if kind == "analytic":
        t = np.r_[np.arange(0, tr.duration - 0.01, 0.03), tr.duration]
        np.testing.assert_allclose(codec.fit(t, tr.sample_local(t)), params, atol=1e-8)
    for bad in (-0.01, np.nan, [[1.0]]):
        with pytest.raises(ValueError):
            tr.sample(bad)


def test_body_derivatives_noncommuting():
    codec = Codec("spline")
    params = np.random.default_rng(8).normal(0, 0.1, codec.dim)
    params[-1] = np.log(23)
    tr = codec.decode(params, START)
    dt = 1e-4
    for t in (0.001, 3.6, 10.4):
        state = tr.kinematics(t + dt * np.arange(-1, 2))
        r = rotation(state["ref"][:, 3:])
        omega = (r[0].inv() * r[2]).as_rotvec() / (2 * dt)
        np.testing.assert_allclose(omega, state["omega"][1], atol=1e-8)
        for key, dkey in [("v", "a"), ("omega", "alpha")]:
            deriv = (state[key][2] - state[key][0]) / (2 * dt)
            np.testing.assert_allclose(deriv, state[dkey][1], atol=1e-8)


@pytest.mark.parametrize("kind", KINDS)
def test_gradients_and_numpy_decode(kind):
    codec = Codec(kind, 16)
    torch.manual_seed(19)
    goal = torch.rand(5, codec.dim) * 0.2
    goal[:, -1] += np.log(24.0)
    state = torch.randn(5, 9)
    model = state_model(state, goal)
    pred = model({"privileged_state": state})
    loss = TrajectoryLoss(codec, model.scale)
    loss(pred, goal).backward()
    for param in model.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    decoded = loss.poses(goal)[0].numpy()
    tr = codec.decode(goal[0].numpy(), START)
    t = tr.duration if kind == "analytic" else np.linspace(0, tr.duration, 65)
    np.testing.assert_allclose(
        decoded, pose_log(tr.sample_local(np.atleast_1d(t))), atol=1e-6
    )


def test_shard_splits_and_checkpoint(tmp_path):
    path = tmp_path / "data.npz"
    write_debug(path, synthetic(6, 7))
    codec = Codec("spline")
    with np.load(path) as data:
        fields = dict(data)
    fields["split"][-1] = "val"
    fields["eligible"][0] = False
    np.savez(path, **fields)
    dataset = TrajectoryDataset(path, codec)
    assert len(dataset) == 4 and len(TrajectoryDataset(path, codec, "val")) == 1
    report = train(path, tmp_path, codec, epochs=25)
    assert report["train"]["loss"] < report["initial"]["loss"]
    model, loaded = load_checkpoint(tmp_path / "state.pt")
    assert codec == loaded
    torch.testing.assert_close(model.encoder.mean, dataset.state.mean(0))
    assert model(dataset[0]["obs"]).shape == (codec.dim,)
    fields["parent_id"][-1] = fields["parent_id"][1]
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="parent"):
        TrajectoryDataset(path, codec)


def test_invalid_inputs():
    codec = Codec("spline")
    _, _, _, t, pose = next(synthetic(1, 7))
    t[2] = t[1]
    with pytest.raises(ValueError):
        codec.fit(t, pose)
    with pytest.raises(ValueError):
        codec.decode(np.full(codec.dim, np.nan), START)
    with pytest.raises(ValueError):
        Codec("analytic").decode(np.zeros(12), START)
