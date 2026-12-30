"""Synthetic interface checks only. No renderer, network, optimizer or physics."""

from contextlib import nullcontext
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from stage2.expert import decode_waypoints, waypoints, errors
from stage2.supervised_generate import split_rows, collect, finalize
from stage2.supervised_data import Samples
from stage2.supervised_evaluate import errors as pose_scores


def test_default_collection_is_static(tmp_path, monkeypatch):
    from stage2 import supervised_generate as generator

    monkeypatch.setattr(sys, "argv", ["generate", "--out", str(tmp_path)])
    monkeypatch.setattr(
        generator,
        "worker",
        lambda out: nullcontext(SimpleNamespace(rank=0, sync=lambda: None)),
    )
    modes = []
    monkeypatch.setattr(
        generator, "collect", lambda w, a, g: modes.append(a.verify_execution)
    )
    monkeypatch.setattr(generator, "finalize", lambda *args: None)
    generator.main()
    assert modes == [False]


def test_prediction_frame_and_metrics():
    initial = np.array([[1.0, 2.0, 3.0, 0.5, 0.5, 0.5, 0.5]])
    tool = np.array([0.002, -0.2, 0.0, 1.0, 0.0, 0.0, 0.0])
    goal = np.array([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    world, local = waypoints(initial, goal, goal, tool, 0.04)
    decoded, distance = decode_waypoints(initial, local, tool)
    np.testing.assert_allclose(distance, 0.04)
    np.testing.assert_allclose(errors(decoded[0], world[0]), 0, atol=1e-12)
    changed = local.copy()
    changed[:, -1, 0] += 0.03
    measured = pose_scores(changed, local)
    np.testing.assert_allclose(measured["endpoint_mm"], 30)
    assert not measured["endpoint_pose_pass"][0]


@pytest.mark.parametrize("verify", [True, False])
def test_sharded_index_and_test_retention(tmp_path, monkeypatch, verify):
    from stage2 import scene, planning, execution

    args = SimpleNamespace(
        out=tmp_path,
        count=11,
        envs_per_gpu=3,
        size=36,
        renderer="madrona",
        seed=51,
        mean_cm=6,
        rot_std_mrad=1.7,
        verify_execution=verify,
        fixed_standoff=False,
        max_attempts=3,
    )
    groups = split_rows(args.count, args.seed, 0.2, 0.2)
    # Force a training retry and a held-out rejection in the same worker's first batch.
    groups[:3] = ["train", "val", "test"]

    class FakeScene:
        def __init__(self, w, n, size, renderer):
            self.task = self
            self.gsim = SimpleNamespace(scene=SimpleNamespace(t=0))
            self.n = n
            self.first = w.rank == 0

        def capture(self, delta):
            n = self.n
            assert delta.shape == (n, 6)
            rgb = np.zeros((n, 3, 36, 36), np.uint8)
            rgb[:, 0, 0, 0] = np.arange(n) + 1
            return rgb, dict(
                tcp=np.ones((n, 7)),
                grasp=np.ones((n, 7)),
                depth=np.arange(n) + 1,
                tool=np.arange(7),
            )

    def fake_plan(task, truth, adaptive):
        n = task.n
        valid = np.ones(n, bool)
        if task.first:
            valid[:2] = False
            task.first = False
        paths = dict(
            valid=valid,
            labels=np.ones((n, 12, 6)),
            ik=np.ones((n, 12), bool),
            collision=~valid,
            standoff=np.full(n, 0.08),
            joints=np.zeros((n, 13, 6)),
            jump=np.zeros(n),
            bounded=np.ones(n, bool),
            tcp_world=np.zeros((n, 12, 7)),
            residual=np.zeros((n, 12, 2)),
        )
        if verify:
            paths["times"] = np.zeros((n, 13))
        return paths

    def unexpected(*args, **kwargs):
        pytest.fail("wrong planner or unexpected controller execution")

    monkeypatch.setattr(scene, "HandoffScene", FakeScene)
    monkeypatch.setattr(planning, "plan", fake_plan if verify else unexpected)
    monkeypatch.setattr(planning, "plan_waypoints", unexpected if verify else fake_plan)
    monkeypatch.setattr(
        execution, "execute", (lambda *a: None) if verify else unexpected
    )
    monkeypatch.setattr(
        execution, "score", lambda p, t: dict(success=p["valid"], contact=~p["valid"])
    )
    for rank in range(2):
        folder = tmp_path / f"rank_{rank:04d}"
        folder.mkdir()
        collect(
            SimpleNamespace(out=tmp_path, rank=rank, world=2, folder=folder),
            args,
            groups,
        )
    finalize(args, groups)
    header = json.loads((tmp_path / "dataset.json").read_text())
    assert header["expert_check"] == ("execution" if verify else "static_waypoints")
    with np.load(tmp_path / "index.npz") as idx:
        assert idx["attempt"][0] == 1 and idx["attempt"][2] == 0
        assert not idx["valid"][2] and idx["verified"].sum() == (10 if verify else 0)
        for i in range(args.count):
            with np.load(tmp_path / idx["shard"][i] / "truth.npz") as data:
                assert data["depth"].shape == data["sample_id"].shape
                assert data["tool"].shape == (7,)
                assert ("times" in data) == verify
                assert ("m2_success" in data) == verify
    for name in ["train", "val", "test"]:
        samples = Samples(tmp_path, name)
        assert len(samples) == (groups == name).sum()
        for i in range(len(samples)):
            image, label = samples[i]
            assert label.shape == (72,)
            assert image.shape == (3, 36, 36)
    if not verify:
        with pytest.raises(ValueError, match="verification"):
            Samples(tmp_path, "train", require_verified=True)
