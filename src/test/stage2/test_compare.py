"""Cached A/B/C comparison tests with synthetic poses. No Genesis or network."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from stage2.expert import compose, decode_waypoints, waypoints, wxyz
from stage2.supervised_compare import load_cases, compare_batch, compare, diagnose


def test_replay_join_and_geometry(tmp_path, monkeypatch):
    import torch
    from stage2 import planning
    from stage2 import scene as scene_module
    from stage2.supervised_data import SCHEMA
    from stage1.vision.runtime import Worker

    n = 3
    initial = np.tile([0.1, 0.2, 0.3, *wxyz(Rotation.from_euler("x", 0.35))], (n, 1))
    tool = np.r_[0.002, -0.2, 0.0004, wxyz(Rotation.from_euler("y", 0.3))]
    reference = np.tile([0.4, 0.6, 0.7, *wxyz(Rotation.from_euler("z", 0.2))], (n, 1))
    grasp = compose(reference, tool)
    world, labels = waypoints(initial, grasp, reference, tool)
    pred = labels.copy()
    pred[:, -1, 0] += 0.003
    pred[:, -1, 3] += 0.01
    pred[0, 2, 1] += 0.02
    b_world, _ = decode_waypoints(initial, pred, tool)
    ids = np.array(["row0", "row1", "row2"])
    np.savez(
        tmp_path / "index.npz",
        sample_id=ids,
        split=["test"] * n,
        delta=np.zeros((n, 6)),
        initial_tcp=initial,
        grasp=grasp,
        labels=labels.reshape(n, -1),
    )
    loop = tmp_path / "loop"
    folder = loop / "rank_0000"
    folder.mkdir(parents=True)
    (loop / "summary.json").write_text(
        json.dumps(dict(count=n, split="test", closed_loop=True, valid={"count": 2}))
    )
    valid = np.array([False, True, True])
    (folder / "results.jsonl").write_text(
        "".join(
            json.dumps(
                dict(
                    sample_id=ids[i],
                    valid=bool(valid[i]),
                    ik_ok=True,
                    collision=False,
                    endpoint_mm=3.0,
                )
            )
            + "\n"
            for i in [1, 0, 2]
        )
    )
    for num, idx in enumerate(([2, 0], [1])):
        np.savez(
            folder / f"predictions_{num}.npz",
            sample_id=ids[idx],
            prediction=pred[idx],
            target=labels[idx],
            tcp_world=b_world[idx],
            valid=valid[idx],
            initial_tcp=initial[idx],
        )
    cases = load_cases(tmp_path, loop)
    np.testing.assert_array_equal(cases["pred"], pred)

    calls = []

    def capture(delta, render):
        assert not render
        return None, dict(tcp=initial, tool=tool, reference=reference, grasp=grasp)

    def solve(task, truth, poses):
        calls.append(poses.copy())
        return np.zeros((n, 13, 6)), np.zeros((n, 12, 2))

    def validate(task, truth, paths):
        deviation = np.zeros(n)
        collision = np.zeros(n, bool)
        if len(calls) == 1:
            deviation[0] = 0.011
        if len(calls) == 3:
            collision[1] = True
        return collision, deviation

    robot = SimpleNamespace(
        get_dofs_limit=lambda _: (torch.full((6,), -2.0), torch.full((6,), 2.0))
    )
    task = SimpleNamespace(
        num_envs=n,
        gsim=SimpleNamespace(scene=SimpleNamespace(t=0)),
        satellite_manipulator=SimpleNamespace(robot=robot, motors_dof=range(6)),
    )
    scene = SimpleNamespace(task=task, capture=capture)
    monkeypatch.setattr(planning, "solve", solve)
    monkeypatch.setattr(planning, "validate", validate)
    monkeypatch.setattr(scene_module, "HandoffScene", lambda *args: scene)
    (tmp_path / "dataset.json").write_text(
        json.dumps(
            dict(
                version=SCHEMA,
                points=12,
                label_dim=72,
                label_frame="initial_tcp",
                size=336,
                renderer="madrona",
                adaptive_standoff=True,
            )
        )
    )
    out = tmp_path / "comparison"
    w = Worker("cpu", 0, 1, out)
    w.folder.mkdir(parents=True)
    compare(w, SimpleNamespace(data=tmp_path, loop=loop, envs_per_gpu=16))
    exceptions = [
        json.loads(line) for line in (out / "exceptions.jsonl").read_text().splitlines()
    ]
    assert [r["sample_id"] for r in exceptions] == ["row0", "row1"]
    b, a, c = calls
    np.testing.assert_allclose(a, world)
    np.testing.assert_allclose(b, b_world)
    np.testing.assert_allclose(c[:, -1], b[:, -1], atol=1e-12)
    np.testing.assert_allclose(c[0], c[1], atol=1e-12)
    assert not np.allclose(c[:, -1], a[:, -1])
    result = json.loads((out / "summary.json").read_text())
    assert result["replay_mismatch"] == []
    assert result["B_fail_C_pass"] == ["row0"]
    assert result["B_pass_C_fail"] == ["row1"]
    assert result["B"]["rejected_by"] == {"deviation": 1}
    assert result["C"]["rejected_by"] == {"collision": 1}
    assert result["A"]["valid"] == 3

    cases["previous"][1]["collision"] = True
    partial = compare_batch(scene, cases, [0, 1, 1], 2, adaptive=True)
    assert len(partial) == 2
    assert partial[1]["replay_mismatch"] == ["collision"]
    (folder / "predictions_2.npz").write_bytes(
        (folder / "predictions_1.npz").read_bytes()
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(tmp_path, loop)


def test_parked_path_does_not_report_artificial_deviation():
    paths = dict(
        valid=[False] * 3,
        ik=np.ones((3, 12), bool),
        jump=[0.1, 0.6, 0.2],
        bounded=[True, True, False],
        collision=[False] * 3,
        deviation=[0.7] * 3,
        standoff=[0.08] * 3,
    )
    paths["ik"][0, 7] = False
    rows = [diagnose(paths, i) for i in range(3)]
    assert rows[0]["ik_failed_points"] == [8]
    assert [r["reasons"] for r in rows] == [["ik"], ["jump"], ["joint_limit"]]
    assert all(r["deviation_mm"] is None for r in rows)
