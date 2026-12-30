"""Check rejected-path reconstruction and video event sampling without Genesis."""

from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from stage2 import supervised_wrist as wrist
from stage2.expert import rotation, wxyz


def test_vertical_keeps_xyz_and_removes_tilt_with_rotated_tool():
    tool = np.r_[0.002, -0.2, 0.0004, wxyz(Rotation.from_euler("y", 0.35))]
    link = Rotation.from_euler("x", [90, 87, -90], degrees=True)
    world = np.random.default_rng(0).normal(size=(3, 12, 7))
    world[:, :, 3:] = wxyz(link * rotation(tool[3:]))[:, None]
    before = world.copy()
    result = wrist.vertical_variant(world, tool)
    np.testing.assert_array_equal(world, before)
    np.testing.assert_array_equal(result[:, :, :3], world[:, :, :3])
    np.testing.assert_allclose(wrist.tilt_deg(wxyz(link)), [0, 3, 180], atol=1e-10)
    for i in range(7, 12):
        aligned = rotation(result[:, i, 3:]) * rotation(tool[3:]).inv()
        np.testing.assert_allclose(wrist.tilt_deg(wxyz(aligned)), 0, atol=1e-10)


def test_jump_replay_and_static_collision(monkeypatch):
    from stage2 import planning

    nodes = np.zeros((2, 13, 6))
    nodes[0, 1:, 0] = 0.516
    nodes[1, 1:, 0] = 1.2
    paths = wrist.references(nodes, -1, 1)
    assert paths["jump"][0] > 0.5 and paths["bounded"].tolist() == [True, False]
    np.testing.assert_allclose(paths["commands"][-1], nodes[:, -1])
    q0 = torch.zeros((2, 6))
    m = SimpleNamespace(
        motors_qs=list(range(6)),
        update_state=lambda: None,
        robot=SimpleNamespace(
            get_qpos=lambda: q0, set_qpos=lambda q, **kw: q0.copy_(q)
        ),
    )

    def contact(task, arm):
        q0.copy_(arm)
        assert arm[1].abs().max() == 0
        return arm[:, 0] > 0.3

    monkeypatch.setattr(planning, "_static_contact", contact)
    monkeypatch.setattr(wrist, "measure", lambda *a: dict(tilt_deg=[3.15, 4.2]))
    monkeypatch.setattr(wrist, "contact_pairs", lambda *a: ["finger / satellite"])
    rows = wrist.inspect_static(
        SimpleNamespace(satellite_manipulator=m),
        dict(tool=None),
        paths,
        np.ones(2, bool),
    )
    assert rows[0]["first_hit"]["tilt_deg"] == 3.15
    assert rows[0]["endpoint_hit"] and rows[0]["jump_rejected"]
    assert not rows[1]["checked"] and rows[1]["endpoint_hit"] is None
    assert not q0.any()


def test_contact_recorded_between_video_frames(tmp_path, monkeypatch):
    frames = [[], []]
    rows = [dict(sample_id=key, first_contact=None) for key in ["one", "two"]]
    rgb = torch.ones(2, 3, 64, 64, dtype=torch.uint8)
    camera = SimpleNamespace(
        prepare_batch_render=lambda **kw: True, render_prepared_batch=lambda **kw: rgb
    )
    task = SimpleNamespace(
        satellite_manipulator=SimpleNamespace(rl_wrist_camera=camera)
    )
    paths = dict(end=np.array([4, 8]), times=np.ones((2, 13)))
    rec = wrist.Recorder(
        task,
        dict(tool=None),
        paths,
        rows,
        [SimpleNamespace(append_data=f.append) for f in frames],
        tmp_path,
        10,
    )
    monkeypatch.setattr(
        wrist,
        "measure",
        lambda *a: dict(
            tilt_deg=[3.2, 3.1],
            attitude_error_deg=[0, 0],
            distance_mm=[2, 3],
            down_mm=[1, 2],
            lateral_mm=[1, 1],
        ),
    )
    monkeypatch.setattr(wrist, "contact_pairs", lambda *a: ["finger / body"])
    for tick in range(9 + wrist.HOLD):
        rec(tick, torch.tensor([True, False]) if tick == 3 else None)
    assert rows[0]["first_contact"]["video_frame"] == 1
    assert rows[1]["first_contact"] is None
    assert len(frames[0]) == len(frames[1]) + 10
    assert (tmp_path / "one_contact.png").exists() and (
        tmp_path / "two_final.png"
    ).exists()
    assert frames[0][0].shape == (624, 512, 3)
