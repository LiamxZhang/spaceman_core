"""Synthetic end-of-replay checks, without Genesis or a trained model."""

from types import SimpleNamespace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from stage1.vision.settling import settings, settling
from stage1.vision.metrics import summarize

BASE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
AXIS = np.array([0.0, 1.0, 0.0])
TASK = SimpleNamespace(
    success_hold_steps=34,
    base_control_decimation=10,
    max_steps=900,
    base_goal_band=0.05,
    base_axial_position_band=0.04,
    base_lateral_position_band=0.03,
    base_attitude_band=0.03,
    base_stop_speed_threshold=0.025,
    base_stop_axial_speed_threshold=0.020,
    base_stop_lateral_speed_threshold=0.010,
    base_stop_angular_speed_threshold=0.010,
)


@pytest.fixture
def window():
    root = np.zeros((341, 13), dtype=np.float32)
    root[:, :7] = BASE
    return root, np.zeros((34, 8), dtype=np.float32)


def score(root, task, duration=25.98):
    return settling(BASE, duration, root, task, AXIS, settings(TASK))


def test_stationary_off_goal_and_aggregate(window):
    root, task = window
    task[:, 4:6] = 0.08
    result = score(root, task)
    assert result["settled"] and result["speed_pass"]
    assert not result["goal_pose_pass"] and not result["goal_axial_pass"]
    assert result["goal_final_axial_mm"] == pytest.approx(80)
    report = summarize([{"invalid": "decode"}, {"settling": result}])
    assert report["settling"]["settled"] == {"count": 1, "rate_all": 0.5}
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "column,key", enumerate(["linear", "axial", "lateral", "angular"])
)
def test_single_speed_violation_even_if_final_stop(window, column, key):
    root, task = window
    task[0, :4] = [0.025, 0.02, 0.01, 0.01]
    assert score(root, task)["settled"]
    task[0, column] += 0.001
    result = score(root, task)
    assert not result["speed_pass"] and not result["settled"]
    assert result["reference_pose_pass"] and not result[key + "_pass"]
    assert result["final_linear_mm_s"] == 0


def test_drift_uses_boundary_and_intermediate_physics_samples(window):
    root, task = window
    root[1, 1] = 0.003
    root[2, 3:7] = Rotation.from_rotvec([0, 0.004, 0]).as_quat(scalar_first=True)
    root[3:, 3:7] *= -1
    root[1, 7:10] = [0.03, -0.04, 0]
    root[1, 10] = 0.02
    result = score(root, task)
    assert result["settled"] and result["net_drift_mm"] == result["net_drift_mrad"] == 0
    assert result["drift_mm"] == pytest.approx(3)
    assert result["drift_mrad"] == pytest.approx(4)
    assert result["physics_max_linear_mm_s"] == pytest.approx(50)
    assert result["physics_max_axial_mm_s"] == pytest.approx(40)
    assert result["physics_max_lateral_mm_s"] == pytest.approx(30)
    assert result["physics_max_angular_mrad_s"] == pytest.approx(20)
    assert not result["physics_speed_pass"]


def test_late_reference_or_wrong_stop(window):
    root, task = window
    late = score(root, task, 25.981)
    assert late["speed_pass"] and not late["settled"]
    root[10, 0] = 0.035
    result = score(root, task)
    assert result["reference_max_lateral_mm"] == pytest.approx(35)
    assert result["goal_pose_pass"] and not result["settled"]
    with pytest.raises(ValueError, match="incomplete"):
        score(root[1:], task)
