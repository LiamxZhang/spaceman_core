"""Analytic checks of measured point geometry, noise handling and training statistics."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stage1.capture.checks import project
from stage1.vision.geometry import base_mount, check_mount, SurfaceGeometry, SCHEMA
from stage1.vision.network import GeometryEncoder
from stage1.vision.ranging import Beams, beam_pixels


def config(grid=5):
    return dict(
        geometry_schema=SCHEMA,
        mount=base_mount(),
        center_only=False,
        beams=asdict(Beams(grid, 60, 0.3, 20)),
        camera=dict(
            K=[[40, 0, 42], [0, 40, 42], [0, 0, 1]],
            image_shape=[3, 84, 84],
            clipping_m=[0.1, 20],
        ),
    )


@pytest.mark.parametrize("stride,center", [(1, False), (2, False), (1, True)])
def test_inverse_projection_and_single_hit(stride, center):
    cfg = dict(config(), stride=stride, center_only=center)
    feature = SurfaceGeometry(cfg)
    mount = cfg["mount"]
    u, v, _ = beam_pixels(cfg["camera"], Beams(**cfg["beams"]))
    rows = np.array([2]) if center else np.arange(0, 5, stride)
    frame = SimpleNamespace(
        metadata=cfg["camera"],
        truth=dict(
            camera_pos=np.array([mount["position_offset"]]),
            camera_lookat=np.array([mount["lookat_offset"]]),
            camera_up=np.array([mount["up_offset"]]),
        ),
    )
    for j, i in [(0, -1), (-1, 0)]:
        grid = np.zeros((2, len(rows), len(rows)))
        grid[:, j, i] = [0.5, 1.0]
        f = feature(grid)
        assert f.shape == (22,)
        np.testing.assert_allclose(f[:3], f[3:6])
        np.testing.assert_allclose(
            f[6:], [0, 0, 0, 10, 0, 10, 10, 10, 0, 0, 0, 0, 0, 0, 1, 1]
        )
        assert np.linalg.norm(f[:3] - feature.origin) == pytest.approx(10)
        pixel, z = project(frame, f[None, :3])
        assert z[0] > 0
        np.testing.assert_allclose(
            pixel[0], [u[rows[i]] + 0.5, v[rows[j]] + 0.5], atol=1e-5
        )
        grid[0, j, i] += 0.5 / 20
        assert np.linalg.norm(feature(grid)[:3] - f[:3]) == pytest.approx(0.5, abs=2e-6)


def test_surface_statistics_and_empty_mask():
    transform = SurfaceGeometry(config())
    grid = np.zeros((2, 5, 5))
    grid[0] = 0.99  # Invalid pixels are ignored even if they contain stale values.
    np.testing.assert_array_equal(transform(grid), np.zeros(22))
    grid[:, 0, 1] = [0.4, 1]
    grid[:, 3, 4] = [0.6, 1]
    a, b = transform.origin + transform.rays[[0, 3], [1, 4]] * np.array([[8.0], [12.0]])
    f = transform(grid)
    expected = np.r_[
        (a + b) / 2,
        (a + b) / 2,
        np.abs(a - b),
        10,
        2,
        8,
        12,
        10,
        np.outer(a - b, a - b)[np.triu_indices(3)] / 4,
        2,
        1,
    ]
    np.testing.assert_allclose(f, expected, rtol=1e-6)
    grid[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="invalid range"):
        transform(grid)


def test_normalization_ignores_missing_and_preserves_flag():
    geo = GeometryEncoder()
    x = torch.zeros(3, 22)
    x[0, :21] = 1
    x[1, :21] = 3
    x[:2, 21] = 1
    geo.fit(x)
    z = geo.normalize(x)
    assert (z[0, :21] == -1).all() and (z[1, :21] == 1).all()
    assert (z[:2, -1] == 1).all() and not z[2].any()
    assert torch.isfinite(geo(x)).all()
    with pytest.raises(ValueError, match="training returns"):
        geo.fit(x[2:])


def test_wrong_camera_mount():
    with pytest.raises(ValueError, match="mount"):
        check_mount(
            base_mount(),
            np.array([[1, 2, 3, 1, 0, 0, 0]]),
            dict(camera_pos=np.zeros((1, 3))),
        )
