"""Image geometry, sparse inputs, sensor masks and registration invariants."""

import json

import numpy as np
import pytest

from experiments.packing import (
    cameras,
    planner_latency,
    score_sites,
    seam_study,
    seams,
    sight,
    visual,
    visual_report,
)
from experiments.packing import protocol as p
from experiments.packing import visual_study as study


def test_ray_roundtrip_and_color_centers():
    xyz = np.array([[0.33, -0.13, 0.04], [0.57, -0.18, 0.08], [0.42, 0.2, 0.12]])
    uv = cameras.project(xyz)
    for i, cam in enumerate(uv):
        xy = cameras.backproject(i, cam, xyz[:, 2])
        j = np.arange(len(xyz))
        np.testing.assert_allclose(xy[j, j], xyz[:, :2], atol=1e-12)
    x = np.zeros((4, cameras.SIDE, cameras.SIDE, 3), np.uint8)
    x[:, 45:65, 45:65] = sight.SWATCHES[8][-1]
    x[:, 55, 20:90] = sight.SWATCHES[8][-1]
    x[:, 300:320, 300:320] = sight.SWATCHES[8][1]
    y = seams.cut(x, 8)
    assert y[:, 54, 54].any() and not y[:, 55, 26].any() and x[:, 55, 26].any()
    np.testing.assert_array_equal(x[:, 300:], y[:, 300:])
    z = study.keep(x, "two")
    np.testing.assert_array_equal(x[::2], z[::2])
    assert not z[1::2].any()
    with pytest.raises(ValueError):
        seams.cut(x[1:], 8)


def test_pose_chart_and_units():
    a = np.arange(19, dtype=float)
    z = np.array([[0.425, 0.1, 0.02, 0.5, 1], [0.55, 0, 0.06, 0, -5]])
    x = visual.state(a, z)
    np.testing.assert_array_equal(x[:19], a)
    pos = p.positions(x)
    np.testing.assert_allclose(pos, [[0, 1, 0.2], [1.25, 0, 0.6]])
    assert np.isclose(x[19 + 7], np.cos(0.5))
    with pytest.raises(ValueError):
        visual.state(x, z)
    sites = z[:, :3].copy()
    z[1, 0] += 0.003
    m = visual_report.errors(
        dict(
            estimates=z[None],
            actual=pos[None],
            selected=np.array([1]),
            goal=pos,
            issued_goal=pos + 0.01 * np.eye(2, 3),
            end=x,
        ),
        sites,
    )
    np.testing.assert_allclose(m["chosen"], [3])
    np.testing.assert_allclose(m["goal"], [1, 1])
    np.testing.assert_allclose(m["terminal"], 0, atol=1e-12)


def test_registrations_are_unchanged_and_stream_is_fresh():
    assert len(study.verify()) == len(seam_study.verify()) == 64
    for n in score_sites.SIZES:
        assert len(score_sites.sites(n)) == 400
    original = p.seed_for
    actor = visual.Visual
    with seam_study.treatment("clean2") as mode:
        assert mode == "two" and p.seed_for is not original and visual.Visual is not actor
    assert p.seed_for is original and visual.Visual is actor
    planner_latency.verify(json.loads(planner_latency.OUT.read_text()))


def test_independent_box_check():
    from experiments.packing.seam_contact import separation

    sites = np.array([[0.0, 0.0, 0.0], [0.0401, 0.0, 0.0]])
    r = np.stack([np.eye(3)] * 2)
    sizes = np.full((2, 3), 0.02)
    assert separation(sites, r, sizes) == pytest.approx(0.0001)
    r[1, :2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    assert separation(sites, r, sizes) == pytest.approx(0.0401 - 0.02 * (1 + np.sqrt(2)))
    sites[1, 2] = 0.05
    assert separation(sites, r, sizes) == pytest.approx(0.01)
