"""No simulation, graphics library, trained model or external data required."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.replication.design import (
    COUNT,
    DEV,
    GROUPS,
    TESTS,
    dimensions,
    errors,
    generate,
    validate,
)
from experiments.replication.rectify import (
    NOMINAL,
    SIZE,
    Board,
    estimate,
    grid_for,
    homography,
    project,
    rectify,
)
from experiments.replication.statistics import LEVEL, SHAPE, compare, describe
from experiments.transfer.design import SEEDS, Body, Camera, planar


def test_sampler_is_reproducible_and_disjoint():
    s, t = generate(DEV, 3)
    a, b = generate(DEV, 3)
    assert a == s
    np.testing.assert_array_equal(t, b)
    validate(s, t, 3)
    assert len(list(dimensions())) == 936
    t[-1, -1] = t[0, 0]
    with pytest.raises(ValueError, match="Repeated task"):
        validate(s, t, 3)


def test_mass_center_validation_with_unwrapped_angle():
    settings, table = generate(DEV, 1)
    body = Body(**settings[0]["body"])
    q = table[0, :, None, 1, 2:].astype(float)
    q[..., :2] -= planar(body.com, q[..., 2])
    q[..., 2] += np.pi * 2
    d, a = errors(table[0], body, q)
    assert np.max(d) < 1e-10
    assert np.max(a) < 1e-10


def test_recover_arbitrary_projective_map():
    h = np.array([[0.8, 0.16, 0.05], [-0.12, 0.7, -0.01], [0.04, 0.07, 1.0]])
    observed = project(h, NOMINAL)
    result = homography(NOMINAL, observed)
    np.testing.assert_allclose(h, result, atol=1e-10)


def test_missing_gray_edges_use_identity_and_do_not_reject_episode():
    img = torch.randint(0, 256, (2, SIZE, SIZE, 3), dtype=torch.uint8)
    img[0] = 255
    img[1, ..., 0] = 0
    b = Board(img)
    assert not b.ok.any()
    assert torch.equal(b(img), img)
    with pytest.raises(ValueError):
        estimate(img[0, :, :, :2].numpy())


def test_corners_from_pixels_alone():
    examples, _ = generate(DEV, 2)
    for setting in examples:
        camera = Camera(**setting["camera"])
        pts = (camera.project((NOMINAL + 1) * 256 - 0.5) + 0.5) * SIZE / 512 - 0.5
        pixels = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
        for a, b in zip(pts, np.roll(pts, -1, axis=0), strict=True):
            x, y = np.rint(np.linspace(a, b, 500)).astype(int).T
            pixels[y, x] = 211
        pixels[90:130, 100:118] = [89, 103, 144]
        result, ok = estimate(pixels)
        assert ok
        recovered = (project(result, NOMINAL) + 1) * SIZE / 2 - 0.5
        np.testing.assert_allclose(recovered, pts, atol=0.35)
        grid = grid_for([result], "cpu")
        frame = rectify(torch.from_numpy(pixels[None]), grid)
        assert frame.shape == (1, 224, 224, 3) and frame.dtype == torch.uint8


def test_all_planned_contrasts_use_whole_pairs():
    entry = np.full(SHAPE, 16, dtype=int)
    hit = np.full(SHAPE, 25, dtype=int)
    hit[0, :, :, 0, 0] = -1
    report = describe(entry, hit)
    assert len(report["contrasts"]) == len(TESTS) == 7
    assert LEVEL == 1 - 0.05 / 7
    assert report["trials"] == 57600
    assert report["arms"]["raw"]["fiber"]["entered_by_16_without_hold"] == 120
    assert report["contrasts"][-1]["pair_wins"] == 1
    assert report["contrasts"][-1]["wins"] == 120
    assert report["contrasts"][0]["points"] == -round(100 / GROUPS, 6)
    delta = np.zeros((GROUPS, COUNT, len(SEEDS)))
    delta[1] = 1
    draws = np.array([[1] * GROUPS, [0] * GROUPS])
    assert compare(delta, draws)["interval_pp"] == [0.357143, 99.642857]
    with pytest.raises(ValueError):
        compare(delta.flatten(), draws)
