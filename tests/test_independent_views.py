"""Synthetic checks for independent training, aligned geometry and tie-aware retrieval."""

import numpy as np
import pytest
import torch

from experiments.multimodal import independent_align as al
from experiments.multimodal import independent_report as report


@pytest.mark.parametrize("flip", [False, True])
def test_recovers_a_known_isometry_on_new_points(flip):
    rng = np.random.default_rng(5290)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    if (np.linalg.det(q) < 0) != flip:
        q[:, 0] *= -1
    x = rng.normal(size=(53, 6))
    t = rng.normal(size=(6,))
    p = al.align(x, 5 * (x @ q) + t)
    np.testing.assert_allclose(p["matrices"][0], q, atol=1e-12, rtol=0)
    assert np.linalg.det(p["matrices"][1]) == pytest.approx(1)
    if flip:
        assert p["development"][1] < 1 - 1e-4
    assert p["development"][3] < 0.6
    z = rng.normal(size=(41, 6))
    w = 5 * (z @ q) + t
    results = al.evaluate((z, z), (w, w), p)
    np.testing.assert_allclose(results["cosine"][[0, 4]], 1)
    np.testing.assert_allclose(report.recall(results["rank"][0], 1), 1)
    s = al.shape(results["distance"], len(z))
    assert s["pearson"] == pytest.approx(1)
    assert s["distance_rmse"] < 1e-7


def test_distances_include_every_unordered_pair_and_no_self_pairs(monkeypatch):
    monkeypatch.setattr(al, "BLOCK", 7)
    rng = np.random.default_rng(1)
    x, y = [al.unit(rng.normal(size=(26, 4))) for _ in range(2)]
    i, j = np.triu_indices(len(x), 1)
    a, b = [np.linalg.norm(z[i] - z[j], axis=1) for z in (x, y)]
    s = al.shape(al.distances(x, y), len(x))
    assert s["pairs"] == 325
    assert s["distance_rmse"] == pytest.approx(np.sqrt(np.mean((a - b) ** 2)))
    assert s["pearson"] == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert report.effective_rank(np.ones(7)) == pytest.approx(7)
    assert report.effective_rank(np.array([3.0, 0.0])) == pytest.approx(1)
    with pytest.raises(ValueError):
        al.unit(np.zeros((5, 3)))


def test_gallery_ties_and_reverse_ranks_across_blocks(monkeypatch):
    monkeypatch.setattr(al, "BLOCK", 2)
    x = np.eye(3)[[1, 1, 1, 2, 0]]
    y = np.eye(3)[[0, 1, 0, 2, 0]]
    _, r = al.score(x, y)
    # The two mismatched rows have a better candidate in either direction.
    expected = [[0, 0], [1, 1 / 3], [0, 0], [1, 1], [1 / 3, 1]]
    np.testing.assert_allclose(report.recall(r, 1), expected)
    np.testing.assert_allclose(report.recall(r, 5), 1)
    np.testing.assert_allclose(report.recall(r, 2)[[0, 2]], 0.25)
    _, tied = al.score(np.ones((7, 1)), np.ones((7, 1)))
    np.testing.assert_allclose(report.recall(tied, 3), 3 / 7)


def test_scene_balance_first_caption_and_independent_draws():
    owner = np.repeat(np.arange(6), [2, 1, 3, 4, 2, 8])
    x = np.arange(len(owner) * 3).reshape(-1, 3)
    mean, first = al.exp.group(x, owner)
    for j in range(6):
        np.testing.assert_array_equal(first[j], x[owner == j][0])
        np.testing.assert_allclose(mean[j], x[owner == j].mean(0))
    photo, a, b = al.fit.draw(al.fit.groups(owner), np.random.default_rng(702), batch=5)
    assert set(photo) == {0, 2, 3, 4, 5}
    np.testing.assert_array_equal(owner[a], photo)
    np.testing.assert_array_equal(owner[b], photo)
    assert (a != b).all()
    assert (al.derangement(32) != np.arange(32)).all()
    with pytest.raises(ValueError):
        al.exp.group(x, owner[::-1])


def test_covariance_cost_discourages_constant_vectors():
    x = torch.eye(9)
    _, zero = al.fit.objective(torch.zeros(18, 9))
    _, v = al.fit.objective(torch.cat((x, x)))
    assert zero[1] == v[1] == 0 and zero[3] > v[3]
    with pytest.raises(ValueError):
        al.derangement(1)
    ci = report.bootstrap(np.c_[np.ones(6), -np.ones(6)], draws=131)
    np.testing.assert_allclose(ci, [[1, 1], [-1, -1]])
