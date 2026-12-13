"""Sanity checks for paired sampling, circular errors and ranking ties."""

import numpy as np
import pytest
import torch

from experiments.shared import rollout_fit as fit
from experiments.shared import rollout_ranking as ranks


def test_draws_pair_the_conditions_before_any_training():
    args = (0, (7, 8, 9, 10), 9, 5)
    a, b, mask = fit.plan(*args)
    assert a.shape == (9, 4, 64) and b.shape == (9, 32) and mask.shape == (9, 256, 25)
    assert (a.max((0, 2)) == np.arange(6, 10)).all() and b.min() == 0 and b.max() == 4
    assert mask.dtype == np.bool_ and 0.68 < mask.mean() < 0.72
    assert all(np.array_equal(x, y) for x, y in zip((a, b, mask), fit.plan(*args), strict=True))
    assert not np.array_equal(fit.plan(42, *args[1:])[0], a)


def test_shortest_circular_error_in_degrees():
    a = torch.deg2rad(torch.tensor([179.0, -179.0, 0.0, 90.0]))
    p = torch.zeros((4, 6))
    p[:, 4:] = torch.stack([a.cos(), a.sin()], 1)
    q = p.clone()
    q[:, 5] *= -1
    assert ranks.angle(p, q).tolist() == pytest.approx([2, 2, 0, 180], abs=1e-4)


def test_ranking_uses_first_success_and_preserves_tie_order():
    a = np.zeros((16, 641))
    m = np.zeros_like(a, dtype=np.uint8)
    m[0, 0], m[1, 640] = 19, 22
    y = {"score": a, "angle": a}
    v = {"first": m, "last": np.ones((16, 641, 3)) * 6}
    result = list(ranks.records(y, v))
    assert result[0] == (1, 19, 1, "6.00000000")
    assert result[1] == (1, 0, 641, "6.00000000")
    assert result[2] == (1, 0, 0, "6.00000000")
    y["score"][0, 2] = np.inf
    with pytest.raises(ValueError, match="Scores"):
        list(ranks.records(y, v))
