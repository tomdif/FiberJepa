"""Check estimation, projection and simulator isolation without a checkpoint."""

import numpy as np
import pytest
import torch

from experiments.shared.actuation import CONDITIONS, apply, matrix
from fiber.response import Settings, invert, learn, transport


def test_estimate_full_motion_matrix():
    spec = Settings(ridge=1e-5, decay=1, threshold=0)
    gram = cross = torch.zeros(1, 2, 2)
    truth = torch.tensor([[[1.08, 0.2], [-0.17, 0.9]]])
    eye = torch.eye(2)[None]
    for v in ([0.2, 0], [0, 0.3], [-0.2, 0.15]):
        x = torch.tensor([v])
        measured = (x[:, None] @ truth).squeeze(1)
        gram, cross, change = learn(gram, cross, x, measured, torch.ones(1), spec)
    assert torch.allclose(eye + change, truth, atol=0.0001)
    assert torch.allclose(invert(truth) @ truth, eye, atol=1e-5)
    assert torch.allclose(invert(eye + change) @ truth, eye, atol=0.0001)
    for conf in [0.0, 0.3]:
        _, _, change = learn(gram, cross, x, measured, torch.tensor([conf]), spec)
        assert torch.count_nonzero(change) == 0


def test_uncertain_motion_and_unobserved_components():
    a = torch.zeros(1, 2, 2)
    gram, cross, u = learn(
        a, a, torch.ones(1, 2), torch.full((1, 2), 9.0), torch.ones(1), Settings()
    )
    assert gram.abs().sum() + cross.abs().sum() + u.abs().sum() == 0
    mapping = torch.eye(5)[:, :2][None]
    q = torch.tensor([[[0.9, 0.25, 0.8, -0.4, 0.1]]])
    changed = transport(q, mapping, torch.eye(2)[None] * 0.5)
    assert changed[0, 0, 0] == 1
    assert torch.equal(changed[:, :, 2:], q[:, :, 2:])
    with pytest.raises(ValueError):
        Settings(ridge=0)


def test_realized_actions_keep_the_witness_feasible():
    rng = np.random.default_rng(3)
    q = rng.uniform(-0.3, 0.3, (75, 2))
    for mode in CONDITIONS:
        for j in range(4):
            u = np.array([a @ np.linalg.inv(matrix(mode, j, i)) for i, a in enumerate(q)])
            assert np.max(np.abs(u)) < 1
            assert np.allclose(q, apply(u, mode, j), atol=1e-6)
    assert not np.array_equal(matrix("shift", 0, 39), matrix("shift", 0, 40))
    assert np.abs(apply([[1, 1]], "gain", 0)).max() == 1
