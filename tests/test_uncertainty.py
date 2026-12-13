"""Check allocation and symmetric perturbations on a synthetic latent input."""

from types import SimpleNamespace

import pytest
import torch

from fiber.shared.lens import View
from fiber.uncertainty import SIGNS, Risk, perturb, pool, refine


def sample(n):
    z = torch.zeros(n, 6)
    z[:, 4] = 1
    a = torch.ones(n)
    return View(
        z, z, torch.full((n, 9), 0.2), torch.ones(n, 15, 2), torch.ones(n, 2, 5), a, a, a, a, a
    )


def test_surrounding_observations():
    v = sample(2)
    before = v.state.clone()
    u = perturb(v, Risk(0.1, 0.05, 0.03), torch.tensor(SIGNS))
    assert u.state.shape == (16, 6)
    assert torch.equal(before, v.state) and torch.equal(u.goal, v.goal.repeat_interleave(8, 0))
    columns = torch.cat((u.state[:8, 2:4], u.state[:8, 5:], u.kernel[:8, 0] - 1), 1)
    assert torch.allclose(columns.mean(0), torch.zeros(5), atol=1e-6)
    cov = columns.T @ columns
    assert torch.allclose(cov, torch.diag(cov.diag()), atol=1e-6)
    assert torch.allclose(torch.linalg.norm(u.state[:, 4:], dim=1), torch.ones(16))
    with pytest.raises(ValueError):
        Risk(gain=-0.1)


def test_reject_a_fragile_solution():
    base = torch.tensor([[0.0, 0.1]])
    q = base[:, None].repeat(1, 8, 1)
    q[:, 0, 0] = 2
    assert pool(base, q, Risk()).argmin(1).item() == 1
    assert pool(base, q, Risk(mix=0)).argmin(1).item() == 0


def test_all_641_predictions_are_charged():
    sizes = []

    def score(x, g, h, m, view, base, bank):
        sizes.append(bank.shape[0] * bank.shape[1])
        return bank.square().mean((-1, -2))

    obj = SimpleNamespace(
        recipe=SimpleNamespace(elite=12),
        score=score,
        parents=torch.arange(128) % 12,
        risk=Risk(0.1, 0.05, 0.03),
        signs=torch.tensor(SIGNS),
    )
    n = 2
    v = sample(n)
    x = g = m = torch.zeros(n, 8)
    h = base = torch.zeros(n, 5, 5)
    bank = torch.zeros(n, 129, 5, 5)
    noise = torch.zeros(4, 128, 5, 5)
    u = refine(obj, x, g, h, m, v, base, bank, noise)
    assert sizes == [258, 256, 256, 256, 256] and sum(sizes) == 641 * n
    assert u.shape == base.shape and torch.equal(u, base)
