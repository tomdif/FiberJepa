"""A synthetic second-order plant and the adapter's linear algebra on CPU."""

import torch

from experiments.paarbench.fiber_response.adapter import features, fit, impulse, split_paths


def plant(commands):
    p = torch.zeros_like(commands[:, :, 0])
    v = torch.zeros_like(p)
    states = [torch.cat((p, v), dim=-1)]
    for action in commands.unbind(2):
        p, v = p + 1.3 * action + 0.5 * v, 1.4 * action + 0.4 * v
        states.append(torch.cat((p, v), dim=-1))
    return torch.stack(states, 2)


def test_response_and_fiber():
    u = torch.randn((3, 17, 5, 2), generator=torch.Generator().manual_seed(516))
    state = plant(u)
    row = impulse(u, state)
    # The true response to the final command has no delayed contribution.
    truth = torch.tensor([1.3 + 0.7 * sum(0.4**i for i in range(j)) for j in range(4, -1, -1)])
    torch.testing.assert_close(row, (truth / truth.norm()).expand_as(row), rtol=0, atol=0.001)
    end, path = split_paths(u, row)
    torch.testing.assert_close((path * row[:, None, :, None]).sum(2), torch.zeros_like(end))
    torch.testing.assert_close(u - path, end[:, :, None] * row[:, None, :, None])
    torch.testing.assert_close(
        plant(u - path)[:, :, -1, :2], state[:, :, -1, :2], atol=0.02, rtol=0
    )
    # Matching the endpoint still allows the forecast to distinguish the routes.
    assert (features(u, row) - features(u - path, row)).abs().max() > 0.1


def test_batch_isolation_and_gradient():
    rng = torch.Generator().manual_seed(416)
    u = torch.randn(3, 9, 5, 2, generator=rng)
    r = torch.randn(3, 9, 1, 17, generator=rng)
    query = torch.randn(3, 5, 5, 2, generator=rng).requires_grad_()

    def solve(x, res, a):
        row = impulse(x, plant(x))
        return features(a, row) @ fit(features(x, row), res, 0.1)

    batched = solve(u, r, query)
    for j in range(3):
        sl = slice(j, j + 1)
        torch.testing.assert_close(batched[sl], solve(u[sl], r[sl], query[sl]))
    grad = torch.autograd.grad(batched.square().sum(), query)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_stationary_fallback_and_singular_actions():
    u = torch.zeros(2, 4, 5, 2)
    row = impulse(u, plant(u))
    torch.testing.assert_close(row, torch.ones(2, 5) / 5**0.5)
    h = features(u, row)
    weights = fit(h, torch.ones(2, 4, 1, 6), 1.0)
    torch.testing.assert_close(h @ weights, torch.full((2, 4, 6), 0.8))
