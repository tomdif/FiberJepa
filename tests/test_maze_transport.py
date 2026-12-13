"""Recover two command moments under the source response without mixing episodes."""

import torch

from experiments.paarbench.fiber_transport.adapter import (
    SOURCE,
    correction,
    identify,
    moments,
    translate,
)
from experiments.paarbench.maze_response import fit


def dynamics(u, coef):
    state = torch.zeros((len(u), 4), dtype=u.dtype)
    steps = [state]
    for a in u.unbind(1):
        p, v = state.split(2, -1)
        z = torch.stack((a, v), -1) @ coef
        state = torch.cat([p + z[..., 0], z[..., 1]], -1)
        steps.append(state)
    return torch.stack(steps, 1)


def test_invert_chunk_response_and_preserve_null_component():
    base = torch.tensor(SOURCE, dtype=torch.float64)
    shifted = torch.stack([base * 0.90, base])
    u = torch.linspace(-0.3, 0.25, 20, dtype=torch.float64).view(2, 1, 5, 2)
    v = u[:, :, 0] * 2
    vector = torch.cat([v, u[:, 0]], 1)
    update = translate(u, v, shifted, correction(shifted, base))[:, 0]
    fixed = torch.cat([v, u[:, 0] + update], 1)
    torch.testing.assert_close(moments(base) @ fixed, moments(shifted) @ vector)
    assert update[1].abs().max().item() == 0
    # Even a different feasible correction must have no smaller norm.
    extra = torch.linalg.svd(moments(base)[:, 1:]).Vh[-1]
    torch.testing.assert_close(extra @ update, torch.zeros((2, 2), dtype=u.dtype))


def test_velocity_history_changes_later_chunks():
    base = torch.tensor(SOURCE)
    shifted = base[None] * 0.87
    u = torch.zeros(1, 3, 5, 2, requires_grad=True)
    v = torch.full((1, 1, 2), 0.35)
    change = translate(u, v, shifted, correction(shifted, base))
    assert not torch.allclose(change[:, 0], change[:, 1])
    g = torch.autograd.grad(change[:, -1].square().sum(), u)[0]
    assert torch.isfinite(g).all() and g[:, 0].abs().sum() > 0


def test_robust_inference_and_degenerate_fallback():
    torch.manual_seed(15)
    u = torch.rand((3, 25, 2), dtype=torch.double) * 0.36 - 0.18
    u[-1] = 0
    base = torch.tensor(SOURCE, dtype=u.dtype)
    altered = base * 0.81
    coef = torch.stack([base, altered, altered])
    steps = dynamics(u, coef)
    pairs = torch.stack([steps[:, i : i + 6] for i in range(0, 25, 5)], 1)
    pairs[1, 0, -1] += 1  # one collision
    est = identify(u.view(3, 5, 5, 2), pairs, base)
    torch.testing.assert_close(est[1], altered, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(est[0], base)
    torch.testing.assert_close(est[-1], base)
    torch.testing.assert_close(fit(steps[:1, :-1], u[:1]), base)
