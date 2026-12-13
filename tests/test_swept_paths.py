from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fiber.shared.lens import inverse
from fiber.swept import TRIALS, Sweep, center_motion, parameters, sweep


def test_center_motion_regular_and_singular():
    theta = torch.tensor([0, 1e-8, 1.2, -1.8, np.pi * 2, np.pi * 2 - 1e-6])[:, None, None]
    offset = torch.tensor([0.2, -0.9])[None, None].expand(len(theta), 1, 2)
    t = torch.linspace(0, 1, 7)[None, None, :, None]
    path = center_motion(offset, theta, t, torch.ones_like(theta))
    assert path.shape == (len(theta), 1, 7, 2)
    assert torch.isfinite(path).all()
    assert torch.count_nonzero(path[..., 0, :]) == 0
    assert torch.allclose(path[..., -1, :], offset, atol=1e-6)
    assert torch.allclose(path[0, 0, 3], offset[0, 0] * 0.5)
    assert not torch.allclose(path[2, 0, 3], offset[2, 0] * 0.5)


def view():
    kernel = torch.eye(5)[:, :2][None].expand(3, 5, 2) * 0.12
    return SimpleNamespace(
        state=torch.tensor([[0.2, 0.3, 0.1, 0.07, 1.0, 0.0]]).repeat(3, 1),
        goal=torch.tensor(
            [
                [-0.1, 0.4, 0.0, 0.05, -0.8, 0.6],
                [0.0, 0.2, 0.2, 0.4, 1, 0],
                [0.3, -0.1, 0.3, 0.1, -1, 0],
            ]
        ),
        context=torch.tensor([[0.2], [0.3], [0.2]]),
        kernel=kernel.repeat(1, 3, 1) / 3,
        back=inverse(kernel),
    )


def test_acts_are_bounded_and_stay_in_the_fiber():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(365)
    for name in ("blend", "half", "arc"):
        spec = TRIALS[name]
        draw = parameters(spec.slots, "cpu")
        for length in (5, 10, 25, 40):
            base = 2 * torch.rand(3, length, 5, generator=generator) - 1
            u = sweep(view(), base, draw, spec)
            assert u.shape == (len(base), spec.slots, length, 5)
            assert u.isfinite().all() and u.abs().max() <= 1
            assert torch.allclose(u.sum(-2), base[:, None].sum(-2), atol=0.0001)
            assert torch.allclose(u[..., 2:], base[:, None, :, 2:], atol=1e-5)
    with pytest.raises(ValueError):
        Sweep(slots=64)
