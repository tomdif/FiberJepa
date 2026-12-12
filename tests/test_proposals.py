"""Check the development controls without the upstream evaluator."""

import numpy as np
import pytest
import torch

from experiments.pro_policy import SEARCHES, Static
from fiber.pro.model import SurfaceJEPA, initial


def unit_model():
    net = SurfaceJEPA(width=24, latent=8)
    net.initialize_kernel(np.stack([np.eye(2) * 12, np.eye(2) * 5, np.zeros((2, 2))]))
    return net.eval()


@pytest.mark.parametrize("method", sorted(SEARCHES))
def test_proposals_preserve_population_budget(method):
    planner = SEARCHES[method](unit_model(), n=32, h=14)
    code = torch.tensor([[40.0, 100.0, 105.0, 112.0, 1.0, 0.0]]).repeat(2, 1)
    g = code.clone()
    g[:, 2] += 35
    actions = planner.approach(initial(code), g, 24)
    assert actions.shape == (2, 24, 14, 2)
    assert torch.isfinite(actions).all() and actions.abs().max() <= 1


def test_static_uses_total_gain_independently_of_history():
    planner = Static(unit_model(), n=32, h=14)
    state = torch.zeros(2, 15)
    state[1, 6:10] = 0.4
    positions = torch.arange(1, 15)[:, None] * torch.tensor([1.7, -0.85])
    proposals = positions[None, None].expand(2, 4, -1, -1)
    plan = planner.commands(state, proposals)
    expected = torch.tensor([0.1, -0.05]).expand_as(plan)
    torch.testing.assert_close(plan, expected)
