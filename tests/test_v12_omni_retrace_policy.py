import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")
from experiments.multimodal import omni_v12_retrace_policy as policy


def test_constant_map_cannot_change_cost():
    y = torch.randn(1, 256, 9)
    g = torch.randn_like(y)
    raw = torch.full((2, 2, 16, 16), 0.5)
    w = policy.relevance(raw, "defer")
    combine = policy.scoring.proposal.combine
    torch.testing.assert_close(combine(y, g, w), combine(y, g, torch.ones_like(w)))


def test_shift_and_inversion_controls_with_known_persistence():
    y = torch.zeros(2, 2, 16, 16)
    y[0, 0, 0, 0] = 5
    y[1, 0, 0, 1] = -5
    w = policy.relevance(y, "defer")
    assert w[0, 0] < 1.0 and w[0, 1] > 1.0
    torch.testing.assert_close(policy.relevance(y, "invert") * w, torch.ones_like(w))
    torch.testing.assert_close(policy.relevance(y, "shift"), w.roll(128, 1))
    torch.testing.assert_close(policy.relevance(y.flip(0), "defer"), w)
    assert policy.relevance(y, "early").std() < 1.0e-6


def test_activity_only_has_no_contrast_input():
    data = torch.randn(2, 2, 16, 16)
    a = policy.relevance(data, "early")
    data[:, 0].mul_(-2.0)
    torch.testing.assert_close(policy.relevance(data, "early"), a)
    assert policy.relevance(data, "defer").min() >= np.exp(-1.5) - 1.0e-6
    assert policy.relevance(data, "defer").max() <= np.exp(1.5) + 1.0e-6
