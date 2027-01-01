import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_retrace_model as model


def test_targets_follow_polarities_times_and_neutral():
    g = np.zeros((5, 6, 112, 112, 3), np.uint8)
    g[1:3, 1, :7, :7] = 255
    g[3:, 1, 7:14, :7] = 255
    g[1::2, 5, :7, 7:14] = 255
    g[2::2, 5, 7:14, 7:14] = 255
    y = model.targets(g)
    assert y.shape == (3, 16, 16)
    assert y[0, 0, 0] == y[0, 1, 0] == 0.5
    assert y[1, 0, 1] == y[2, 1, 1] == 1.0
    assert y.sum() == 3.0
    assert not model.targets(np.full_like(g, 100)).any()
    g[2, 0, 5, 11] = 1
    with pytest.raises(AssertionError):
        model.targets(g)


def test_true_spatial_signal_vs_constant_or_shift():
    y = torch.zeros(3, 3, 16, 16)
    y[0, 1, 0, 0] = 1
    y[0, 2, 8, 0] = 1
    y[1, 1, 2, 5] = 1
    z = torch.zeros(3, 2, 16, 16)
    z[0, 0, 0, 0] = 10
    z[0, 0, 8, 0] = -10
    result = model.assess(z, y)
    assert torch.equal(result[0, 1:4], torch.tensor([1.0, 0.0, 4.0]))
    assert not result[1, 1:4].any() and not result[2].any()
    z[:, 0] = 0.72
    alt = model.assess(z, y)
    torch.testing.assert_close(alt[:, 1], alt[:, 2])
    torch.testing.assert_close(alt[:, 2], alt[:, 3])


def test_rgb_only_network_training_gradients():
    m = model.Net()
    x = torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8)
    y = torch.rand(2, 3, 16, 16)
    out = m(x)
    assert out.shape == (2, 2, 16, 16)
    scores = model.assess(out, y).mean(0)
    (scores[0] + 0.2 * scores[4]).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())
    torch.testing.assert_close(m(x[:1]), out[:1], atol=1.0e-5, rtol=1.0e-4)
