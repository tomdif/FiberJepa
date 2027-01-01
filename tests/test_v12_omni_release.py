import torch

from experiments.multimodal import omni_v12_release_direct as law


def test_trigger_requires_both_sustained_stall_and_attenuation():
    weak = (0.24, 1.0)
    high = (0.25, 1.0)
    assert law.intervene([1.0, 1.0, 1.0], [high, weak, weak])
    assert not law.intervene([1.0, 1.0], [weak, weak])
    assert not law.intervene([1.0, 1.0, 0.97], [weak] * 3)
    assert not law.intervene([1.0, 0.97, 1.0], [weak] * 3)
    assert not law.intervene([1.0, 1.0, 1.0], [weak, high, weak])
    assert not law.intervene([0.0, 0.0, 0.0], [(0.0, 0.0)] * 3)


def test_counterfactual_cancels_goal_independent_bias():
    torch.manual_seed(29)
    x, y = torch.rand(4, 4, 8), torch.rand(4, 4, 8)
    a, b = law.compare(x, x * 0.5, y, y * 0.75)
    c, d = law.compare(x + 2, x * 0.5 + 2, y + 3, y * 0.75 + 3)
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)


def test_magnitude_control_preserves_direction_and_clips():
    x = torch.zeros(2, 4, 8)
    x[0, :, 0] = 0.2
    y = torch.zeros_like(x)
    y[:, :, 1] = 0.6
    p = law.magnitude(x, y)
    assert torch.equal(p[1], torch.zeros_like(p[1]))
    torch.testing.assert_close(p[0], 3 * x[0])
    assert law.magnitude(x, torch.ones_like(y)).abs().max() <= 1
