import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_light_anchor as light
from experiments.multimodal import omni_v12_path_repair as repair


def tensor():
    torch.manual_seed(1938)
    return (
        torch.randn(6, 256),
        torch.randn(6, 256),
        torch.randn(6, 5, 5),
        torch.randn(6, 25, 5).tanh(),
        torch.randn(6, 256),
    )


def test_matched_control_has_no_terminal_error_or_shortcut():
    a, g, h, y, e = tensor()
    base = repair.features(a, g, h, y, e, "blank")
    assert torch.equal(base, repair.features(a, g, h, y, e * 2, "blank"))
    assert not torch.equal(base, repair.features(a, g, h, y, e, "feedback"))
    assert torch.equal(base, repair.features(a, g, h, y, g, "feedback"))
    assert torch.equal(repair.features(a, g, h, y, e, "feedback")[:, 768:1024], g - e)
    with pytest.raises(AssertionError):
        repair.features(a, g, h, y, e, "unknown")


def test_correction_is_identity_at_initialization_and_saturates():
    a, g, h, y, e = tensor()
    mask = torch.tensor([1, 1, 0, 0, 0]).view(1, 1, 5)
    delta = repair.Repair()(repair.features(a, g, h, y, e, "feedback"))
    assert torch.equal(repair.correct(delta, y, mask), y * mask)
    delta = torch.randn_like(delta)
    expected = torch.tanh(torch.atanh(y) + delta) * mask
    torch.testing.assert_close(repair.correct(delta, y, mask), expected, atol=1e-5, rtol=1e-5)
    assert repair.correct(-torch.sign(y) * 1e9, torch.sign(y), mask).abs().max() <= 1


def test_mask_applied_before_every_transition_and_history_update():
    class Model:
        def __init__(self):
            self.count = 0

        def commands(self, z, goal, history):
            return history + 1

        def next_state(self, z, a, prev):
            self.count += 1
            assert not a[:, :, 2:].any() and not prev[:, :, 2:].any()
            assert (a[:, :, :2] == self.count).all()
            return z + 1

    net = Model()
    s, g, h, _, _ = tensor()
    mask = torch.tensor([1, 1, 0, 0, 0]).view(1, 1, 5)
    u, z = repair.unroll(net, s, g, h * 0, mask)
    assert net.count == 5 and not u[:, :, 2:].any() and u.shape == (6, 25, 5)
    torch.testing.assert_close(z, s + 5)
    fixed = repair.unroll(Model(), s, g, h * 0, mask, u + 10 * (1 - mask))
    assert torch.equal(fixed[0], u) and torch.equal(fixed[1], z)


def test_accumulated_command_error_distinguishes_path_order():
    actions = torch.ones(1, 25, 5)
    y = torch.zeros_like(actions)
    scale = torch.ones(1, 1, 5)
    mask = torch.tensor([1, 1, 0, 0, 0]).view(1, 1, 5)
    a = actions.clone()
    a[:, 1::2] *= -1
    b = actions.clone()
    b[:, :12] *= -1
    assert torch.equal(a.sum(1), b.sum(1)) and torch.equal(a.abs(), b.abs())
    assert repair.objective(a, y, scale, mask) < repair.objective(b, y, scale, mask)
    assert torch.equal(
        repair.objective(a, y, scale, mask), repair.objective(a + 100 * (1 - mask), y, scale, mask)
    )


def sample():
    return np.random.default_rng(321).integers(24, 228, (112, 112, 3), dtype=np.uint8)


def test_calibration_estimates_photometry_without_erasing_moving_objects():
    prior = sample()
    now = prior.copy()
    now[21:44, 10:42] = np.roll(now[21:44, 10:42], 7, axis=0)
    shifted = light.change(now, "exposure")
    copy = shifted.copy()
    result, info = light.anchor(shifted, prior)
    assert np.array_equal(copy, shifted) and info["used"]
    assert np.abs(result.astype(float) - now).mean() < 0.6
    assert np.abs(result.astype(float) - prior)[21:44, 10:42].mean() > 23
    clean, info = light.anchor(now, prior)
    assert not info["used"] and clean is now


def test_calibration_abstains_on_unrelated_or_uninformative_views():
    z = sample()
    for a, b in [(z, z[::-1]), (np.zeros_like(z), z), (z, 255 - z), (light.change(z, "shadow"), z)]:
        out, meta = light.anchor(a, b)
        assert not meta["used"] and np.array_equal(a, out)
    with pytest.raises(ValueError):
        light.anchor(z, z[:, :54])
    with pytest.raises(ValueError):
        light.anchor(z.astype(float), z)
