import torch

from experiments.multimodal import omni_v12_common_latent as equal
from experiments.multimodal import omni_v12_order_objective as order
from experiments.multimodal import omni_v12_timed_full as planner


def test_true_identical_targets_get_zero_displacement_only():
    pixels = torch.zeros(2, 5, 11, 12, 3, dtype=torch.uint8)
    pixels[0, 2:4, 2, 1, 0] = 1
    pixels[1, 1:, 1, 0, 2] = 1
    ids = equal.representatives(pixels)
    assert ids.tolist() == [[0, 0, 2, 2, 0], [0, 1, 1, 1, 1]]
    z = torch.randn(2, 5, 32, requires_grad=True)
    y = equal.bind(z, ids)
    assert torch.equal(y[0, 0], y[0, 1]) and torch.equal(y[1, 1], y[1, 4])
    y.sum().backward()
    assert torch.equal(z.grad[:, :, 0], torch.tensor([[3.0, 0.0, 2.0, 0.0, 0.0], [1.0, 4.0, 0.0, 0.0, 0.0]]))


def test_pair_loss_ignores_additive_bias_and_tie_gradients():
    p = torch.randn(3, 4, 24, requires_grad=True)
    g = torch.randn(3, 4, 24)
    a = order.distance(p, g)
    b = order.distance(p + 1.2, g - 1.5)
    torch.testing.assert_close(a, b)
    swap = torch.tensor([1, 0, 3, 2])
    torch.testing.assert_close(a, order.distance(p[:, swap], g[:, swap]))
    order.distance(p, g[:, :1].expand_as(g)).backward()
    assert torch.isfinite(p.grad).all() and not p.grad.any()


def test_playback_modifies_only_last_eight_paths_and_their_current_horizon():
    u = torch.randn(1, 80, 8, 4, 8).clamp(-1, 1)
    u[..., 3:] = 0
    for t in [2, 4, 6, 8]:
        a = planner.substitute(u, t, "tempo")
        b = planner.substitute(u, t, "reverse")
        for trial in [a, b]:
            assert torch.equal(trial[:, :72], u[:, :72])
            assert torch.equal(trial[:, :, t:], u[:, :, t:])
            assert not trial[..., 3:].any() and trial.abs().max() <= 1.0
        assert torch.equal(a[0, -8:, :t].flip((1, 2)), b[0, -8:, :t])
