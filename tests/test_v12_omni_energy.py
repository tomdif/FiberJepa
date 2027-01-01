import torch

from experiments.multimodal import omni_v12_energy as e


def test_paired_energy_score_covers_both_modes():
    target = torch.ones(1, 4, 8)
    mask = torch.ones(1, 8)
    z = torch.zeros(1, 8, 4, 8)
    f, s = e.parts(z, target, mask)
    assert f.item() == 1 and s.item() == 0
    u = z.clone()
    u[:, :4] = 1
    u[:, 4:] = -1
    f, s = e.parts(u, target, mask)
    assert f.item() == 1 and s.item() == 0.5
    f, s = e.parts(u, -target, mask)
    assert f.item() == 1 and s.item() == 0.5


def test_inactive_components_have_zero_influence():
    torch.manual_seed(823)
    target = torch.randn(2, 4, 8)
    x = torch.randn(2, 8, 4, 8)
    m = torch.ones(2, 8)
    m[:, 2:] = 0
    a = e.parts(x, target, m)
    b = e.representatives(x, m)
    target[:, :, 2:] += 100
    x[:, :, :, 2:] -= 100
    torch.testing.assert_close(e.parts(x, target, m), a)
    for k, v in e.representatives(x, m).items():
        torch.testing.assert_close(v[:, :, :2], b[k][:, :, :2])


def test_multiple_action_summaries_and_gradients():
    u = torch.ones(1, 8, 4, 8)
    u[:, 6:] = -1
    mask = torch.ones(1, 8)
    q = e.representatives(u, mask)
    assert torch.all(q["mean"] == 0.5)
    assert torch.all(q["dense"] == 1) and torch.all(q["central"] == 1)
    u.requires_grad_()
    a, b = e.parts(u, u[:, 0].detach(), mask)
    (a - b).mean().backward()
    assert torch.isfinite(u.grad).all()


def test_energy_policy_uses_frozen_reference_and_mask():
    net = e.core.Model().eval().requires_grad_(False)
    x = torch.randn(4, e.D)
    prev = torch.randn(4, 4, 8)
    g = torch.randn(4, e.D)
    mask = torch.ones(4, 8)
    mask[:, 5:] = 0.0
    visible = torch.ones(4, 1)
    feats = e.features(net, x - 1, x, g, prev, mask, visible)
    expected = net(x - 1, x, g, prev, mask, visible, "chord")
    torch.testing.assert_close(expected, feats[1])
    u = e.Head()(*feats)
    assert u.shape == (4, 8, 4, 8) and not u[:, :, :, 5:].any() and u.abs().max() <= 1
    fit, spread = e.parts(u, prev, mask)
    (fit - spread).sum().backward()
    assert not any(p.grad is not None for p in net.parameters())
