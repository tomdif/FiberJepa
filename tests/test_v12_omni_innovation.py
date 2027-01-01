import torch

from experiments.multimodal import omni_v12_innovation_net as net


def test_innovation_history_mask_and_gradient_separation():
    torch.manual_seed(723)
    m = net.Model()
    b, z, g = torch.randn(3, 4, net.D)
    u = torch.rand(4, 4, 8) * 2 - 1.0
    mask = (torch.arange(8) < torch.tensor([2, 4, 5, 7])[:, None]).float()
    visible = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    mu, s = m.estimate(u, mask, visible)
    torch.testing.assert_close(mu, (u[:, -1:] * mask[:, None, :] * visible[:, :, None]).expand_as(mu))
    assert (s > 0).all() and (s[:2] == 0.5).all()
    y = m(b, z, g, u, mask, visible, "innovation")
    for name in ["inertia", "unscaled"]:
        pred = m(-b, z, g, -u, mask, visible, name)
        torch.testing.assert_close(y[:2], pred[:2])
        assert not (pred * (1.0 - mask)[:, None]).any() and pred.abs().max() <= 1
    torch.testing.assert_close(m(b, z, g, u, mask, visible, "inertia")[2:], mu[2:])
    y.sum().backward()
    assert all(x.grad is None for x in m.prior.parameters())
    net.prior_loss(mu, s, torch.zeros_like(mu), mask, visible).backward()
    assert m.prior[-1].weight.grad.abs().max() > 0


def test_withheld_history_does_not_train_prior():
    u = torch.rand(4, 4, 8)
    mask = torch.ones(4, 8)
    visible = torch.zeros(4, 1)
    assert net.prior_loss(torch.rand_like(u), torch.ones_like(u), u, mask, visible) == 0.0
