import torch

from experiments.multimodal import omni_v12_relational_motion as r
from experiments.multimodal import omni_v12_visual_context as v


def sample():
    torch.manual_seed(1271)
    return (
        v.Missing(),
        torch.randn(5, 6, 7, 7, 8),
        torch.randn(5, 4, 4, 8),
        torch.tensor([[1] * 5 + [0] * 3] * 5),
        torch.randint(1000, 64001, (5, 7, 7, 3)),
    )


def test_when_suppressed():
    net, x, u, m, rgb = sample()
    assert torch.equal(net(x, u, m, rgb, "neutral"), net(x, u, m, rgb.roll(1, 0), "neutral"))
    assert not torch.allclose(net(x, u, m, rgb, "scene"), net(x, u, m, rgb.roll(1, 0), "scene"))
    a = net(x, u, m, rgb, "scene")
    b = net(x, u, m, rgb + 40, "scene")
    torch.testing.assert_close(a, b, atol=2e-6, rtol=0)


def test_query_and_axis_independence():
    net, x, u, m, rgb = sample()
    for mode in v.MODES:
        baseline = net(x, u, m, rgb, mode)
        edited = x.clone()
        edited[:, 1:] = 0
        assert torch.equal(baseline[:, 0], net(edited, u, m, rgb, mode)[:, 0])
        assert torch.equal(baseline, net(x, u * m[:, None, None], m, rgb, mode))


def test_gradients_end_at_the_shared_forecaster():
    net, x, u, m, rgb = sample()
    ref = r.Predictor()
    for mode in v.MODES:
        net.zero_grad()
        loss, acc = v.loss(
            net, ref, torch.cat([x[:, :4], x], 1), torch.cat([u, u, u[:, :2]], 1), m, rgb, mode
        )
        loss.backward()
        assert acc.shape == (2,) and all(p.grad is None for p in ref.parameters())
        assert bool(net.style[0].weight.grad.abs().sum()) == (mode == "scene")
