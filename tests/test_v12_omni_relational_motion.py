import pytest
import torch

from experiments.multimodal import omni_v12_relational_motion as p


def get():
    torch.manual_seed(7191)
    net = p.Predictor()
    f = torch.randn(3, 10, 7, 7, 8).half().float()
    m = (torch.arange(8)[None] < torch.tensor([[2], [5], [8]])).float()
    u = (torch.rand(3, 10, 4, 8) * 2 - 1) * m[:, None, None]
    return net, f, u, m


def test_view_and_actuator_invariance():
    net, f, u, m = get()
    tilt = torch.rot90(f, 1, (-3, -2))[..., [1, 0, 3, 2, 4, 5, 7, 6]] * torch.tensor(
        [1, -1, 1, -1, 1, 1, 1, -1]
    )
    v = u.clone()
    v[..., :2] = u[..., :2].flip(-1)
    v[..., 0] *= -1
    mode = "relational"
    target = net.observe(f[:, :4], f[:, 4:], mode)
    pred = net.forecast(u[:, :4], u[:, 4:], m, mode)
    assert torch.equal(target, net.observe(tilt[:, :4], tilt[:, 4:], mode))
    assert torch.equal(pred, net.forecast(v[:, :4], v[:, 4:], m, mode))
    assert not torch.allclose(pred, net.forecast(v[:, :4], u[:, 4:], m, mode))
    assert not torch.allclose(target, net.observe(f[:, :4].roll(1, 1), f[:, 4:], mode))


@pytest.mark.parametrize("mode", p.MODES)
def test_independent_queries_and_order(mode):
    net, x, u, m = get()
    p1 = net.forecast(u[:, :4], u[:, 4:], m, mode)
    y1 = net.observe(x[:, :4], x[:, 4:], mode)
    a = [1, 0, 3, 2]
    p2 = net.forecast(u[:, a], u[:, 4:5], m, mode)
    y2 = net.observe(x[:, a], x[:, 4:], mode)
    torch.testing.assert_close(
        y1 @ p1[:, :1].transpose(-1, -2), y2 @ p2.transpose(-1, -2), rtol=1e-5, atol=1e-6
    )
    loss, _ = p.loss(net, x, u, m, mode)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in net.parameters())
