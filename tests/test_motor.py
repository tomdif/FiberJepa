"""No future observation or suffix can affect a motor forecast."""

import pytest
import torch

from experiments.multimodal import motor_data, motor_fit
from fiberjepa import motor


def toy(mode="joint"):
    torch.manual_seed(717)
    net = motor.Motor(mode, width=24, latent=9)
    x, t = torch.randn(6, 16), torch.randn(6, 16)
    seen = torch.rand(6, 16) > 0.2
    contact = torch.rand(6, 16) > 0.8
    active = torch.rand(6, 16) > 0.3
    data = motor.Observation(x, seen, t, contact, torch.randn(6, 2, 16), active, torch.randn(6, 9))
    return net, data, torch.randn(6, 8, 16)


@pytest.mark.parametrize("mode", motor.MODES)
def test_only_the_issued_prefix_matters(mode):
    net, data, u = toy(mode)
    changed = u.clone()
    changed[:, 3:] = torch.randn_like(u[:, 3:]) * 10
    original = net(data, u)
    replay = net(data, changed)
    torch.testing.assert_close(replay.change[:, :3], original.change[:, :3])
    torch.testing.assert_close(net(data, u[:, :3]).change, original.change[:, :3])
    assert not torch.allclose(replay.change[:, -1], original.change[:, -1])
    assert torch.isfinite(original.target).all()


def test_masks_and_ablations():
    net, d, u = toy()
    alt = d._replace(
        state=d.state.masked_fill(~d.visible, torch.nan),
        touch=d.touch.masked_fill(~d.contact, torch.nan),
        previous=d.previous.masked_fill(~d.active[:, None], torch.nan),
    )
    torch.testing.assert_close(net(d, u), net(alt, u.masked_fill(~d.active[:, None], torch.nan)))
    net, d, u = toy("mean")
    torch.testing.assert_close(
        net(d, u).change[:, -1], net(d, u.flip(1)).change[:, -1], atol=1e-6, rtol=1e-6
    )
    net, d, u = toy("numeric")
    torch.testing.assert_close(net(d, u), net(d._replace(latent=-d.latent), u))


def test_embedding_input_and_loss_can_be_switched_independently():
    for mode in ("joint", "physical", "teacher", "numeric"):
        net, o, u = toy(mode)
        g = motor_data.Examples(
            o,
            u,
            torch.randn_like(u),
            torch.randn_like(o.latent),
            o.state,
            torch.arange(6),
            torch.arange(6),
            torch.ones(6, dtype=torch.bool),
        )
        loss, _ = motor_fit.losses(net, g, motor_fit.scales(g))
        loss.backward()
        assert bool(net.embedding[-1].weight.grad.norm() > 0) == (mode in ("joint", "teacher"))
        assert bool(net.init[0].weight.grad[:, -9:].norm() > 0) == (mode in ("joint", "physical"))
        a = motor_data.select(g, slice(0, 2))
        b = motor_data.select(g, slice(2, None))
        torch.testing.assert_close(g, motor_data.cat([a, b]))


def test_balanced():
    s = motor_fit.schedule(1234, 700)
    assert s == motor_fit.schedule(1234, 700)
    assert all(s.count(k) == 100 for k in motor_data.SOURCES)
