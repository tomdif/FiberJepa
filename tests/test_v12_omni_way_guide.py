import pytest
import torch

from experiments.multimodal import omni_v12_control as base
from experiments.multimodal import omni_v12_way_guide as policy


def test_lift_preserves_shared_command_coordinates():
    torch.manual_seed(624504)
    old = base.DirectJEPA(axes=5, chunk=5, history=5, dim=256, visual="coherence")
    policy.group(old.encoder)
    net = policy.Guide()
    net.inherit(old)
    assert all(
        torch.equal(a, b)
        for a, b in zip(old.encoder.state_dict().values(), net.encoder.state_dict().values(), strict=True)
    )
    rgb = torch.randint(0, 256, (7, 112, 112, 3), dtype=torch.uint8)
    z = old.encoder(rgb)
    g = net.encoder(rgb.flip(0))
    h = torch.randn(7, 5, 5)
    u = torch.randn(7, 4, 5)
    hp = torch.nn.functional.pad(h, (0, 3))
    assert hp.shape == (7, 5, 8)
    torch.testing.assert_close(
        net.commands(z, g, hp)[:, :, :5], old.commands(z, g, h)[:, :4], rtol=2e-5, atol=2.0e-6
    )
    torch.testing.assert_close(
        net.next_state(z, torch.nn.functional.pad(u, (0, 3)), hp),
        old.next_state(z, torch.nn.functional.pad(u, (0, 0, 0, 1)), h),
        rtol=2.0e-5,
        atol=2.0e-6,
    )
    torch.testing.assert_close(net.waypoint(z, g, hp), torch.nn.functional.layer_norm(z, (256,)))


class Tiny:
    def commands(self, z, g, h):
        return g[:, None, :8].expand(-1, 4, -1)

    def next_state(self, z, a, h):
        return a.mean(1)

    def waypoint(self, z, g, h):
        return g * 0.2


def test_local_visual_target_and_terminal_target_give_distinct_decisions():
    g = torch.full((2, 8), 0.6)
    z = torch.zeros_like(g)
    h = torch.zeros(2, 5, 8)
    m = torch.ones(2, 1, 8)
    acts = {k: policy.select(Tiny(), z, g, h, m, k) for k in policy.KINDS}
    assert (acts["terminal"][1][0] == 2).all()
    assert (acts["project"][1][0] == 5).all()
    assert torch.equal(acts["terminal"][0], acts["direct"][0])
    assert torch.all(acts["project"][0] > acts["via"][0])
    with pytest.raises(ValueError):
        policy.select(Tiny(), z, g, h, m, "bad")


@pytest.mark.parametrize("d", [2, 5, 7, 8])
def test_mask_and_minimum_for_every_choice(d):
    torch.manual_seed(22871)
    net = policy.Guide().eval()
    z, g = torch.randn(2, 4, 256)
    h = torch.randn(4, 5, 8)
    h[:, :, d:] = 0
    m = torch.zeros(4, 1, 8)
    m[:, :, :d] = 1
    for k in policy.KINDS:
        cmd, extra = policy.select(net, z, g, h, m, k)
        assert cmd.shape == (4, 4, 8) and cmd.abs().max() <= 1 and not cmd[:, :, d:].any()
        if extra is not None:
            j, e, c, x, y = extra
            assert e.shape == c.shape == (4, 9)
            assert torch.equal(j, (e + 0.5 * c).argmin(1))
            assert not c[:, 2].any()
            torch.testing.assert_close(cmd, (x + (j.float()[:, None, None] / 4 - 0.5) * (y - x)).clamp(-1, 1))
