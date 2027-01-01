import torch

from experiments.multimodal import omni_v12_optic_local as local
from experiments.multimodal import omni_v12_optic_model as longer


def test_local_map_always_uses_fixed_context_and_is_permutation_equivariant():
    torch.manual_seed(17)
    net = local.Model()
    x = torch.randn(3, 10, 7, 7, 8)
    u = torch.randn(3, 10, 4, 8)
    m = torch.ones(3, 8)
    m[:, -3:] = 0
    before = u[:, :4]
    future = u[:, 4:]
    a = torch.tensor([1, 0, 3, 2])
    b = torch.tensor([4, 1, 5, 3, 2, 0])
    for mode in local.MODES:
        y = net.forecast(x[:, :4], before, future, m, mode)
        z = net.forecast(x[:, a], before[:, a], future[:, b] + 8 * (1 - m[:, None, None]), m, mode)
        torch.testing.assert_close(y[:, b], z, rtol=1.0e-5, atol=1.0e-5)
        one = net.forecast(x[:, :4], before, future[:, 3:4], m, mode)
        torch.testing.assert_close(one, y[:, 3:4], rtol=1.0e-5, atol=1.0e-5)
        loss, stats = local.loss(net, x, u, m, mode)
        assert torch.isfinite(loss) and stats.shape == (5,)
        net.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_singular_history_is_finite_and_recovers_the_mean():
    f = torch.zeros(5, 4, 32)
    r = torch.randn(5, 4, 3)
    v = local.residual(f, r, torch.randn(5, 6, 32))
    torch.testing.assert_close(v, r.mean(1, keepdim=True).expand(-1, 6, -1))


def test_history_disabled_and_axis_mask():
    torch.manual_seed(7)
    m = longer.Model()
    x = torch.randn(8, 4, 7, 7, 8)
    cmd = torch.randn(8, 4, 4, 8)
    future = torch.randn(8, 6, 16, 8)
    mask = torch.ones(8, 8)
    mask[:, 2:] = 0
    off = 1 - mask[:, None, None]
    for k in longer.MODES:
        p = m.forecast(x, cmd, future, mask, k)
        q = m.forecast(x, cmd + 4 * off, future - 3 * off, mask, k)
        torch.testing.assert_close(p, q)
        r = m.forecast(x.roll(1, 0), cmd, future, mask, k)
        assert torch.equal(p, r) == (k == "commands")
        val, diag = longer.loss(m, x, cmd, x[:, 0], future[:, 0], mask, k, 8)
        assert torch.isfinite(val) and diag.shape == (5,)
        val.backward()
        assert all(torch.isfinite(y.grad).all() for y in m.parameters())
