import torch

from experiments.multimodal import omni_v12_gram_jepa as model


def case():
    torch.manual_seed(403)
    f = torch.randn(4, 10, 7, 7, 8)
    u = torch.randn(4, 10, 4, 8)
    m = torch.arange(8) < torch.tensor([2, 4, 5, 8])[:, None]
    return f, u, m


def test_unobserved_axes_and_coordinate_rotations():
    flow, u, m = case()
    a = u * m[:, None, None]
    changed = a.clone()
    for j, n in enumerate(m.sum(1).tolist()):
        changed[j, :, :, :n] = a[j, :, :, :n] @ torch.linalg.qr(torch.randn(n, n))[0]
    net = model.Predictor()

    def pred(v, mode):
        return net.forecast(flow[:, :4], v[:, :4], v[:, 4:], m, mode)

    for mode in model.MODES:
        torch.testing.assert_close(pred(u, mode), pred(a, mode), atol=0.0, rtol=0.0)
    torch.testing.assert_close(pred(u, "products"), pred(changed, "products"), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(pred(u, "coordinates"), pred(changed, "coordinates"))


def test_unordered_memory_and_independent_queries():
    flow, u, m = case()
    net = model.Predictor()
    perm = torch.tensor([1, 3, 2, 0])
    for k in model.MODES:
        a = net.forecast(flow[:, :4], u[:, :4], u[:, 4:], m, k)
        b = net.forecast(flow[:, perm], u[:, perm], u[:, 8:9], m, k)
        torch.testing.assert_close(a[:, 4:5], b, rtol=1e-5, atol=1.0e-5)
        assert not torch.allclose(b, net.forecast(flow[:, :4], u[:, perm], u[:, 8:9], m, k))


def test_zero_support_and_finite_gradient():
    flow, u, m = case()
    u[:, :4] = 0
    flow[:, :4] = 0
    for mode in model.MODES:
        net = model.Predictor()
        value, stats = model.loss(net, flow, u, m, mode)
        assert torch.isfinite(value) and stats.shape == (2,)
        value.backward()
        assert all(torch.isfinite(v.grad).all() for v in net.parameters())
