import torch

from experiments.multimodal import omni_v12_inverse_span as span


def test_linear_system_and_counterfactual_projection():
    torch.manual_seed(310)
    z = torch.zeros((1, 2, 3))
    g = torch.ones_like(z) * 0.25
    u = torch.zeros((32, 4, 4, 8))
    u[:, :, :, 0] = torch.linspace(-1.0, 1.0, 32)[:, None, None]
    p = u[:, :, :1, :1].expand(-1, -1, 2, 3)
    a, b, c, j = span.inverse(z, g, p, u)
    assert torch.allclose(c.sum(1), torch.zeros(4), atol=1.0e-6)
    anchor = (u[j, 0, 0, 0] - 0.25).abs()
    assert ((a[:4, 0, 0, 0] - 0.25).abs() < anchor).all()
    assert ((b[:4, 0, 0, 0] - 0.25).abs() > anchor).all()
    assert not a[:, :, :, 1:].count_nonzero()
    assert not b[:, :, :, 1:].count_nonzero()


def test_no_response_and_fixed_budget():
    torch.manual_seed(109)
    z = torch.randn(1, 4, 7)
    g = torch.randn_like(z)
    u = torch.rand(32, 4, 4, 8) * 2 - 1
    p = torch.zeros(32, 4, 4, 7)
    v, coeff, j = span.expand(z, g, p, u, torch.arange(32))
    assert list(v) == span.KINDS
    assert coeff.abs().max() < 1.0e-7 and torch.count_nonzero(j) == 0
    torch.testing.assert_close(v["secant"], u[:1].expand(8, -1, -1, -1), atol=1.0e-6, rtol=0)
    torch.testing.assert_close(v["permuted"], v["secant"], atol=1.0e-6, rtol=0)
    for a in v.values():
        assert a.shape == (8, 4, 4, 8) and a.abs().max() <= 1
