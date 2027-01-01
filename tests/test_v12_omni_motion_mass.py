import numpy as np
import torch

from experiments.multimodal import omni_v12_motion_mass as mass


def test_layout_is_normalized_and_causal():
    torch.manual_seed(4)
    x = torch.randint(0, 256, (3, 112, 112, 3), dtype=torch.uint8)
    old = x.flip(1)
    y = mass.observed(x, old)
    a = (x.numpy().astype(float) - old.numpy()) ** 2
    v = a.reshape(3, 16, 7, 16, 7, 3).sum(axis=(2, 4, 5)).reshape(3, 256)
    np.testing.assert_allclose(y.numpy(), v / v.sum(1, keepdims=True), rtol=2.0e-6)
    absent = torch.zeros(3, 1)
    e, h, c = mass.priors(x, old, absent)
    torch.testing.assert_close(e, h)
    torch.testing.assert_close(c, e)
    g = mass.observed(x, x)
    assert torch.all(g == 1.0 / 256.0)
    for k in mass.MODES:
        model = mass.Net(k).eval()
        q = model(x, old, absent)
        torch.testing.assert_close(q, model(x, x, absent), atol=0, rtol=0)
        torch.testing.assert_close(q.sum(-1), torch.ones(3))
        mass.loss(q, y).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_transport_conserves_mass_at_boundary():
    net = mass.Net("carry")
    x = torch.zeros(3, 256)
    x[0, 0] = x[1, 255] = x[2, 135] = 1
    w = torch.zeros(3, 25, 256)
    q = mass.route(x, w, net.available).reshape(3, 16, 16)
    torch.testing.assert_close(q.sum((1, 2)), torch.ones(3))
    assert (q > 0).sum((1, 2)).tolist() == [9, 9, 25]
    torch.testing.assert_close(q[0, :3, :3], torch.full((3, 3), 1.0 / 9))
    torch.testing.assert_close(q[2, 6:11, 5:10], torch.full((5, 5), 1.0 / 25))
    w[:, 12] = 100.0
    torch.testing.assert_close(mass.route(x, w, net.available), x)
