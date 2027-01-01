import torch

from experiments.multimodal.omni_v12_track_fit import BATCH, loss_for, sample


def test_shared_nonoverlapping_windows():
    sizes = torch.ones(9, dtype=torch.long)
    t = torch.arange(11.0)
    z = t[None, :, None, None].expand(9, -1, 2, 3)
    u = (100 * torch.arange(9.0)[:, None] + t[None, :-1])[:, :, None, None].expand(-1, -1, 4, 8)
    x, v, y, a, axes = sample(z, u, torch.ones(9, 8), torch.arange(9), sizes)
    assert x.shape == (BATCH, 2, 4, 2, 3)
    assert (y == x + 1).all() and (x[:, 1, 0] > x[:, 0, -1]).all()
    assert ((v == 0) | (v == 1)).all()
    assert (a[:, :2].flip(1) == a[:, 2:]).all()
    assert (a[:, :2, :, :, 0].remainder(100) == x[:, :2, :, 0, 0, None]).all()
    assert (torch.bincount((a[:, 0, 0, 0, 0] / 100).floor().long()) == 3).all()
    assert axes.shape == (4 * BATCH, 8)


def test_only_the_unrolled_version_carries_prediction_error():
    x = torch.zeros(1, 2, 4, 256, 256)
    delta = torch.tensor(0.1, requires_grad=True)

    def predictor(z, v, u, m):
        return z + delta

    args = (x, x, x, torch.zeros(1, 4, 4, 4, 8), torch.ones(4, 8))
    a, t = loss_for(predictor, "unroll", *args)
    b, s = loss_for(predictor, "observed", *args)
    torch.testing.assert_close(s[0], t[0])
    assert a > b and t[-1, 0] > s[-1, 0]
    torch.testing.assert_close(torch.autograd.grad(a, delta)[0], 7.5 * torch.autograd.grad(b, delta)[0])
