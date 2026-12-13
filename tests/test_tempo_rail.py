import pytest
import torch

from experiments.tempo.rail import TRIALS, geometry, spread, steer


def test_spread_preserves_priority_axis_and_capacity():
    u = torch.tensor([[[1.0, 0.0], [0.5, -0.9], [1.0, 1.0], [0.2, 0.4]]])
    mask = torch.tensor([[True, True, True, False]])
    shifted = spread(u, mask, torch.tensor([[-3.0, 0.8]]))
    torch.testing.assert_close(
        shifted, torch.tensor([[[1.0, 0.8], [-1.0, -0.9], [1.0, 1.0], [0.2, 0.4]]])
    )
    free = spread(u, mask, torch.tensor([[-3.0, 0.8]]), False)
    torch.testing.assert_close((free - u).sum(1), torch.tensor([[-3.0, 0.8]]))
    assert torch.equal(spread(u, mask, torch.zeros(1, 2)), u)


def test_unobstructed_back_pair_and_lag():
    x = torch.zeros(1, 15)
    x[:, 4] = 1.0
    g = x[:, :6].clone()
    g[:, 2] = 50.0
    states = x[:, None, None, :].repeat(1, 8, 14, 1)
    states[:, :, 5:, 2] = 5.0
    t, _, _ = geometry(x, g, states, torch.tensor(14.0))
    assert torch.all(t == 5)
    u = torch.zeros(1, 8, 14, 2)
    u[..., 0] = 1.0
    second = u.repeat(1, 24, 1, 1)
    out = steer(x, g, u, states, second, torch.rand(1, 144, 14), torch.tensor(14.0), TRIALS["back"])
    assert torch.equal(out[..., 0], second[..., 0])
    assert torch.all(out[:, 8:16, :6, 1] > 0)
    torch.testing.assert_close(out[:, 8:16, :, 1], -out[:, 16:24, :, 1])
    torch.testing.assert_close(out.sum(2), second.sum(2))


@pytest.mark.parametrize("tag", list(TRIALS))
def test_search_slots_and_time_boundaries(tag):
    seed = torch.Generator().manual_seed(170)

    def r(*shape):
        return torch.rand(*shape, generator=seed)

    x = r(3, 15)
    g = r(3, 6)
    u = r(3, 8, 14, 2) * 2.0 - 1.0
    y = r(3, 8, 14, 15)
    new = r(3, 192, 14, 2) * 2.0 - 1.0
    a = r(3, 144, 14)
    config = TRIALS[tag]
    out = steer(x, g, u, y, new, a, torch.tensor(5.0), config)
    y[:, :, 5:] *= -10.0
    other = steer(x, g, u, y, new, a, torch.tensor(5.0), config)
    assert torch.equal(other, out)
    assert torch.equal(out[:, :8], new[:, :8]) and torch.equal(
        out[:, 8 + config[0] :], new[:, 8 + config[0] :]
    )
    assert out.shape == new.shape and out.abs().max() <= 1 and torch.isfinite(out).all()
    assert torch.equal(new, out) == (tag == "none")
