import pytest
import torch

from experiments.tempo.secant import TRIALS, adjust, choose, correct, displace, solve, substitute


def test_solve_and_correction_against_direct_regression():
    g = torch.Generator().manual_seed(971)
    delta = torch.randn(4, 6, 19, 3, generator=g, dtype=torch.double)
    desired = torch.randn(4, 6, 3, generator=g, dtype=torch.double)
    actions = torch.randn(4, 19, 14, 2, generator=g, dtype=torch.double)
    parent = actions[:, :6]
    weights = torch.rand(4, 6, 19, generator=g, dtype=torch.double)
    z = delta * weights[..., None]
    a = z.transpose(-2, -1) @ delta + 4.0 * torch.eye(3)
    target = torch.linalg.solve(a, desired[..., None]).squeeze(-1)
    torch.testing.assert_close(solve(a, desired), target)
    expected = torch.einsum(
        "bkni,bki,bknhd->bkhd", z, target, actions[:, None] - parent[:, :, None]
    )
    torch.testing.assert_close(correct(delta, desired, weights, actions, parent, 2.0), expected)
    torch.testing.assert_close(
        correct(delta * 0, desired, weights, actions, parent, 2.0), expected * 0
    )


def test_wrap_and_order():
    t = torch.tensor([0.0, 0.0, 3.0, 2.0, -1.0, -0.01])
    c = torch.tensor([0.0, 0.0, 1.0, 3.0, -1.0, 0.01])
    diff = displace(t, c)
    assert diff[:2].tolist() == [2.0, -1.0]
    assert 0.48 < diff[2] < 0.50
    x = t.repeat(1, 2, 6, 1)
    x[0, 0, 0] = c
    assert choose(x, t[None], torch.tensor(3.0), "best").tolist() == [[1, 0]]
    assert choose(x, t[None], torch.tensor(2.0), "last").tolist() == [[1, 1]]


@pytest.mark.parametrize("mode", list(TRIALS))
def test_forbidden_frames_cannot_affect_corrections(mode):
    g = torch.Generator().manual_seed(73)

    def rand(*size):
        return torch.randn(*size, generator=g)

    x = rand(2, 15)
    goal = rand(2, 6)
    u = rand(2, 192, 14, 2).tanh()
    rank = torch.arange(8).expand(2, 8)
    y = rand(2, 192, 14, 15)
    z = rand(2, 192, 14, 32)
    left = torch.tensor(4.0)
    config = TRIALS[mode]
    change = adjust(x, goal, u, y, z, rank, left, config)
    assert not change[..., 4:, :].any() and change.abs().max() <= 0.8
    first = u.clone()
    for values in (u, y, z):
        values[..., 4:, :] *= -11
    torch.testing.assert_close(adjust(x, goal, u, y, z, rank, left, config), change)
    noise = torch.rand((2, 144, 14), generator=g)
    out = substitute(first, change, noise, left, config)
    assert torch.equal(out[:, :8], first[:, :8])
    assert torch.equal(out[:, 8 + config[2] :], first[:, 8 + config[2] :])
    assert out.abs().max() <= 1
    if mode in ("none", "last"):
        assert torch.equal(substitute(first, change, noise, left + 1, config), first)
