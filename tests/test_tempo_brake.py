import torch

from experiments.tempo.brake import stop


def test_brake_entry_and_exit_thresholds_differ():
    x = torch.zeros(5, 15)
    x[:, 4] = 1.0
    g = x[:, :6].clone()
    g[:, 2] = torch.tensor([8.1, 8.4, 8.4, 8.64, 8.1])
    x[:, 6] = 0.5
    kernel = torch.eye(2).repeat(4, 1, 1)
    previous = torch.tensor([False, False, True, True, True])
    inner = g[:, 2] < 8.25
    command = torch.ones(5, 2)
    args = x, g, kernel, command, previous, inner
    u, active = stop("catch", *args)
    assert active.tolist() == [True, False, True, False, True]
    assert u[:, 0].tolist() == [-1.0, 1.0, -0.5, 1.0, -0.5]
    v, widened = stop("open", *args)
    assert widened[1] and v[1, 0] == -1
    _, reverse = stop("reverse", *args)
    assert torch.equal(reverse, inner)


def test_only_reverse_when_turning_out_of_the_zone():
    x = torch.zeros(5, 15)
    x[:, 4] = 1
    g = x[:, :6].clone()
    theta = torch.tensor([-0.329, -0.329, -0.12, -0.329, -0.329])
    g[:, 4] = theta.cos()
    g[:, 5] = theta.sin()
    x[:, 6] = 0.30
    x[:, 14] = torch.tensor([0.13, -0.13, 0.2, 0.15, 0.14])
    x[4, 6] = 0.93
    kernel = torch.eye(2).repeat(4, 1, 1)
    previous = torch.tensor([False, False, False, True, False])
    inner = torch.ones_like(previous)
    u, active = stop("spin", x, g, kernel, torch.zeros(5, 2), previous, inner)
    assert active.all()
    assert torch.allclose(u[:, 0], torch.tensor([-0.70, -0.30, -0.30, -0.30, -0.93]), atol=1e-6)


def test_extra_budget_is_bounded_and_conditional():
    from experiments.tempo.backup import chance, horizon

    cdf = torch.arange(1, 17).repeat(5, 1).float() / 16.0
    left = torch.tensor([1.0, 3.0, 7.0, 10.0, 16.0])[:, None]
    assert torch.equal(chance(cdf, left), left / 16.0)
    assert torch.equal(horizon(left, cdf, True)[:, 0], torch.tensor([6.0, 7.0, 7.0, 10.0, 16.0]))
    assert torch.equal(horizon(left, cdf, False), left + 5)
