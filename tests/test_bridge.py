"""Independent checks of the episode-wise PAARBench response and optimizer."""

import torch

from experiments.paarbench.fiber_bridge.adapter import Rows, lift, response


def simulate(k, pv, u):
    p, v = pv[:, 0].split(2, -1)
    a, c = k[:, 0:1].unbind(-1)
    b, d = k[:, 1:].unbind(-1)
    states = [pv[:, 0]]
    for cmd in u.flatten(1, 2).unbind(1):
        p, v = p + a * cmd + b * v, c * cmd + d * v
        states.append(torch.cat([p, v], -1))
    return torch.stack(states, 1)


def test_response_substeps_and_derivatives():
    torch.manual_seed(1)
    k = torch.tensor([[[0.5, 0.4], [0.6, 0.8]], [[2.0, 0.7], [0.8, -0.2]]], dtype=torch.float64)
    pv = torch.randn(2, 1, 4, dtype=k.dtype)
    u = torch.randn(2, 4, 5, 2, dtype=k.dtype, requires_grad=True)
    truth = simulate(k, pv, u)
    expected = truth[:, 5::5]
    actual = lift(k, pv, u)
    torch.testing.assert_close(actual, expected)
    a = torch.autograd.grad(actual.square().sum(), u)[0]
    b = torch.autograd.grad(expected.square().sum(), u)[0]
    torch.testing.assert_close(a, b)
    view = torch.stack([truth[:, i : i + 6] for i in range(0, 20, 5)], 1)
    coef = response(u, view)
    torch.testing.assert_close(coef, k, rtol=0.004, atol=0.001)
    torch.testing.assert_close(coef[0:1], response(u[:1], view[:1]))
    assert torch.isfinite(response(u * 0, view * 0)).all()


def test_rows_match_separate_optimizers_across_asynchronous_resets():
    torch.manual_seed(3)
    init = torch.randn(60)
    lr = 0.002
    rows = Rows(init, 3, lr)
    params = [torch.nn.Parameter(init.clone()) for _ in range(3)]
    opts = [torch.optim.AdamW([p], lr=lr) for p in params]
    for t in range(12):
        if t in (3, 9):
            rows.reset(torch.tensor([False, True, False]))
            params[1] = torch.nn.Parameter(init.clone())
            opts[1] = torch.optim.AdamW([params[1]], lr=lr)
        g = torch.randn_like(rows.w)
        g[0] *= 10000
        g[2] *= 0.01
        rows.step(g)
        for j, (p, opt) in enumerate(zip(params, opts, strict=True)):
            p.grad = g[j].clone()
            torch.nn.utils.clip_grad_norm_([p], 1.0)
            opt.step()
            torch.testing.assert_close(p, rows.w[j], atol=2e-6, rtol=1e-5)


def test_one_bad_gradient_cannot_contaminate_another_row():
    rows = Rows(torch.ones(3), 2, 0.001)
    g = torch.ones_like(rows.w)
    g[1, 1] = torch.nan
    rows.step(g)
    assert rows.count.tolist() == [1, 0]
    assert torch.all(rows.w[0] < 1.0) and torch.all(rows.w[1] == 1.0)


def test_old_response_taps_equal_position_projection_at_extreme_sensor_scales():
    from experiments.paarbench.fiber_response.adapter import impulse

    # The earlier controller uses b*c, not the individual off-diagonal
    # coefficients, so a change of velocity units cancels in its taps.
    torch.manual_seed(81)
    u = torch.randn(3, 8, 5, 2, dtype=torch.float64)
    q = torch.randn(3, 8, 6, 4, dtype=torch.float64)
    q[..., 2:] *= torch.tensor([0.01, 1, 10000]).view(-1, 1, 1, 1)
    k = response(u, q)
    e = torch.eye(5, dtype=k.dtype)
    taps = []
    for row in e:
        action = row.view(1, 1, 5, 1).expand(3, 1, 5, 2)
        taps.append(lift(k, q.new_zeros(3, 1, 4), action)[:, 0, 0])
    expected = torch.nn.functional.normalize(torch.stack(taps, -1), dim=-1)
    torch.testing.assert_close(impulse(u, q), expected)
