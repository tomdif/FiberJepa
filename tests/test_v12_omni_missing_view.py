import torch

from experiments.multimodal import omni_v12_missing_view as p
from experiments.multimodal import omni_v12_relational_motion as r


def data():
    torch.manual_seed(518)
    return (
        r.Predictor().eval(),
        p.Missing().eval(),
        torch.randn(4, 10, 7, 7, 8),
        torch.randn(4, 10, 4, 8),
        torch.tensor([[1.0] * 4 + [0.0] * 4] * 4),
    )


def test_change_requires_both_global_jump_and_relative_jump():
    rgb = torch.zeros(6, 5, 7, 7, 3, dtype=torch.int32)
    rgb[1, 4] = 12
    rgb[2, 4] = 13
    rgb[3, 2] = 5
    rgb[3, 4] = 20
    rgb[4, 1] = 5
    rgb[4, 4] = 21
    rgb[5, 4, :3] = 254
    z = rgb * 256
    assert p.change(z[:, :4], z[:, 4]).tolist() == [False, False, True, False, True, False]


def test_exact_joint_else_independent_of_all_previous_images():
    net, small, x, u, m = data()
    flag = torch.arange(4) % 2 == 0
    for mode in p.MODES:
        base = net.observe(x[:, :4], x[:, 4:], "joint")

        def apply(past, flag):
            return p.encode(net, small, past, x[:, 4:], u[:, :4], m, flag, mode)

        assert torch.equal(apply(x[:, :4], flag & False), base)
        combined = apply(x[:, :4], flag)
        assert torch.equal(combined[~flag], base[~flag])
        assert torch.equal(combined[flag], apply(x[:, :4] * -100, flag)[flag])
        assert torch.equal(combined[flag], small(x[:, 4:], u[:, :4], m, mode)[flag])


def test_ignored_columns_command_and_query_isolation():
    _, small, x, u, m = data()
    for mode in p.MODES:

        def run(x, u):
            return small(x[:, 4:], u[:, :4], m, mode)

        baseline = run(x, u)
        assert torch.equal(baseline, run(x, u + 20 * (1 - m[:, None, None])))
        assert torch.equal(baseline, run(x, -u)) == (mode == "forget")
        altered = x.clone()
        altered[:, 5:] = 0
        assert torch.equal(baseline[:, 0], run(altered, u)[:, 0])


def test_frozen_predictor_in_loss():
    for mode in p.MODES:
        net, small, x, u, m = data()
        loss, acc = p.loss(small, net, x, u, m, mode)
        loss.backward()
        assert not any(q.grad is not None for q in net.parameters())
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in small.parameters())
        assert acc.shape == (2,) and (acc >= 0).all() and (acc <= 1).all()
