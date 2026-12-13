import pytest
import torch

from experiments.paarbench.slope import margin, penalties, perturb, response_curve


def test_triplet_zero_drift_and_bends_are_paired_and_reproducible():
    u = torch.randn(9, 5, 5, 2)
    before = torch.get_rng_state()
    x = perturb(u, 314)
    torch.testing.assert_close(x, perturb(u, 314))
    assert torch.equal(before, torch.get_rng_state())
    assert x.shape == (9, 3, 5, 5, 2)
    torch.testing.assert_close(x[:, 0], u)
    torch.testing.assert_close(x[:, 1], (x[:, 0] + x[:, 2]) / 2)
    assert x[::3, -1].abs().sum() == 0
    v = x[1::3, -1] - u[1::3]
    torch.testing.assert_close(v, v[:, :1, :1].expand_as(v))
    b = x[2::3, -1] - u[2::3]
    assert not torch.allclose(b, b[:, :1, :1].expand_as(b))


def test_curve_is_monotone_and_saturates_beyond_supported_data():
    import experiments.paarbench.slope as m

    data = torch.tensor(m.EDGES, dtype=torch.float32)
    x = (data[:-1] + data[1:]) / 2
    p = torch.zeros(len(x), 2, 2)
    p[:, 1, 0] = x
    curve = response_curve(p.repeat(5, 1, 1), p.repeat(5, 1, 1))
    assert all(n == 5 for n, _, _ in curve)
    curve[5][2] = 0.0
    d = torch.arange(512.0)
    target = margin(d, curve)
    assert target[0] == 0 and (target.diff() >= 0).all() and target[-1] == target[451]
    with pytest.raises(ValueError):
        response_curve(p, p)


def test_slope_loss_points_away_from_inverted_order_and_has_no_repulsion_beyond_margin():
    floor = torch.tensor([[0.0, 0.2, 0.5]])
    zero = penalties(torch.tensor([[0.1, 0.4, 0.8]]), floor)
    assert float(zero) == 0.0
    wrong = torch.tensor([[0.3, 0.2, 0.1]], requires_grad=True)
    penalties(wrong, floor).sum().backward()
    assert wrong.grad[0, 0] > 0 and wrong.grad[0, 2] < 0
    with pytest.raises(ValueError):
        penalties(wrong[:, :2], floor)


def test_isolation_requires_each_neighbor_to_change_and_all_updates():
    from experiments.paarbench.slope_audit import ROOT, isolated, read

    rows = read(ROOT / "slope-isolation.json")
    isolated(rows)
    rows[0]["records"][1]["neighbor_difference"] = 0
    with pytest.raises(ValueError, match="neighbor_difference"):
        isolated(rows)
    rows = read(ROOT / "slope-isolation.json")
    rows[1]["records"].pop(0)
    with pytest.raises(ValueError, match="update count"):
        isolated(rows)
