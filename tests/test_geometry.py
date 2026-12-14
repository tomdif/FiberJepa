"""Geometry checks use closed forms, a dense SVD and full pairwise cosines."""

from dataclasses import asdict

import pytest
import torch

from fiberjepa.geometry import Moments


def test_zero_and_constant():
    for value in (0.0, 0.3, 8.0):
        x = torch.full((39, 13), value, dtype=torch.float64)
        r = Moments().update(x[:10]).update(x[10:]).report()
        assert r.rms == pytest.approx(value)
        assert r.variance_fraction == r.effective_rank == r.dimensions_90 == r.leading_share == 0
        if value:
            assert r.mean_cosine == pytest.approx(1.0)
        else:
            assert r.mean_cosine is None and r.zero_rows == 39


def test_shared_component_can_hide_many_dimensions():
    directions = torch.eye(21, dtype=torch.float64)
    z = torch.cat([directions, -directions])
    a, b = [Moments().update(u).report() for u in (z, z + 10000)]
    assert a.variance_fraction == 1 and b.variance_fraction < 1e-8
    assert b.mean_cosine > 0.999999
    assert a.effective_rank == pytest.approx(21)
    assert b.effective_rank == pytest.approx(21)
    assert a.dimensions_90 == 19 and a.participation_ratio == pytest.approx(21)
    assert a.mean_cosine == pytest.approx(-1 / 41)


@pytest.mark.parametrize(("n", "d"), [(5, 17), (513, 19)])
def test_combining_shards_matches_dense_matrix(n, d):
    x = torch.randn((n, d), generator=torch.Generator().manual_seed(n), dtype=torch.float64)
    x[0] = 0
    x.requires_grad_(True)
    first = Moments().update(x[:2])
    merged = Moments().merge(first)
    for z in x[2:].split(23):
        merged.merge(Moments().update(z))
    r = merged.report()
    assert first.rows == 2 and r.rows == n and r.width == d and r.zero_rows == 1
    assert not merged._mean.requires_grad and not merged._scatter.requires_grad
    assert asdict(r) == pytest.approx(asdict(Moments().update(x).report()), abs=1e-10, rel=1e-10)
    order = torch.linalg.svdvals(x.detach() - x.detach().mean(0)).square()
    p = order / order.sum()
    assert r.effective_rank == pytest.approx(float((-torch.special.xlogy(p, p).sum()).exp()))
    unit = torch.nn.functional.normalize(x[1:].detach(), dim=1)
    y = unit @ unit.T
    assert r.mean_cosine == pytest.approx(float(y[~torch.eye(len(y), dtype=torch.bool)].mean()))
    assert r.rank_ceiling == min(n - 1, d)


def test_meter_rejects_bad_inputs():
    m = Moments().update(torch.ones(1, 2))
    for z in (
        torch.tensor([[float("inf"), 2.0]]),
        torch.zeros(2, 3),
        torch.ones(3),
        torch.zeros(0, 2),
        torch.tensor([[1, 2]]),
    ):
        with pytest.raises(ValueError):
            m.update(z)
    with pytest.raises(ValueError):
        m.merge(m)
    with pytest.raises(ValueError):
        m.report()
    assert m.merge(Moments()).rows == 1
