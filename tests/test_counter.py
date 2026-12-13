"""Boundary checks on alternative path prediction. No downloaded data needed."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from experiments.counter.cache import TIMES, R, differences
from experiments.counter.data import field_targets
from experiments.counter.effect import separation, triplets, unpack
from experiments.counter.model import CODE, TRAIL, Contrast, access, transfer
from experiments.counter.score import choose, grade, select


def test_factual_only_at_inference():
    rng = torch.Generator().manual_seed(9)

    def rand(*size):
        return torch.randn((2, *size), generator=rng)

    d = dict(
        initial=rand(23),
        horizon=torch.tensor([12, 21]),
        common=rand(R, R),
        distance=rand(R, R),
        history=rand(R, 16),
        observed=rand(R, 6),
        encoded=rand(R, CODE + TRAIL),
        rollout=rand(R + 1, R, 6),
        tokens=rand(R + 1, R, CODE + TRAIL),
        sector=rand(R, 32),
        total=rand(R, 32),
        goal=rand(6),
        exact=rand(6),
        contact=rand(R, 4),
    )
    row = torch.arange(2)
    i = torch.tensor([1, 2])
    j = torch.tensor([3, 6])
    x = access(d, row, i, j)
    for k in ("sector", "total", "goal", "exact", "contact"):
        d[k].fill_(float("nan"))
    for k in ("history", "observed", "encoded", "rollout", "tokens"):
        d[k][row, j] = float("nan")
    x2 = access(d, row, i, j)
    for key in x:
        torch.testing.assert_close(x[key], x2[key])
    model = Contrast()
    assert sum(p.numel() for p in model.parameters()) == 297194
    assert all(torch.isfinite(v).all() for v in model(x2))


def test_mask_does_not_reveal_later_divergence():
    x = torch.zeros(1, R, 21, 2)
    x[:, 2, 6, 1] = 1
    prefix, dist = differences(x)
    assert prefix[0, 1, 2] == 6 and prefix[0, 1, 0] == 21
    assert dist[0, 1, 1, 2] == 0
    assert dist[0, 2, 1, 2].item() == pytest.approx(1 / 9)
    assert list(TIMES[:3]) == [3, 6, 9]
    eligible = prefix[:, None] < torch.tensor(TIMES)[None, :, None, None]
    assert not eligible[0, :2].any()
    assert not eligible.diagonal(dim1=2, dim2=3).any()
    x[:, 2, 17:] = 5
    after, updated = differences(x)
    assert torch.equal(prefix, after) and torch.equal(dist[:, :5], updated[:, :5])


def test_distinct_unobserved_alternatives_only():
    valid = ~torch.eye(R, dtype=torch.bool)[None].expand(3, -1, -1)
    valid[1, 0, 1] = valid[1, 1, 0] = False
    ids = triplets(valid)
    row, i, j = unpack(ids)
    a, b = j.chunk(2)
    p = row[: len(a)]
    assert (a < b).all() and valid[row, i, j].all() and valid[p, a, b].all()
    assert len(ids) == 3 * R * math.comb(R - 1, 2) - 3 * (R - 2)


def test_contact_totals_and_pair_singularity():
    field = torch.zeros(1, 21, 8, 4)
    field[0, 1, 4, 0] = 1000
    field[0, 4, 7, 0] = 1000
    sector, total = field_targets(field)
    assert sector.shape == total.shape == (1, 6, 32)
    assert sector[0, 0, 16].item() == pytest.approx(math.asinh(1))
    assert sector[0, 0, 28] == 0
    assert total[0, 1, 0].item() == pytest.approx(math.asinh(2) / math.sqrt(8))
    y = torch.zeros(4, 64, requires_grad=True)
    loss = separation(y, y.detach(), 1)
    loss.backward()
    assert loss == 0 and torch.isfinite(y.grad).all()


def test_rotation_wrap_tie_breaking_and_empty_choices():
    def code(d):
        theta = math.radians(d)
        return torch.tensor([[0.0, 0.0, 0.0, 0.0, math.cos(theta), math.sin(theta)]])

    first = code(179)
    y = transfer(first, code(-179), code(-1), first[:, 4:])
    torch.testing.assert_close(y, code(1))
    pose = np.array([[20.0, 0.0, 2 * math.pi], [20.001, 0.0, 0.0], [0.0, 0.0, math.radians(20.01)]])
    assert grade(pose, np.zeros_like(pose)).tolist() == [True, False, False]
    valid = np.zeros((2, R, R), dtype=bool)
    valid[0, :, 1:] = True
    ready, choice = choose(np.zeros_like(valid, dtype=float), valid)
    assert ready[0].all() and not ready[1].any()
    assert (choice[0] == 1).all() and (choice[1] == -1).all()
    assert not select(np.ones((2, R), dtype=bool), choice)[1].any()
