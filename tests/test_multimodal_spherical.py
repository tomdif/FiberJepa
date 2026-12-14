"""A predictive loss with a unit-sphere reference distribution and no negative examples."""

import math

import pytest
import torch
from torch.nn import functional as F

from experiments.multimodal import objective, train
from fiber.multimodal.training.spherical import Spherical, reference


def test_reference_exact_low_dimensions_and_convergence():
    for d in (1, 3, 128, 100000):
        t, phi, w = reference(d)
        assert len(t) == len(phi) == len(w) == 8 and sum(w) == pytest.approx(1)
        if d == 1:
            assert phi == pytest.approx([math.cos(x) for x in t], abs=1e-12)
        if d == 3:
            grid = [v * math.sqrt(3) for v in t]
            assert phi == pytest.approx([math.sin(x) / x for x in grid], abs=1e-12)
        if d == 100000:
            assert phi == pytest.approx([math.exp(-x * x / 2) for x in t], abs=1e-5)
    with pytest.raises(ValueError):
        reference(0)


def test_a_circle_is_isotropic_but_a_constant_or_line_is_not():
    t = torch.arange(256) * math.tau / 256
    z = torch.stack([t.cos(), t.sin()], 1)
    f = Spherical(2, "cpu", 47)
    line = z[[0, 128]].repeat(128, 1)
    assert f.deviation(z) < 1e-10
    assert f.deviation(line) > 0.03
    assert f.deviation(z[:1].expand_as(z)) > 0.4
    assert f(z, z)[0] < 1e-5 and f(z, -z)[0] > 7.99


def test_repeated_positives_and_invariance_to_duplication():
    f = train.matcher("sphere", 24, "cpu", 31, 3)
    x = F.normalize(torch.randn(7, 24), dim=-1)
    y = F.normalize(torch.randn(3, 24), dim=-1)
    group = torch.tensor([0, 2, 0, 2, 1, 1, 0])
    loss, cosine, spread = f(x, y, group)
    torch.testing.assert_close(cosine, F.cosine_similarity(x, y[group]).mean())
    for a, b in zip((loss, cosine, spread), f(x.repeat(3, 1), y, group.repeat(3)), strict=True):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):
        f(x, y)
    g = train.matcher("blend", 24, "cpu", 31, 3)
    torch.testing.assert_close(g(x, y, group)[0], (loss + objective.match(x, y, group)[0]) / 2)


def test_generator_isolation_and_step_identity():
    state = torch.get_rng_state()
    a = train.matcher("sphere", 32, "cpu", 9, 40)
    b = train.matcher("sphere", 32, "cpu", 9, 40)
    c = train.matcher("sphere", 32, "cpu", 9, 41)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(a.projection, b.projection) and not torch.equal(a.projection, c.projection)
    assert train.matcher("contrast", 32, "cpu", 9, 41) is objective.match
    with pytest.raises(ValueError):
        train.matcher("bad", 32, "cpu", 9, 41)


def test_linear_saved_activations_and_both_sides_learn():
    f = Spherical(16, "cpu", 511, directions=12)

    def run(n):
        x, y = (F.normalize(torch.randn(n, 16), dim=-1).requires_grad_(True) for _ in range(2))
        sizes = []

        def pack(v):
            sizes.append(v.shape)
            return v.detach()

        with (
            torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v),
            torch.autocast("cpu", dtype=torch.bfloat16),
        ):
            loss = f(x, y)[0]
        assert loss.dtype == torch.float32
        loss.backward()
        for v in (x, y):
            assert v.grad.abs().sum() > 0 and torch.isfinite(v.grad).all()
        assert not any(list(shape).count(n) > 1 for shape in sizes)
        return sum(math.prod(v) for v in sizes)

    a, b = run(83), run(166)
    assert a * 1.9 < b <= a * 2
