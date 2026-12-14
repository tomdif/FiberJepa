"""Match action information and capacity at the trained horizons."""

from dataclasses import replace

import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, Signal
from fiber.multimodal.actions import COORDINATES, basis, chronology

BASE = Config(width=48, heads=2, depth=1, slots=4, latent=24, motion=True, response=True)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 6, 7, 8])
def test_bases_are_invertible_with_the_same_energy(length):
    x = torch.randn(5, length, 4)
    y = chronology(length, 7)
    compressed = basis(length, 7)
    torch.testing.assert_close((y @ x).square().sum(1), (compressed @ x).square().sum(1))
    torch.testing.assert_close((length * y.T) @ (y @ x), x)
    torch.testing.assert_close(
        chronology(length, 7, aggregate=True) @ x, y @ x.mean(1, keepdim=True).expand_as(x)
    )


@pytest.mark.parametrize("mode", COORDINATES)
def test_all_variants_match_shapes_masks_and_causality(mode):
    torch.manual_seed(8031)
    model = FiberJEPA(replace(BASE, coordinates=mode)).eval()
    torch.manual_seed(8031)
    standard = FiberJEPA(BASE).eval()
    # The coordinate transform is a non-persistent buffer. The whole trainable state agrees.
    for (k, p), (k2, p2) in zip(model.named_parameters(), standard.named_parameters(), strict=True):
        assert k == k2
        torch.testing.assert_close(p, p2, atol=0, rtol=0)
    x = {"state": Signal(torch.randn(2, 3, 3))}
    mem = model.observe(x)
    u = torch.randint(-3, 4, (2, 8, 3)).float().requires_grad_()
    ask = [("text", 0), ("state", 1), ("touch", 4), ("state", 8)]
    first = model.predict(mem, ask, u)
    first.values[:, 2].square().mean().backward()
    assert u.grad[:, :4].abs().sum() > 0 and u.grad[:, 4:].abs().sum() == 0
    other = u.detach().clone()
    other[:, 4:] += 50
    last = model.predict(mem, ask, other)
    torch.testing.assert_close(first.values[:, :3], last.values[:, :3])
    torch.testing.assert_close(first.latent[:, :3], last.latent[:, :3])
    assert not torch.allclose(first.latent[:, 3], last.latent[:, 3])
    zero = model.predict(mem, ask)
    hidden = model.predict(mem, ask, other * float("nan"), present=torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(hidden, zero)
    for x, y in zip(
        model.predict(mem, ask[-1:], u, aggregate_only=True),
        model.predict(mem, ask[-1:], u.flip(1), aggregate_only=True),
        strict=True,
    ):
        torch.testing.assert_close(x, y)


def test_area_is_an_independent_factor():
    fixed = torch.zeros(1, 8, 2)
    fixed[0, :2, :] = torch.eye(2)
    for first, second in (("raw", "raw_area"), ("cosine", "fiber")):
        a, b = [FiberJEPA(replace(BASE, coordinates=key)) for key in (first, second)]
        b.load_state_dict(a.state_dict())

        def code(model, u):
            return model.action(u, torch.tensor([8]), None, None, aggregate_only=False, check=True)

        m, n = code(a, fixed), code(b, fixed)
        torch.testing.assert_close(m[1], n[1])
        assert not torch.allclose(m[0], n[0])
        torch.testing.assert_close(code(a, fixed[:, :, :1]), code(b, fixed[:, :, :1]))


def test_chronological_baseline_never_silently_truncates():
    with pytest.raises(ValueError):
        replace(BASE, coordinates="unknown")
    with pytest.raises(ValueError):
        replace(BASE, coordinates="cosine", aggregate=True)
    with pytest.raises(ValueError):
        chronology(9, 7)
    m = FiberJEPA(replace(BASE, coordinates="raw"))
    with pytest.raises(ValueError, match="slot per command"):
        m(
            {"state": Signal.now(torch.randn(1, 4))},
            [("state", 9)],
            torch.zeros(1, 9, 3),
            check=False,
        )
