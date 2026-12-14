"""Keep perception, the contact loss and the deployment interface synchronized."""

import copy
import math

import numpy as np
import torch

from experiments.shared import rollout_loss, silhouette_loss
from experiments.shared.silhouette_fit import select
from fiber import harmonic
from fiber.morphology import Oriented, describe
from fiber.shared.interaction import shape
from fiber.shared.lens import Lens
from fiber.shared.roles import unit_angle


def example():
    gen = torch.Generator().manual_seed(5300)
    p = torch.rand((9, 24, 3), generator=gen)
    lens = Lens(255 * p[0]).eval()
    a = torch.randint(256, (3, 112, 112, 3), dtype=torch.uint8, generator=gen)
    b = torch.randint(256, (3, 112, 112, 3), dtype=torch.uint8, generator=gen)
    return lens, a, b


def test_observations_exact_outside_two_values():
    model, a, b = example()
    ref = harmonic.install(copy.deepcopy(model))
    plain = Oriented(model, False)
    signed = Oriented(model, True)
    for net in (plain, signed):
        assert set(net.state_dict()) == set(ref.state_dict())
        assert sum(p.numel() for p in net.local.parameters()) == 102500
    old = ref.read(a, b)
    new = plain.read(a, b)
    updated = signed.read(a, b)
    for key, x, y, z in zip(old._fields, old, new, updated, strict=True):
        assert torch.equal(x, y)
        if key != "context":
            assert torch.equal(x, z)
        else:
            assert torch.equal(x[:, :4], z[:, :4])
            assert torch.equal(x[:, 6:], z[:, 6:])
            assert not torch.equal(x[:, 4:6], z[:, 4:6])


def test_rotation_invariance_and_reflection_sign():
    a = torch.linspace(-math.pi, math.pi, 51)
    obj = torch.ones(len(a), 2, 10)
    obj[:, 1, 4:6] = 0.5 * unit_angle(2 * a + 0.3)
    obj[:, 1, 6:8] = 0.6 * unit_angle(3 * a)
    obj[:, 1, 8:10] = unit_angle(a)
    z = describe(obj, True)
    assert torch.equal(describe(obj, False), shape(obj))
    torch.testing.assert_close(z[:, 4:6], z[:1, 4:6].expand(len(a), 2), atol=1e-6, rtol=0)
    reflected = obj.clone()
    reflected[..., 1, [5, 7, 9]] *= -1
    r = describe(reflected, True)
    torch.testing.assert_close(r[:, 4], z[:, 4])
    torch.testing.assert_close(r[:, 5], -z[:, 5])
    assert (r[:, 5].abs() > 0.1).all()


def test_identical_restarted_loss_under_same_reader():
    torch.manual_seed(18)
    lens, _, _ = example()
    colors = harmonic.align(torch.rand((4, 26, 24, 10)))
    colors[..., 0] += 2
    sample = (colors, torch.zeros(4, 5, 5), torch.rand(4, 25, 5) * 0.25)
    mask = torch.ones(4, 25, dtype=torch.bool)
    with torch.no_grad():
        old = rollout_loss.objective(lens.local, lens.roles, sample, mask, False)
        new = silhouette_loss.objective(lens.local, lens.roles, sample, mask, False)
        for a, b in zip(old, new, strict=True):
            assert torch.equal(a, b)
    loss, _ = silhouette_loss.objective(lens.local, lens.roles, sample, mask, True)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in lens.local.parameters())
    assert all(p.grad is None for p in lens.roles.parameters())


def test_equal_replay_slots_per_archive():
    z = select(torch.arange(256))
    assert len(z) == 160 and len(set(z.tolist())) == 160
    assert np.bincount(z.clamp(max=224).numpy() // 32).tolist() == [32, 0, 32, 0, 32, 0, 32, 32]
