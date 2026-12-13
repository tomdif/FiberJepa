"""The orientation cue should resolve a third-turn jump without moving a region."""

import math

import pytest
import torch

from fiber.harmonic import align
from fiber.shared.roles import orientation, unit_angle


@pytest.mark.parametrize("offset", [0.0, 0.4, -2.8, 2.31])
def test_branch_boundary(offset):
    theta = torch.full((2,), offset)
    z = torch.zeros((2, 10))
    z[:, 6:8] = 0.6 * unit_angle(3 * theta)
    z[:, 8:10] = 0.9 * unit_angle(theta + math.pi + torch.tensor([-0.03, 0.03]))
    original = orientation(z)
    assert torch.dot(original[0], original[1]).item() == pytest.approx(-0.5, abs=1e-5)
    corrected = align(z)
    torch.testing.assert_close(orientation(corrected), unit_angle(theta))
    assert torch.equal(z[:, :8], corrected[:, :8])
    assert torch.equal(corrected[:, 8:], -z[:, 8:])
    assert torch.equal(align(corrected), corrected)


def test_threshold_is_relative_and_rotation_equivariant():
    theta = torch.arange(-3.14, 3.14, 0.01)
    z = torch.zeros((4, len(theta), 10))
    z[..., 6:8] = unit_angle(3 * theta)
    values = torch.tensor([0.0, 0.18, 1.0, math.pi])
    z[..., 8:] = unit_angle(theta + values[:, None])
    left = align(z)
    assert torch.equal(left[:2], z[:2])
    assert torch.equal(left[2:, :, 8:], -z[2:, :, 8:])
    assert torch.equal(align(0.1 * z), 0.1 * left)
    assert torch.equal(align(z * 0), z * 0)


def test_missing_orientation_is_unchanged():
    x = torch.randn(8, 10)
    x[:4, 6:8] = 0
    x[4:, 8:] = 0
    assert torch.equal(align(x), x)
