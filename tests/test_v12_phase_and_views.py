"""Offline motion scoring and motor identification invariants."""

import importlib.util
import math

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_droid_recrop as crop
from experiments.multimodal import omni_v12_droid_spectrum as spectrum
from experiments.multimodal import omni_v12_droid_stereo as stereo
from experiments.multimodal import omni_v12_piper_parallax as parallax

bench = pytest.mark.skipif(
    any(importlib.util.find_spec(k) is None for k in ["h5py", "hdf5plugin", "omegaconf"]),
    reason="requires local benchmark readers",
)


@bench
def test_eight_wirings_with_one_excitation():
    from experiments.multimodal.omni_v12_pfi_wiring import group, identify, probe

    gains = np.array([0.2, 0.111])
    for i, q in enumerate(group()):
        assert np.array_equal(q @ q.T, np.eye(2))
        rate = (probe() @ q).sum(0) * gains
        assert identify(rate + np.array([0.0, 2 * math.pi]), gains) == i
    assert probe().shape == (10, 2) and not np.any(probe()[5:])


@bench
def test_phase_change_handles_turns_and_clipping():
    from experiments.multimodal import omni_v12_pfi_bearing as m

    q = np.linspace(-math.pi, math.pi, 73)
    raw = np.tile(np.array([1.0, -0.33], dtype="f"), (25, 1))
    rates = np.array([0.2, 0.111])
    x = np.array([-0.5, 0.72])
    for theta in q:
        y = raw @ m.rotation(theta)
        assert abs(m.wrap(m.angle_between(raw[0], y[0]) - theta)) < 2e-6
        delta = np.clip(y, -1.0, 1.0).sum(0)
        b = m.wrap(x + delta * rates)
        np.testing.assert_allclose(m.phase_change(x, b, raw, rates, theta), delta, atol=2e-6)


@bench
def test_coast_calibration_response():
    from experiments.multimodal.omni_v12_pfi_coasting import probe, undo_lag

    u = probe()
    assert np.all(u[:3] == 0) and np.all(u[8:] == 0)
    bank = np.random.default_rng(45).normal(0, 0.04, (16, 2, 2))
    z = u.sum(0) - np.einsum("ki,kij->j", u[::-1], bank[:10])
    np.testing.assert_allclose(undo_lag(z, bank), u.sum(0), rtol=1.0e-6)
    bank[2:7] = np.diag([1.0, 0.0])
    np.testing.assert_array_equal(undo_lag(z, bank), z)


def test_three_band_phase_is_translation_equivariant():
    xyz = torch.randn(16, 3) * 0.08
    theta = xyz[:, :, None] * torch.tensor([1, 2, 4]) * math.pi
    x = torch.nn.functional.normalize(torch.randn(16, 3, 3, 2), dim=-1)
    y = spectrum.rotate(x, theta)
    z = torch.stack([x.flatten(1), y.flatten(1)], 1)
    torch.testing.assert_close(spectrum.transport(z, xyz, "spectrum"), torch.tensor(0.1))
    assert spectrum.transport(z, xyz, "misaligned") > 0.1


def test_crop_coherence_and_reversal():
    im = torch.randint(0, 256, (3, 1, 32, 32, 3), dtype=torch.uint8).expand(-1, 2, -1, -1, -1)
    y = crop.recrop(im)
    assert y.shape == (3, 8, 2, 32, 32, 3)
    torch.testing.assert_close(y[:, :, 0], y[:, :, 1])
    torch.testing.assert_close(y[:, 0], im.float())
    u = torch.randn(6, 3, 6, 7)
    torch.testing.assert_close(crop.reverse(crop.reverse(u)), u, atol=1.0e-6, rtol=1.0e-6)


def test_swap_does_not_change_joint_evidence():
    torch.manual_seed(98)
    p = torch.randn(5, 2, 6, 7)
    coords = torch.linspace(0, 1, 9)
    y = stereo.mix(p, coords)
    torch.testing.assert_close(y, stereo.mix(p.flip(1), coords).flip(1))

    class Trial:
        forward_effect = torch.nn.Linear(50, 8, bias=False)

    z = torch.randn(5, 2, 2, 8)
    s = stereo.evidence(Trial(), z, y)
    assert s.shape == (5, 2, 9)
    torch.testing.assert_close(s, stereo.evidence(Trial(), z.flip(1), y))
    torch.testing.assert_close(s, stereo.evidence(Trial(), z.flip(2), crop.reverse(y)))


@pytest.mark.parametrize("idx", [6, 13])
def test_parallax_changes_only_active_grasp(idx):
    q = np.zeros((1680, 14))
    q[:, idx] = 0.089
    q[402:435, idx] = np.linspace(0.089, 0, 33)
    q[435:1060, idx] = 0
    q[1060:1080, idx] = np.linspace(0, 0.089, 20)
    y = parallax.amend(q, np.full(6, 0.2))
    assert np.array_equal(q[:210], y[:210]) and np.array_equal(q[670:], y[670:])
    assert np.array_equal(y[:, [6, 13]], q[:, [6, 13]])
    assert 0 < np.max(abs(y - q)) < 0.09
    assert abs(np.diff(y - q, axis=0)).max() < 0.001
    assert np.array_equal(q, parallax.amend(q, np.zeros(6)))
