"""Numerical properties of forward correction and goal projection."""

import numpy as np
import pytest
import torch

for k in ["h5py", "hdf5plugin", "omegaconf"]:
    pytest.importorskip(k)
from experiments.multimodal import omni_v12_integral_eval as base
from experiments.multimodal import omni_v12_secant as online
from experiments.multimodal import omni_v12_subspace as stages


def test_correction_does_not_move_orthogonal_or_zero_increments():
    expected = torch.tensor([[2.0, 0.0, 0.0]])
    actual = torch.tensor([[1.0, 1.0, 0.0]])
    delta = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    z = online.transport(delta, expected, actual, "secant")
    assert torch.equal(z[:2], delta[:2]) and z[2, 1] > 0 and z[2, 0] < delta[2, 0]
    w = online.transport(delta, expected, actual, "opposite")
    torch.testing.assert_close((w + z) / 2, delta)
    assert torch.equal(online.transport(delta, expected, expected, "secant"), delta)
    assert (z - delta).norm() <= 0.64 * delta.norm()


def test_projection_basis_and_coordinates():
    gen = torch.Generator().manual_seed(29192)
    x = torch.randn(4, 64, generator=gen)
    u = torch.randn(24, 5, 64, generator=gen)
    signs = torch.randint(0, 2, (64,), generator=gen).float() * 2 - 1
    idx = torch.randperm(64, generator=gen)
    ref = stages.projection(x)(u)
    y = stages.projection(x.flip(0)[:, idx] * signs)(u[..., idx] * signs)
    torch.testing.assert_close(y, ref[..., idx] * signs)
    assert ref.norm() <= u.norm()
    assert not stages.projection(x * 0)(u).any()
    fixed = stages.projection(torch.eye(6)[:3])(torch.eye(6)[3:])
    assert not fixed.any()


@pytest.mark.parametrize("dim", [2, 5])
def test_initial_controller_and_task_free_replay(dim):
    torch.manual_seed(dim + 13)
    model = base.shared.build("integral").eval()
    x, y, z = np.random.default_rng(292).integers(256, size=(3, 224, 224, 3), dtype=np.uint8)
    ref = base.Universal(model, dim, "roll")
    ref.reset(y)
    target = ref.decide(x)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for cls, modes in [(stages.Staged, stages.MODES), (online.Calibrated, online.MODES)]:
        for kind in modes:
            actor = cls(model, dim, kind)
            actor.reset(y)
            assert np.array_equal(actor.decide(x), target)
            extra = actor.decide(z)
            assert extra.shape == (25, dim) and np.isfinite(extra).all() and np.abs(extra).max() <= 1.0
            assert not actor.prev[:, :, dim:].any()
            actor.reset(y)
            assert np.array_equal(actor.decide(x), target)
            assert np.array_equal(actor.decide(z), extra)
    assert all(torch.equal(p, state[k]) for k, p in model.state_dict().items())
